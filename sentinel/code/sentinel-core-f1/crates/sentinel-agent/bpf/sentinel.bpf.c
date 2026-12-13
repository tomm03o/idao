// SPDX-License-Identifier: GPL-2.0-only
/*
 * Sentinel Core — in-kernel sensor and enforcement (BPF LSM).
 *
 * Design invariants:
 *  I1  Taint is per thread-group (stored on the group leader) and monotonic:
 *      bits are only OR-ed in. fork() copies, execve() carries, threads share.
 *      There is no decay and no eviction (task storage lives as long as the
 *      task), which removes both the gamma^k dilution and the LRU-spray
 *      eviction of the v3 design.
 *  I2  Badge privileges are bound to the (dev, ino) of the executable and are
 *      REPLACED on execve. Privileges never survive exec; taint always does.
 *  I3  Every decision is made on LSM hooks, not on syscall entry. Operations
 *      issued via io_uring, splice, sendfile or write() on sockets reach the
 *      same hooks, so they cannot bypass the sensor.
 *  I4  Fail-closed families: a SECRET-tainted task may only talk to AF_UNIX,
 *      AF_NETLINK and allow-listed AF_INET/AF_INET6 destinations.
 */
#include "vmlinux.h"
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>
#include <bpf/bpf_core_read.h>
#include <bpf/bpf_endian.h>
#include "sentinel.h"

char LICENSE[] SEC("license") = "GPL";

#define EPERM   1
#define EACCES 13

#define AF_UNIX     1
#define AF_INET     2
#define AF_INET6   10
#define AF_NETLINK 16

#define PROT_EXEC 0x4
#define PROT_WRITE 0x2
#define MAP_SHARED 0x01
#define VM_EXEC   0x4UL

#define FMODE_READ 0x1
#define MAY_WRITE 0x2
#define MAY_READ  0x4

#define S_IFMT   00170000
#define S_IFREG  0100000
#define S_IFIFO  0010000

#define PTRACE_MODE_ATTACH 0x02

#define MAX_BPF_SCAN_INSNS (1U << 20)
#define BPF_JMP  0x05
#define BPF_CALL 0x80

/* ------------------------------------------------------------------------ */
/* Maps                                                                      */
/* ------------------------------------------------------------------------ */

struct {
	__uint(type, BPF_MAP_TYPE_TASK_STORAGE);
	__uint(map_flags, BPF_F_NO_PREALLOC);
	__type(key, int);
	__type(value, struct snt_task);
} snt_task SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_INODE_STORAGE);
	__uint(map_flags, BPF_F_NO_PREALLOC);
	__type(key, int);
	__type(value, struct snt_inode_label);
} snt_inode SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_SK_STORAGE);
	__uint(map_flags, BPF_F_NO_PREALLOC);
	__type(key, int);
	__type(value, struct snt_sock);
} snt_sock SEC(".maps");

/*
 * Tainted FIFOs/pipes keyed by inode address, mirrored from snt_inode so the
 * post-read fexit program (which runs after a blocking read returns data)
 * does not depend on inode-storage helpers in tracing context. Entries are
 * removed in inode_free_security, so a recycled address never inherits.
 */
struct {
	__uint(type, BPF_MAP_TYPE_HASH);
	__uint(max_entries, 65536);
	__type(key, __u64);
	__type(value, __u64);
} snt_fifo SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_HASH);
	__uint(max_entries, 8192);
	__type(key, struct snt_badge_key);
	__type(value, struct snt_badge);
} snt_badges SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_LPM_TRIE);
	__uint(map_flags, BPF_F_NO_PREALLOC);
	__uint(max_entries, 8192);
	__type(key, struct snt_lpm_key);
	__type(value, struct snt_allow);
} snt_allow SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_ARRAY);
	__uint(max_entries, 1);
	__type(key, __u32);
	__type(value, struct snt_cfg);
} snt_cfg SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_RINGBUF);
	__uint(max_entries, 8 * 1024 * 1024);
} snt_events SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
	__uint(max_entries, S_MAX);
	__type(key, __u32);
	__type(value, __u64);
} snt_stats SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_LRU_PERCPU_HASH);
	__uint(max_entries, 16384);
	__type(key, __u64);
	__type(value, struct snt_cg_stats);
} snt_cg SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_HASH);
	__uint(max_entries, 4096);
	__type(key, __u64);
	__type(value, __u32);
} snt_quar SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_HASH);
	__uint(max_entries, 256);
	__type(key, __u64);
	__type(value, __u32);
} snt_exec_scope SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_HASH);
	__uint(max_entries, 4096);
	__type(key, struct snt_exec_key);
	__type(value, __u32);
} snt_exec_allow SEC(".maps");

/* ------------------------------------------------------------------------ */
/* Helpers                                                                   */
/* ------------------------------------------------------------------------ */

static __always_inline struct snt_cfg *get_cfg(void)
{
	__u32 k = 0;
	return bpf_map_lookup_elem(&snt_cfg, &k);
}

static __always_inline __u32 cur_tgid(void)
{
	return bpf_get_current_pid_tgid() >> 32;
}

static __always_inline void stat_inc(__u32 idx)
{
	__u64 *v = bpf_map_lookup_elem(&snt_stats, &idx);
	if (v)
		*v += 1;
}

static __always_inline struct snt_task *task_get(struct task_struct *t)
{
	return bpf_task_storage_get(&snt_task, t->group_leader, 0, 0);
}

static __always_inline struct snt_task *task_get_or_create(struct task_struct *t)
{
	return bpf_task_storage_get(&snt_task, t->group_leader, 0,
				    BPF_LOCAL_STORAGE_GET_F_CREATE);
}

static __always_inline __u32 kdev_of(struct inode *inode)
{
	return BPF_CORE_READ(inode, i_sb, s_dev);
}

static __always_inline __u32 nlink_of(struct inode *inode)
{
	return BPF_CORE_READ(inode, __i_nlink);
}

static __always_inline struct snt_event *ev_reserve(__u32 type)
{
	struct snt_event *e = bpf_ringbuf_reserve(&snt_events, sizeof(*e), 0);
	if (!e) {
		stat_inc(S_RB_DROPS);
		return NULL;
	}
	__builtin_memset(e, 0, sizeof(*e));
	__u64 id = bpf_get_current_pid_tgid();
	e->ts_ns = bpf_ktime_get_ns();
	e->cgroup_id = bpf_get_current_cgroup_id();
	e->type = type;
	e->tgid = id >> 32;
	e->pid = (__u32)id;
	e->uid = (__u32)bpf_get_current_uid_gid();
	bpf_get_current_comm(e->comm, sizeof(e->comm));
	struct task_struct *t = bpf_get_current_task_btf();
	e->ppid = BPF_CORE_READ(t, real_parent, tgid);
	struct inode *exe = BPF_CORE_READ(t, mm, exe_file, f_inode);
	if (exe) {
		e->exe_ino = BPF_CORE_READ(exe, i_ino);
		e->exe_dev = BPF_CORE_READ(exe, i_sb, s_dev);
	}
	return e;
}

static __always_inline bool sink_blocks(struct snt_task *st, __u32 reason)
{
	if (!(st->badge_flags & B_TAINT_SINK))
		return false;
	return reason == R_OPEN_SECRET || reason == R_READ_TAINTED ||
	       reason == R_UNIX_RECV || reason == R_MMAP_TAINTED ||
	       reason == R_PTRACE_MERGE;
}

/*
 * OR `bits` into the taint of `st`. Emits EV_TAINT on change.
 * Returns the taint after the update.
 */
static __always_inline __u64 taint_add(struct snt_task *st, __u64 bits, __u32 reason,
				       __u64 ino, __u32 dev, __u32 peer)
{
	__u64 before = st->taint;
	if (sink_blocks(st, reason))
		bits &= ~T_PROPAGATING;
	if ((before | bits) == before)
		return before;
	__sync_fetch_and_or(&st->taint, bits);
	if (before == 0)
		st->first_taint_ns = bpf_ktime_get_ns();

	struct snt_event *e = ev_reserve(EV_TAINT);
	if (e) {
		e->taint_before = before;
		e->taint_after = before | bits;
		e->aux = reason;
		e->ino = ino;
		e->dev = dev;
		e->peer_tgid = peer;
		e->badge_id = st->badge_id;
		bpf_ringbuf_submit(e, 0);
	}
	return before | bits;
}

static __always_inline __u64 taint_current(__u64 bits, __u32 reason, __u64 ino, __u32 dev)
{
	struct task_struct *t = bpf_get_current_task_btf();
	struct snt_task *st = task_get_or_create(t);
	if (!st)
		return 0;
	return taint_add(st, bits, reason, ino, dev, 0);
}

static __always_inline int verdict_of(struct snt_cfg *c, __u32 enforce_bit, bool exempt)
{
	if (exempt)
		return V_ALLOW;
	return (c->enforce & enforce_bit) ? V_DENY : V_OBSERVE;
}

/* ------------------------------------------------------------------------ */
/* Process lifecycle: fork / exec                                            */
/* ------------------------------------------------------------------------ */

SEC("tp_btf/sched_process_fork")
int BPF_PROG(snt_fork, struct task_struct *parent, struct task_struct *child)
{
	struct snt_cfg *c = get_cfg();
	if (!c || !c->enabled)
		return 0;
	if (child->tgid == parent->tgid)
		return 0; /* new thread: shares the leader's storage */

	struct snt_task *ps = task_get(parent);
	if (!ps)
		return 0;
	struct snt_task *cs = bpf_task_storage_get(&snt_task, child, 0,
						   BPF_LOCAL_STORAGE_GET_F_CREATE);
	if (!cs)
		return 0;
	cs->taint |= ps->taint;
	cs->first_taint_ns = ps->first_taint_ns;
	cs->badge_flags = ps->badge_flags;
	cs->badge_id = ps->badge_id;
	return 0;
}

/*
 * Deepest ancestor of the current task's cgroup (itself included) that carries
 * an exec allow-list, or 0. Level 0 is the root, which can never be a scope
 * (policy validation refuses it), so the walk starts at level 1.
 */
static __always_inline __u64 exec_scope_of_current(__u32 *depth)
{
	__u64 scope = 0;
#pragma unroll
	for (int lvl = 1; lvl <= SNT_EXEC_MAX_DEPTH; lvl++) {
		__u64 id = bpf_get_current_ancestor_cgroup_id(lvl);
		if (!id)
			break;
		if (bpf_map_lookup_elem(&snt_exec_scope, &id)) {
			scope = id;
			*depth = lvl;
		}
	}
	return scope;
}

SEC("lsm/bprm_check_security")
int BPF_PROG(snt_bprm_check, struct linux_binprm *bprm, int ret)
{
	struct snt_cfg *c = get_cfg();
	if (ret || !c || !c->enabled)
		return ret;

	struct task_struct *t = bpf_get_current_task_btf();

	/*
	 * execve() from a non-leader thread: de_thread() will turn the current
	 * thread into the new leader and free the old one. Copy the group taint
	 * into the current thread's own storage now so it survives.
	 */
	if (t != t->group_leader) {
		struct snt_task *ls = task_get(t);
		if (ls && ls->taint) {
			struct snt_task *own = bpf_task_storage_get(&snt_task, t, 0,
						BPF_LOCAL_STORAGE_GET_F_CREATE);
			if (own) {
				own->taint |= ls->taint;
				own->first_taint_ns = ls->first_taint_ns;
			}
		}
	}

	struct snt_task *st = task_get(t);

	if (st && (st->taint & T_REVOKED) && (c->enforce & E_REVOKE)) {
		struct snt_event *e = ev_reserve(EV_REVOKED);
		if (e) {
			e->taint_before = e->taint_after = st->taint;
			e->verdict = V_DENY;
			bpf_ringbuf_submit(e, 0);
		}
		stat_inc(S_EXEC_DENIED);
		return -EPERM;
	}

	struct inode *inode = bprm->file->f_inode;

	/*
	 * Exec allow-list. bprm_check_security runs once per binfmt stage, so a
	 * script is checked both as the script and as its interpreter.
	 */
	if (cur_tgid() != c->agent_tgid) {
		__u32 depth = 0;
		__u64 scope = exec_scope_of_current(&depth);
		if (scope) {
			struct snt_exec_key xk = {};
			xk.scope = scope;
			xk.ino = BPF_CORE_READ(inode, i_ino);
			xk.dev = kdev_of(inode);
			if (!bpf_map_lookup_elem(&snt_exec_allow, &xk)) {
				int xv = verdict_of(c, E_EXEC_ALLOW, false);
				struct snt_event *e = ev_reserve(EV_EXEC_DENIED);
				if (e) {
					e->taint_before = e->taint_after = st ? st->taint : 0;
					e->ino = xk.ino;
					e->dev = xk.dev;
					e->aux = depth;
					e->verdict = xv;
					e->badge_id = st ? st->badge_id : 0;
					bpf_ringbuf_submit(e, 0);
				}
				if (xv == V_DENY) {
					stat_inc(S_EXEC_DENIED);
					return -EACCES;
				}
			}
		}
	}

	if (nlink_of(inode) != 0)
		return 0;

	/* Fileless execution: memfd_create + execveat, or a deleted file. */
	__u32 flags = st ? st->badge_flags : 0;
	int v = verdict_of(c, E_FILELESS, flags & B_ALLOW_FILELESS);
	__u64 ino = BPF_CORE_READ(inode, i_ino);
	__u32 dev = kdev_of(inode);
	__u64 before = st ? st->taint : 0;
	__u64 after = taint_current(T_FILELESS_EXEC, R_SELF, ino, dev);

	struct snt_event *e = ev_reserve(EV_FILELESS);
	if (e) {
		e->taint_before = before;
		e->taint_after = after;
		e->ino = ino;
		e->dev = dev;
		e->verdict = v;
		e->badge_id = st ? st->badge_id : 0;
		bpf_ringbuf_submit(e, 0);
	}
	if (v == V_DENY) {
		stat_inc(S_EXEC_DENIED);
		return -EACCES;
	}
	return 0;
}

SEC("tp_btf/sched_process_exec")
int BPF_PROG(snt_exec, struct task_struct *p, pid_t old_pid, struct linux_binprm *bprm)
{
	struct snt_cfg *c = get_cfg();
	if (!c || !c->enabled)
		return 0;

	struct inode *inode = bprm->file->f_inode;
	struct snt_badge_key k = {};
	k.ino = BPF_CORE_READ(inode, i_ino);
	k.dev = kdev_of(inode);
	struct snt_badge *b = bpf_map_lookup_elem(&snt_badges, &k);

	struct snt_task *st = task_get(p);
	if (!st) {
		if (!b)
			return 0;
		st = task_get_or_create(p);
		if (!st)
			return 0;
	}
	/* I2: privileges are replaced, never merged. */
	st->badge_flags = b ? b->flags : 0;
	st->badge_id = b ? b->id : 0;
	if (st->badge_flags & B_REVOKED)
		taint_add(st, T_REVOKED, R_SELF, k.ino, k.dev, 0);

	if (b || st->taint) {
		struct snt_event *e = ev_reserve(EV_EXEC);
		if (e) {
			e->taint_before = e->taint_after = st->taint;
			e->ino = k.ino;
			e->dev = k.dev;
			e->badge_id = st->badge_id;
			e->aux = st->badge_flags;
			bpf_ringbuf_submit(e, 0);
		}
	}
	return 0;
}

/* ------------------------------------------------------------------------ */
/* Files: SECRET labels and data-flow propagation through inodes            */
/* ------------------------------------------------------------------------ */

static __always_inline __u32 reason_for_label(__u64 label)
{
	return (label & T_SECRET_READ) ? R_OPEN_SECRET : R_READ_TAINTED;
}

SEC("lsm/file_open")
int BPF_PROG(snt_file_open, struct file *file, int ret)
{
	struct snt_cfg *c = get_cfg();
	if (ret || !c || !c->enabled || cur_tgid() == c->agent_tgid)
		return ret;

	/* Opening for write only moves no data out of the inode. */
	if (!(BPF_CORE_READ(file, f_mode) & FMODE_READ))
		return 0;
	struct inode *inode = file->f_inode;
	struct snt_inode_label *lab = bpf_inode_storage_get(&snt_inode, inode, 0, 0);
	if (lab && lab->taint)
		taint_current(lab->taint, reason_for_label(lab->taint),
			      BPF_CORE_READ(inode, i_ino), kdev_of(inode));
	return 0;
}

static __always_inline void mark_inode(struct inode *inode, __u64 bits)
{
	struct snt_inode_label *lab = bpf_inode_storage_get(&snt_inode, inode, 0,
					BPF_LOCAL_STORAGE_GET_F_CREATE);
	if (!lab)
		return;
	if ((BPF_CORE_READ(inode, i_mode) & S_IFMT) == S_IFIFO) {
		__u64 key = 0, t = lab->taint | bits;
		struct inode *ip = inode;
		bpf_probe_read_kernel(&key, sizeof(key), &ip);
		bpf_map_update_elem(&snt_fifo, &key, &t, BPF_ANY);
	}
	if ((lab->taint | bits) == lab->taint)
		return;
	__sync_fetch_and_or(&lab->taint, bits);

	struct snt_event *e = ev_reserve(EV_TAINT);
	if (e) {
		e->aux = R_INODE_TAINTED;
		e->ino = BPF_CORE_READ(inode, i_ino);
		e->dev = kdev_of(inode);
		e->taint_after = lab->taint;
		bpf_ringbuf_submit(e, 0);
	}
}

SEC("lsm/file_permission")
int BPF_PROG(snt_file_perm, struct file *file, int mask, int ret)
{
	struct snt_cfg *c = get_cfg();
	if (ret || !c || !c->enabled || cur_tgid() == c->agent_tgid)
		return ret;

	struct inode *inode = file->f_inode;

	if (mask & MAY_READ) {
		struct snt_inode_label *lab = bpf_inode_storage_get(&snt_inode, inode, 0, 0);
		if (lab && lab->taint)
			taint_current(lab->taint, reason_for_label(lab->taint),
				      BPF_CORE_READ(inode, i_ino), kdev_of(inode));
	}

	if (mask & MAY_WRITE) {
		struct task_struct *t = bpf_get_current_task_btf();
		struct snt_task *st = task_get(t);
		if (st && (st->taint & T_PROPAGATING)) {
			__u16 mode = BPF_CORE_READ(inode, i_mode);
			__u16 fmt = mode & S_IFMT;
			if (fmt == S_IFREG || fmt == S_IFIFO)
				mark_inode(inode, T_SECRET_DERIVED);
		}
	}
	return 0;
}

SEC("lsm/inode_free_security")
int BPF_PROG(snt_inode_free, struct inode *inode)
{
	__u64 key = 0;
	struct inode *ip = inode;
	bpf_probe_read_kernel(&key, sizeof(key), &ip);
	bpf_map_delete_elem(&snt_fifo, &key);
	return 0;
}

/*
 * Post-read propagation. A blocking read passes file_permission/
 * socket_recvmsg BEFORE it sleeps waiting for data, so a writer that taints
 * the pipe/socket afterwards would slip past the pre-hooks. These fexit
 * programs run after data was actually copied (ret > 0). The writer always
 * marks the object before its data is queued, so the mark is visible here.
 * Pipes and FIFOs: up to 6.14 both use pipe_read() as ->read_iter; since
 * 6.15 they are split into anon_pipe_read() and fifo_pipe_read(). All three
 * programs are compiled; the loader enables those whose target function is
 * present in the running kernel's BTF and refuses to start if neither
 * generation is complete (the relay protection would otherwise be silently
 * lost). read(), readv() and io_uring reads all pass through ->read_iter.
 */
static __always_inline int pipe_read_exit(struct kiocb *iocb, ssize_t ret)
{
	struct snt_cfg *c = get_cfg();
	if (ret <= 0 || !c || !c->enabled || cur_tgid() == c->agent_tgid)
		return 0;
	struct inode *inode = BPF_CORE_READ(iocb, ki_filp, f_inode);
	__u64 key = 0;
	bpf_probe_read_kernel(&key, sizeof(key), &inode);
	__u64 *t = bpf_map_lookup_elem(&snt_fifo, &key);
	if (t && *t)
		taint_current(*t, R_READ_TAINTED, BPF_CORE_READ(inode, i_ino), kdev_of(inode));
	return 0;
}

SEC("fexit/pipe_read")
int BPF_PROG(snt_pipe_read_exit, struct kiocb *iocb, struct iov_iter *to, ssize_t ret)
{
	return pipe_read_exit(iocb, ret);
}

SEC("fexit/anon_pipe_read")
int BPF_PROG(snt_anon_pipe_read_exit, struct kiocb *iocb, struct iov_iter *to, ssize_t ret)
{
	return pipe_read_exit(iocb, ret);
}

SEC("fexit/fifo_pipe_read")
int BPF_PROG(snt_fifo_pipe_read_exit, struct kiocb *iocb, struct iov_iter *to, ssize_t ret)
{
	return pipe_read_exit(iocb, ret);
}

SEC("fexit/sock_recvmsg")
int BPF_PROG(snt_sock_recvmsg_exit, struct socket *sock, struct msghdr *msg, int flags, int ret)
{
	struct snt_cfg *c = get_cfg();
	if (ret <= 0 || !c || !c->enabled || cur_tgid() == c->agent_tgid)
		return 0;
	struct sock *sk = sock->sk;
	if (!sk || BPF_CORE_READ(sk, __sk_common.skc_family) != AF_UNIX)
		return 0;
	struct snt_sock *ss = bpf_sk_storage_get(&snt_sock, sk, 0, 0);
	if (ss && ss->taint)
		taint_current(ss->taint, R_UNIX_RECV, 0, 0);
	return 0;
}

/* ------------------------------------------------------------------------ */
/* Memory: anonymous / fileless executable mappings                         */
/* ------------------------------------------------------------------------ */

static __always_inline int exec_mapping_check(struct snt_cfg *c, struct file *file,
					      __u64 prot)
{
	struct task_struct *t = bpf_get_current_task_btf();
	struct snt_task *st = task_get(t);
	__u32 flags = st ? st->badge_flags : 0;
	__u64 before = st ? st->taint : 0;
	__u32 type;
	__u64 bit;
	int v;
	__u64 ino = 0;
	__u32 dev = 0;

	if (!file) {
		type = EV_ANON_EXEC;
		bit = T_ANON_EXEC;
		v = verdict_of(c, E_ANON_EXEC, flags & B_ALLOW_ANON_EXEC);
	} else {
		struct inode *inode = file->f_inode;
		if (nlink_of(inode) != 0)
			return 0;
		type = EV_FILELESS;
		bit = T_FILELESS_EXEC;
		ino = BPF_CORE_READ(inode, i_ino);
		dev = kdev_of(inode);
		v = verdict_of(c, E_FILELESS, flags & B_ALLOW_FILELESS);
	}

	if (v == V_ALLOW)
		return 0;

	__u64 after = taint_current(bit, R_SELF, ino, dev);
	struct snt_event *e = ev_reserve(type);
	if (e) {
		e->taint_before = before;
		e->taint_after = after;
		e->verdict = v;
		e->aux = (__u32)prot;
		e->ino = ino;
		e->dev = dev;
		e->badge_id = st ? st->badge_id : 0;
		bpf_ringbuf_submit(e, 0);
	}
	return v == V_DENY ? -EPERM : 0;
}

SEC("lsm/mmap_file")
int BPF_PROG(snt_mmap_file, struct file *file, unsigned long reqprot,
	     unsigned long prot, unsigned long flags, int ret)
{
	struct snt_cfg *c = get_cfg();
	if (ret || !c || !c->enabled || cur_tgid() == c->agent_tgid)
		return ret;

	if (file) {
		struct inode *inode = file->f_inode;
		struct snt_inode_label *lab = bpf_inode_storage_get(&snt_inode, inode, 0, 0);
		if (lab && lab->taint)
			taint_current(lab->taint, R_MMAP_TAINTED,
				      BPF_CORE_READ(inode, i_ino), kdev_of(inode));
		if ((flags & MAP_SHARED) && (prot & PROT_WRITE)) {
			struct snt_task *st = task_get(bpf_get_current_task_btf());
			if (st && (st->taint & T_PROPAGATING))
				mark_inode(inode, T_SECRET_DERIVED);
		}
	}

	if (!(prot & PROT_EXEC))
		return 0;
	return exec_mapping_check(c, file, prot);
}

/* vm_area_struct flags moved between releases; resolve whichever exists. */
struct vm_area_struct___legacy {
	unsigned long vm_flags;
} __attribute__((preserve_access_index));
struct vm_area_struct___v618 {
	unsigned long __vm_flags;
} __attribute__((preserve_access_index));
struct vma_flags_bits___v7 {
	unsigned long __vma_flags[1];
} __attribute__((preserve_access_index));
struct vm_area_struct___v7 {
	struct vma_flags_bits___v7 flags;
} __attribute__((preserve_access_index));

static __always_inline unsigned long vma_flags(struct vm_area_struct *vma)
{
	if (bpf_core_field_exists(((struct vm_area_struct___v618 *)vma)->__vm_flags))
		return BPF_CORE_READ((struct vm_area_struct___v618 *)vma, __vm_flags);
	if (bpf_core_field_exists(((struct vm_area_struct___legacy *)vma)->vm_flags))
		return BPF_CORE_READ((struct vm_area_struct___legacy *)vma, vm_flags);
	return BPF_CORE_READ((struct vm_area_struct___v7 *)vma, flags.__vma_flags[0]);
}

SEC("lsm/file_mprotect")
int BPF_PROG(snt_mprotect, struct vm_area_struct *vma, unsigned long reqprot,
	     unsigned long prot, int ret)
{
	struct snt_cfg *c = get_cfg();
	if (ret || !c || !c->enabled || cur_tgid() == c->agent_tgid)
		return ret;
	if (!(prot & PROT_EXEC))
		return 0;
	if (vma_flags(vma) & VM_EXEC)
		return 0; /* already executable: not a new W->X transition */
	return exec_mapping_check(c, vma->vm_file, prot);
}

/* ------------------------------------------------------------------------ */
/* Network: provenance-based DLP                                             */
/* ------------------------------------------------------------------------ */

struct dst {
	__u16 family;
	__u16 port;      /* host order */
	__u8 addr[16];
	bool valid;
};

static __always_inline void v4_to_mapped(__u8 out[16], __be32 a)
{
	__builtin_memset(out, 0, 16);
	out[10] = 0xff;
	out[11] = 0xff;
	__builtin_memcpy(&out[12], &a, 4);
}

static __always_inline void dst_from_sockaddr(struct dst *d, void *uaddr)
{
	struct sockaddr_in6 sa = {};
	if (bpf_probe_read_kernel(&sa, sizeof(sa), uaddr))
		return;
	d->family = sa.sin6_family;
	if (sa.sin6_family == AF_INET) {
		struct sockaddr_in *s4 = (void *)&sa;
		v4_to_mapped(d->addr, s4->sin_addr.s_addr);
		d->port = bpf_ntohs(s4->sin_port);
		d->valid = true;
	} else if (sa.sin6_family == AF_INET6) {
		__builtin_memcpy(d->addr, &sa.sin6_addr, 16);
		d->port = bpf_ntohs(sa.sin6_port);
		d->valid = true;
	}
}

static __always_inline void dst_from_sock(struct dst *d, struct sock *sk)
{
	__u16 fam = BPF_CORE_READ(sk, __sk_common.skc_family);
	d->family = fam;
	d->port = bpf_ntohs(BPF_CORE_READ(sk, __sk_common.skc_dport));
	if (fam == AF_INET) {
		v4_to_mapped(d->addr, BPF_CORE_READ(sk, __sk_common.skc_daddr));
		d->valid = true;
	} else if (fam == AF_INET6) {
		BPF_CORE_READ_INTO(&d->addr, sk, __sk_common.skc_v6_daddr);
		d->valid = true;
	}
}

static __always_inline bool dst_allowed(struct dst *d)
{
	struct snt_lpm_key k = {};
	k.prefixlen = 128;
	__builtin_memcpy(k.addr, d->addr, 16);
	struct snt_allow *a = bpf_map_lookup_elem(&snt_allow, &k);
	if (!a)
		return false;
	if (a->nports == 0)
		return true;
#pragma unroll
	for (int i = 0; i < SNT_MAX_PORTS; i++) {
		if (i < a->nports && a->ports[i] == d->port)
			return true;
	}
	return false;
}

static __always_inline int egress_decide(struct snt_cfg *c, struct snt_task *st,
					 struct dst *d, __u16 family, bool inbound_sock)
{
	if (family == AF_UNIX || family == AF_NETLINK)
		return 0;

	if ((st->taint & T_REVOKED) && (c->enforce & E_REVOKE)) {
		struct snt_event *e = ev_reserve(EV_REVOKED);
		if (e) {
			e->taint_before = e->taint_after = st->taint;
			e->family = family;
			e->dport = d->port;
			__builtin_memcpy(e->daddr, d->addr, 16);
			e->verdict = V_DENY;
			e->badge_id = st->badge_id;
			bpf_ringbuf_submit(e, 0);
		}
		stat_inc(S_EGRESS_DENIED);
		return -EPERM;
	}

	if (!(st->taint & T_SECRET_ANY))
		return 0;

	bool ok = false;
	if (family == AF_INET || family == AF_INET6) {
		if (inbound_sock && (st->badge_flags & B_SECRET_HOLDER))
			ok = true;
		else if (d->valid)
			ok = dst_allowed(d);
	}
	if (ok)
		return 0;

	int v = (c->enforce & E_EGRESS) ? V_DENY : V_OBSERVE;
	struct snt_event *e = ev_reserve(EV_EGRESS);
	if (e) {
		e->taint_before = e->taint_after = st->taint;
		e->family = family;
		e->dport = d->port;
		__builtin_memcpy(e->daddr, d->addr, 16);
		e->verdict = v;
		e->badge_id = st->badge_id;
		bpf_ringbuf_submit(e, 0);
	}
	if (v == V_DENY) {
		stat_inc(S_EGRESS_DENIED);
		return -EPERM;
	}
	return 0;
}

SEC("lsm/socket_connect")
int BPF_PROG(snt_connect, struct socket *sock, struct sockaddr *address, int addrlen, int ret)
{
	struct snt_cfg *c = get_cfg();
	if (ret || !c || !c->enabled || cur_tgid() == c->agent_tgid)
		return ret;
	struct snt_task *st = task_get(bpf_get_current_task_btf());
	if (!st || !st->taint)
		return 0;

	struct dst d = {};
	dst_from_sockaddr(&d, address);
	__u16 family = BPF_CORE_READ(sock, sk, __sk_common.skc_family);
	/* AF_UNSPEC connect() on a datagram socket disconnects: harmless. */
	if (d.family == 0)
		return 0;
	return egress_decide(c, st, &d, family, false);
}

static __always_inline void unix_mark_sock(struct sock *sk, __u64 bits)
{
	if (!sk)
		return;
	struct snt_sock *ss = bpf_sk_storage_get(&snt_sock, sk, 0,
						 BPF_SK_STORAGE_GET_F_CREATE);
	if (!ss)
		return;
	if ((ss->taint | bits) == ss->taint)
		return;
	__sync_fetch_and_or(&ss->taint, bits);
}

SEC("lsm/socket_sendmsg")
int BPF_PROG(snt_sendmsg, struct socket *sock, struct msghdr *msg, int size, int ret)
{
	struct snt_cfg *c = get_cfg();
	if (ret || !c || !c->enabled || cur_tgid() == c->agent_tgid)
		return ret;
	struct snt_task *st = task_get(bpf_get_current_task_btf());
	if (!st || !st->taint)
		return 0;

	struct sock *sk = sock->sk;
	if (!sk)
		return 0;
	__u16 family = BPF_CORE_READ(sk, __sk_common.skc_family);

	if (family == AF_UNIX) {
		if (st->taint & T_PROPAGATING) {
			struct unix_sock *u = bpf_skc_to_unix_sock(sk);
			if (u)
				unix_mark_sock(u->peer, st->taint & T_PROPAGATING);
		}
		return 0;
	}

	struct dst d = {};
	void *name = BPF_CORE_READ(msg, msg_name);
	if (name)
		dst_from_sockaddr(&d, name);
	if (!d.valid)
		dst_from_sock(&d, sk);

	bool inbound = false;
	struct snt_sock *ss = bpf_sk_storage_get(&snt_sock, sk, 0, 0);
	if (ss && ss->inbound)
		inbound = true;
	return egress_decide(c, st, &d, family, inbound);
}

SEC("lsm/socket_recvmsg")
int BPF_PROG(snt_recvmsg, struct socket *sock, struct msghdr *msg, int size, int flags, int ret)
{
	struct snt_cfg *c = get_cfg();
	if (ret || !c || !c->enabled || cur_tgid() == c->agent_tgid)
		return ret;
	struct sock *sk = sock->sk;
	if (!sk || BPF_CORE_READ(sk, __sk_common.skc_family) != AF_UNIX)
		return 0;
	struct snt_sock *ss = bpf_sk_storage_get(&snt_sock, sk, 0, 0);
	if (ss && ss->taint)
		taint_current(ss->taint, R_UNIX_RECV, 0, 0);
	return 0;
}

SEC("lsm/unix_may_send")
int BPF_PROG(snt_unix_may_send, struct socket *sock, struct socket *other, int ret)
{
	struct snt_cfg *c = get_cfg();
	if (ret || !c || !c->enabled || cur_tgid() == c->agent_tgid)
		return ret;
	struct snt_task *st = task_get(bpf_get_current_task_btf());
	if (st && (st->taint & T_PROPAGATING))
		unix_mark_sock(other->sk, st->taint & T_PROPAGATING);
	return 0;
}

SEC("lsm/inet_csk_clone")
int BPF_PROG(snt_csk_clone, struct sock *newsk, const struct request_sock *req)
{
	struct snt_sock *ss = bpf_sk_storage_get(&snt_sock, newsk, 0,
						 BPF_SK_STORAGE_GET_F_CREATE);
	if (ss)
		ss->inbound = 1;
	return 0;
}

/* ------------------------------------------------------------------------ */
/* ptrace / process_vm_* / /proc/pid/mem                                     */
/* ------------------------------------------------------------------------ */

static __always_inline int ptrace_merge(struct snt_cfg *c, struct task_struct *tracer,
					struct task_struct *tracee)
{
	if (tracee->tgid == c->agent_tgid && tracer->tgid != c->agent_tgid &&
	    (c->enforce & E_SELF_PROT)) {
		struct snt_event *e = ev_reserve(EV_SELF_PROT);
		if (e) {
			e->aux = SP_PTRACE;
			e->verdict = V_DENY;
			e->peer_tgid = tracee->tgid;
			bpf_ringbuf_submit(e, 0);
		}
		return -EPERM;
	}

	struct snt_task *a = task_get(tracer);
	struct snt_task *b = task_get(tracee);
	__u64 ta = a ? a->taint & T_PROPAGATING : 0;
	__u64 tb = b ? b->taint & T_PROPAGATING : 0;
	if (ta == tb)
		return 0;

	__u32 flags = a ? a->badge_flags : 0;
	int v = verdict_of(c, E_PTRACE, flags & B_ALLOW_PTRACE);
	struct snt_event *e = ev_reserve(EV_PTRACE);
	if (e) {
		e->taint_before = ta;
		e->taint_after = ta | tb;
		e->peer_tgid = tracee->tgid;
		e->verdict = v;
		bpf_ringbuf_submit(e, 0);
	}
	if (v == V_DENY)
		return -EPERM;

	/* Access granted: data can now flow both ways. Merge. */
	__u64 u = ta | tb | T_PTRACE;
	a = task_get_or_create(tracer);
	if (a)
		taint_add(a, u, R_PTRACE_MERGE, 0, 0, tracee->tgid);
	b = task_get_or_create(tracee);
	if (b)
		taint_add(b, u, R_PTRACE_MERGE, 0, 0, tracer->tgid);
	return 0;
}

SEC("lsm/ptrace_access_check")
int BPF_PROG(snt_ptrace_access, struct task_struct *child, unsigned int mode, int ret)
{
	struct snt_cfg *c = get_cfg();
	if (ret || !c || !c->enabled)
		return ret;
	if (!(mode & PTRACE_MODE_ATTACH))
		return 0; /* read-level /proc access (ps, top): no data path */
	return ptrace_merge(c, bpf_get_current_task_btf(), child);
}

SEC("lsm/ptrace_traceme")
int BPF_PROG(snt_ptrace_traceme, struct task_struct *parent, int ret)
{
	struct snt_cfg *c = get_cfg();
	if (ret || !c || !c->enabled)
		return ret;
	return ptrace_merge(c, parent, bpf_get_current_task_btf());
}

/* ------------------------------------------------------------------------ */
/* Self-protection                                                           */
/* ------------------------------------------------------------------------ */

SEC("lsm/task_kill")
int BPF_PROG(snt_task_kill, struct task_struct *p, struct kernel_siginfo *info,
	     int sig, const struct cred *cred, int ret)
{
	struct snt_cfg *c = get_cfg();
	if (ret || !c || !c->enabled || !(c->enforce & E_SELF_PROT))
		return ret;
	if (sig == 0 || p->tgid != c->agent_tgid || cur_tgid() == c->agent_tgid)
		return 0;
	struct snt_task *st = task_get(bpf_get_current_task_btf());
	if (st && (st->badge_flags & B_ADMIN) && !(st->taint & ~T_IOURING))
		return 0; /* untainted admin tool */
	struct snt_event *e = ev_reserve(EV_SELF_PROT);
	if (e) {
		e->aux = SP_SIGNAL;
		e->verdict = V_DENY;
		e->peer_tgid = p->tgid;
		e->dport = sig;
		bpf_ringbuf_submit(e, 0);
	}
	return -EPERM;
}

static __always_inline bool snt_name(const char *kname)
{
	char n[5] = {};
	bpf_probe_read_kernel(n, 4, kname);
	return n[0] == 's' && n[1] == 'n' && n[2] == 't' && n[3] == '_';
}

static __always_inline int self_prot_deny(__u32 code)
{
	struct snt_event *e = ev_reserve(EV_SELF_PROT);
	if (e) {
		e->aux = code;
		e->verdict = V_DENY;
		bpf_ringbuf_submit(e, 0);
	}
	return -EPERM;
}

SEC("lsm/bpf_map")
int BPF_PROG(snt_bpf_map, struct bpf_map *map, fmode_t fmode, int ret)
{
	struct snt_cfg *c = get_cfg();
	if (ret || !c || !c->enabled || !(c->enforce & E_SELF_PROT))
		return ret;
	if (cur_tgid() == c->agent_tgid)
		return 0;
	if (snt_name(map->name))
		return self_prot_deny(SP_MAP_FD);
	return 0;
}

SEC("lsm/bpf_prog")
int BPF_PROG(snt_bpf_prog, struct bpf_prog *prog, int ret)
{
	struct snt_cfg *c = get_cfg();
	if (ret || !c || !c->enabled || !(c->enforce & E_SELF_PROT))
		return ret;
	if (cur_tgid() == c->agent_tgid)
		return 0;
	if (snt_name(prog->aux->name))
		return self_prot_deny(SP_PROG_FD);
	return 0;
}

SEC("lsm/bpf")
int BPF_PROG(snt_bpf_cmd, int cmd, union bpf_attr *attr, unsigned int size, bool kernel, int ret)
{
	struct snt_cfg *c = get_cfg();
	if (ret || kernel || !c || !c->enabled || !(c->enforce & E_SELF_PROT))
		return ret;
	if (cur_tgid() == c->agent_tgid)
		return 0;
	/* Links carry no name we can match: while protected, nobody else may
	 * obtain a link fd by id (which is the only way to detach ours). */
	if (cmd == BPF_LINK_GET_FD_BY_ID)
		return self_prot_deny(SP_LINK_FD);
	return 0;
}

/* ------------------------------------------------------------------------ */
/* BPF program load: helper inspection before the program can ever run      */
/* ------------------------------------------------------------------------ */

struct scan_ctx {
	__u64 base;   /* kernel address of prog->insnsi[0] */
	__u32 len;
	__u32 found;
};

static long scan_one(__u64 i, void *data)
{
	struct scan_ctx *s = data;
	if (i >= s->len)
		return 1;
	struct bpf_insn insn = {};
	if (bpf_probe_read_kernel(&insn, sizeof(insn), (void *)(s->base + i * sizeof(insn))))
		return 1;
	if (insn.code != (BPF_JMP | BPF_CALL) || insn.src_reg != 0)
		return 0;
	switch (insn.imm) {
	case BPF_FUNC_probe_write_user:   s->found |= H_PROBE_WRITE_USER; break;
	case BPF_FUNC_override_return:    s->found |= H_OVERRIDE_RETURN; break;
	case BPF_FUNC_send_signal:        s->found |= H_SEND_SIGNAL; break;
	case BPF_FUNC_send_signal_thread: s->found |= H_SEND_SIGNAL_THREAD; break;
	default: break;
	}
	return 0;
}

SEC("lsm/bpf_prog_load")
int BPF_PROG(snt_bpf_prog_load, struct bpf_prog *prog, union bpf_attr *attr,
	     struct bpf_token *token, bool kernel, int ret)
{
	struct snt_cfg *c = get_cfg();
	if (ret || kernel || !c || !c->enabled)
		return ret;
	if (cur_tgid() == c->agent_tgid)
		return 0;

	struct snt_task *st = task_get(bpf_get_current_task_btf());
	__u32 flags = st ? st->badge_flags : 0;
	__u64 before = st ? st->taint : 0;
	__u64 after = taint_current(T_BPF_LOAD, R_SELF, 0, 0);

	/* Launder the trusted pointer into a scalar address for probe reads. */
	struct bpf_prog *pp = prog;
	__u64 paddr = 0;
	bpf_probe_read_kernel(&paddr, sizeof(paddr), &pp);

	struct scan_ctx s = {};
	s.base = paddr + bpf_core_field_offset(struct bpf_prog, insnsi);
	s.len = prog->len;
	if (s.len > MAX_BPF_SCAN_INSNS) {
		s.len = MAX_BPF_SCAN_INSNS;
		s.found |= H_SCAN_TRUNCATED;
	}
	bpf_loop(s.len, scan_one, &s, 0);

	bool allowed = flags & B_ALLOW_BPF;
	int v = V_ALLOW;
	if (!allowed) {
		if (c->enforce & E_BPF_LOCK)
			v = V_DENY;
		else if (s.found & ~H_SCAN_TRUNCATED)
			v = (c->enforce & E_BPF) ? V_DENY : V_OBSERVE;
		else if (s.found & H_SCAN_TRUNCATED)
			v = (c->enforce & E_BPF) ? V_DENY : V_OBSERVE; /* fail closed */
	}

	struct snt_event *e = ev_reserve(EV_BPF_LOAD);
	if (e) {
		e->taint_before = before;
		e->taint_after = after;
		e->aux = s.found;
		e->verdict = v;
		e->badge_id = st ? st->badge_id : 0;
		e->ino = s.len;
		bpf_ringbuf_submit(e, 0);
	}
	return v == V_DENY ? -EPERM : 0;
}

/* ------------------------------------------------------------------------ */
/* Kernel module / kexec loading                                             */
/* ------------------------------------------------------------------------ */

static __always_inline bool is_kmod_id(int id)
{
	return id == READING_MODULE || id == READING_KEXEC_IMAGE ||
	       id == READING_KEXEC_INITRAMFS;
}

static __always_inline int kmod_decide(struct snt_cfg *c)
{
	struct snt_task *st = task_get(bpf_get_current_task_btf());
	__u32 flags = st ? st->badge_flags : 0;
	__u64 before = st ? st->taint : 0;
	__u64 after = taint_current(T_KMOD, R_SELF, 0, 0);
	int v = verdict_of(c, E_KMOD, flags & B_ALLOW_KMOD);
	struct snt_event *e = ev_reserve(EV_KMOD);
	if (e) {
		e->taint_before = before;
		e->taint_after = after;
		e->verdict = v;
		bpf_ringbuf_submit(e, 0);
	}
	return v == V_DENY ? -EPERM : 0;
}

SEC("lsm/kernel_read_file")
int BPF_PROG(snt_kread, struct file *file, enum kernel_read_file_id id, bool contents, int ret)
{
	struct snt_cfg *c = get_cfg();
	if (ret || !c || !c->enabled || !is_kmod_id(id))
		return ret;
	return kmod_decide(c);
}

SEC("lsm/kernel_load_data")
int BPF_PROG(snt_kload, enum kernel_load_data_id id, bool contents, int ret)
{
	struct snt_cfg *c = get_cfg();
	if (ret || !c || !c->enabled)
		return ret;
	if (id != LOADING_MODULE && id != LOADING_KEXEC_IMAGE && id != LOADING_KEXEC_INITRAMFS)
		return 0;
	return kmod_decide(c);
}

/* ------------------------------------------------------------------------ */
/* io_uring                                                                  */
/* ------------------------------------------------------------------------ */

SEC("lsm/uring_allowed")
int BPF_PROG(snt_uring_allowed, int ret)
{
	struct snt_cfg *c = get_cfg();
	if (ret || !c || !c->enabled || cur_tgid() == c->agent_tgid)
		return ret;
	struct snt_task *st = task_get(bpf_get_current_task_btf());
	__u32 flags = st ? st->badge_flags : 0;
	__u64 before = st ? st->taint : 0;
	__u64 after = taint_current(T_IOURING, R_SELF, 0, 0);
	int v = verdict_of(c, E_IOURING, flags & B_ALLOW_IOURING);
	if (before != after || v != V_OBSERVE) {
		struct snt_event *e = ev_reserve(EV_IOURING);
		if (e) {
			e->taint_before = before;
			e->taint_after = after;
			e->verdict = v;
			bpf_ringbuf_submit(e, 0);
		}
	}
	return v == V_DENY ? -EPERM : 0;
}

SEC("lsm/uring_sqpoll")
int BPF_PROG(snt_uring_sqpoll, int ret)
{
	struct snt_cfg *c = get_cfg();
	if (ret || !c || !c->enabled || cur_tgid() == c->agent_tgid)
		return ret;
	struct snt_task *st = task_get(bpf_get_current_task_btf());
	__u32 flags = st ? st->badge_flags : 0;
	int v = verdict_of(c, E_SQPOLL, flags & B_ALLOW_SQPOLL);
	if (v == V_ALLOW)
		return 0;
	struct snt_event *e = ev_reserve(EV_SQPOLL);
	if (e) {
		e->taint_before = e->taint_after = st ? st->taint : 0;
		e->verdict = v;
		bpf_ringbuf_submit(e, 0);
	}
	return v == V_DENY ? -EPERM : 0;
}

/* ------------------------------------------------------------------------ */
/* Per-cgroup byte accounting and quarantine (the stratified Kirchhoff      */
/* measurement and the CUT actuator).                                        */
/* ------------------------------------------------------------------------ */

static __always_inline int cg_account(struct __sk_buff *skb, bool egress)
{
	__u64 cgid = bpf_skb_cgroup_id(skb);
	struct snt_cg_stats *s = bpf_map_lookup_elem(&snt_cg, &cgid);
	if (!s) {
		struct snt_cg_stats zero = {};
		bpf_map_update_elem(&snt_cg, &cgid, &zero, BPF_NOEXIST);
		s = bpf_map_lookup_elem(&snt_cg, &cgid);
		if (!s)
			return 1;
	}
	if (bpf_map_lookup_elem(&snt_quar, &cgid)) {
		s->dropped_pkts += 1;
		return 0;
	}
	if (egress) {
		s->tx_bytes += skb->len;
		s->tx_pkts += 1;
	} else {
		s->rx_bytes += skb->len;
		s->rx_pkts += 1;
	}
	return 1;
}

SEC("cgroup_skb/egress")
int snt_cg_egress(struct __sk_buff *skb)
{
	return cg_account(skb, true);
}

SEC("cgroup_skb/ingress")
int snt_cg_ingress(struct __sk_buff *skb)
{
	return cg_account(skb, false);
}
