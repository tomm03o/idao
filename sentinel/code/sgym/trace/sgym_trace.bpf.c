// SPDX-License-Identifier: GPL-2.0
/*
 * sgym-trace: security-relevant syscall stream for the Sentinel gym.
 *
 * Only tasks whose cgroup v2 id is registered in `traced_cg` are traced, so the
 * gym can run many sandboxes on one kernel and attribute every event to its
 * episode. Arguments that live in user memory (paths, sockaddr, argv[0]) are
 * copied at syscall entry, while the result and every fd-derived datum (the
 * resolved path of an opened file, the peer of a socket) are taken at exit.
 * Paths are rebuilt with a dentry/mount walk that stops at the task's own root,
 * so a chrooted sandbox sees the same absolute paths a real host would.
 */
#include "vmlinux.h"
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>
#include <bpf/bpf_core_read.h>
#include <bpf/bpf_endian.h>
#include "strace.h"

char LICENSE[] SEC("license") = "GPL";

#define AF_UNIX 1
#define AF_INET 2
#define AF_INET6 10
#define PROT_EXEC 0x4
#define MAP_ANONYMOUS 0x20
#define S_IFMT 00170000
#define S_IFSOCK 0140000

struct {
	__uint(type, BPF_MAP_TYPE_HASH);
	__uint(max_entries, 4096);
	__type(key, __u64);
	__type(value, __u32);
} traced_cg SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_ARRAY);
	__uint(max_entries, SG_MAXNR);
	__type(key, __u32);
	__type(value, __u8);
} wanted SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_LRU_HASH);
	__uint(max_entries, 32768);
	__type(key, __u32);
	__type(value, struct sg_event);
} inflight SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
	__uint(max_entries, 1);
	__type(key, __u32);
	__type(value, struct sg_event);
} scratch SEC(".maps");

struct {
	__uint(type, BPF_MAP_TYPE_RINGBUF);
	__uint(max_entries, 64 << 20);
} events SEC(".maps");

/* never written: source for zeroing the 1.2 KB scratch record */
struct {
	__uint(type, BPF_MAP_TYPE_ARRAY);
	__uint(max_entries, 1);
	__type(key, __u32);
	__type(value, struct sg_event);
} zero_ev SEC(".maps");

static __always_inline struct sg_event *fresh(void)
{
	__u32 z = 0;
	struct sg_event *e = bpf_map_lookup_elem(&scratch, &z);
	struct sg_event *zero = bpf_map_lookup_elem(&zero_ev, &z);
	if (!e || !zero)
		return NULL;
	bpf_probe_read_kernel(e, sizeof(*e), zero);
	return e;
}

/* counters: 0 emitted, 1 ringbuf drops, 2 inflight misses */
struct {
	__uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
	__uint(max_entries, 4);
	__type(key, __u32);
	__type(value, __u64);
} stats SEC(".maps");

static __always_inline void bump(__u32 i)
{
	__u64 *v = bpf_map_lookup_elem(&stats, &i);
	if (v)
		(*v)++;
}

static __always_inline bool traced(void)
{
	__u64 cg = bpf_get_current_cgroup_id();
	return bpf_map_lookup_elem(&traced_cg, &cg) != NULL;
}

/* pid number of `p` at namespace level `lvl` (0 if `p` does not live that deep) */
static __always_inline __u32 pid_at(struct pid *p, unsigned int lvl)
{
	if (!p || BPF_CORE_READ(p, level) < lvl)
		return 0;
	struct upid u = {};
	bpf_probe_read_kernel(&u, sizeof(u), &p->numbers[lvl & 31]);
	return u.nr;
}

/*
 * Sandboxes run in their own pid namespace: report pids as the task sees them
 * (pid 1 = sandbox init), so pids, ppids, clone() results and kill() targets
 * all live in the same numbering, exactly as on a real host.
 */
static __always_inline void task_pids(struct sg_event *e, struct task_struct *t)
{
	struct pid *tp = BPF_CORE_READ(t, thread_pid);
	unsigned int lvl = BPF_CORE_READ(tp, level);
	e->tid = pid_at(tp, lvl);
	e->pid = pid_at(BPF_CORE_READ(t, group_leader, thread_pid), lvl);
	e->ppid = pid_at(BPF_CORE_READ(t, real_parent, group_leader, thread_pid), lvl);
}

static __always_inline void fill_task(struct sg_event *e, struct task_struct *t)
{
	e->ts_ns = bpf_ktime_get_ns();
	e->cgid = bpf_get_current_cgroup_id();
	e->uid = (__u32)bpf_get_current_uid_gid();
	task_pids(e, t);
	e->mntns = BPF_CORE_READ(t, nsproxy, mnt_ns, ns.inum);
	bpf_get_current_comm(e->comm, sizeof(e->comm));
	struct file *xf = BPF_CORE_READ(t, mm, exe_file);
	if (xf) {
		e->exe_ino = BPF_CORE_READ(xf, f_inode, i_ino);
		e->exe_dev = BPF_CORE_READ(xf, f_inode, i_sb, s_dev);
		e->flags |= SG_F_EXE;
	}
}

/* Rebuild the path of (dentry, vfsmount) up to the task root, leaf first. */
static __always_inline void walk_path(struct sg_event *e, struct dentry *d, struct vfsmount *vm)
{
	struct task_struct *t = bpf_get_current_task_btf();
	struct dentry *root_d = BPF_CORE_READ(t, fs, root.dentry);
	struct vfsmount *root_m = BPF_CORE_READ(t, fs, root.mnt);
	struct mount *mnt = container_of(vm, struct mount, mnt);
	__u32 n = 0;

	e->flags |= SG_F_PATH_WALK;
#pragma unroll
	for (int i = 0; i < SG_NCOMP + 6; i++) {
		if (d == root_d && vm == root_m)
			goto out;
		struct dentry *mroot = BPF_CORE_READ(mnt, mnt.mnt_root);
		if (d == mroot) {
			struct mount *mp = BPF_CORE_READ(mnt, mnt_parent);
			if (mp == mnt) {
				/* internal mount, unreachable from the task root */
				e->flags |= SG_F_PSEUDO;
				e->sb_magic = BPF_CORE_READ(d, d_sb, s_magic);
				goto out;
			}
			d = BPF_CORE_READ(mnt, mnt_mountpoint);
			mnt = mp;
			vm = &mp->mnt;
			continue;
		}
		if (n >= SG_NCOMP) {
			e->flags |= SG_F_WALK_TRUNC;
			goto out;
		}
		const unsigned char *name = BPF_CORE_READ(d, d_name.name);
		__u32 k = n;
		if (k < SG_NCOMP)
			bpf_probe_read_kernel_str(e->comp[k], SG_COMPLEN, name);
		n++;
		struct dentry *p = BPF_CORE_READ(d, d_parent);
		if (p == d) {
			/* disconnected/pseudo dentry (pipe, socket, anon inode) */
			e->flags |= SG_F_PSEUDO;
			e->sb_magic = BPF_CORE_READ(d, d_sb, s_magic);
			goto out;
		}
		d = p;
	}
	e->flags |= SG_F_WALK_TRUNC;
out:
	e->ncomp = n;
}

static __always_inline struct file *fd_file(int fd)
{
	if (fd < 0)
		return NULL;
	struct task_struct *t = bpf_get_current_task_btf();
	struct files_struct *files = BPF_CORE_READ(t, files);
	if (!files)
		return NULL;
	struct fdtable *fdt = BPF_CORE_READ(files, fdt);
	unsigned int max = BPF_CORE_READ(fdt, max_fds);
	if ((unsigned int)fd >= max)
		return NULL;
	struct file **fds = BPF_CORE_READ(fdt, fd);
	struct file *f = NULL;
	bpf_probe_read_kernel(&f, sizeof(f), &fds[fd]);
	return f;
}

static __always_inline void walk_fd(struct sg_event *e, int fd)
{
	struct file *f = fd_file(fd);
	if (!f)
		return;
	walk_path(e, BPF_CORE_READ(f, f_path.dentry), BPF_CORE_READ(f, f_path.mnt));
}

static __always_inline struct sock *fd_sock(int fd)
{
	struct file *f = fd_file(fd);
	if (!f)
		return NULL;
	umode_t mode = BPF_CORE_READ(f, f_inode, i_mode);
	if ((mode & S_IFMT) != S_IFSOCK)
		return NULL;
	struct socket *so = BPF_CORE_READ(f, private_data);
	if (!so)
		return NULL;
	return BPF_CORE_READ(so, sk);
}

/* peer (remote) or local endpoint of a socket */
static __always_inline void sock_endpoint(struct sg_event *e, struct sock *sk, bool local)
{
	if (!sk)
		return;
	__u16 fam = BPF_CORE_READ(sk, __sk_common.skc_family);
	e->fam = fam;
	e->flags |= SG_F_SOCKADDR;
	if (fam == AF_INET) {
		__u32 a = local ? BPF_CORE_READ(sk, __sk_common.skc_rcv_saddr)
				: BPF_CORE_READ(sk, __sk_common.skc_daddr);
		__builtin_memcpy(e->addr, &a, 4);
	} else if (fam == AF_INET6) {
		if (local)
			BPF_CORE_READ_INTO(&e->addr, sk, __sk_common.skc_v6_rcv_saddr);
		else
			BPF_CORE_READ_INTO(&e->addr, sk, __sk_common.skc_v6_daddr);
	}
	if (local)
		e->port = BPF_CORE_READ(sk, __sk_common.skc_num);
	else
		e->port = bpf_ntohs(BPF_CORE_READ(sk, __sk_common.skc_dport));
}

static __always_inline void user_sockaddr(struct sg_event *e, const void *uaddr, __u64 len)
{
	if (!uaddr || len < 2)
		return;
	__u16 fam = 0;
	if (bpf_probe_read_user(&fam, sizeof(fam), uaddr))
		return;
	e->fam = fam;
	e->flags |= SG_F_SOCKADDR;
	if (fam == AF_INET && len >= 8) {
		__u16 p;
		bpf_probe_read_user(&p, 2, uaddr + 2);
		e->port = bpf_ntohs(p);
		bpf_probe_read_user(e->addr, 4, uaddr + 4);
	} else if (fam == AF_INET6 && len >= 24) {
		__u16 p;
		bpf_probe_read_user(&p, 2, uaddr + 2);
		e->port = bpf_ntohs(p);
		bpf_probe_read_user(e->addr, 16, uaddr + 8);
	} else if (fam == AF_UNIX && len > 2) {
		bpf_probe_read_user_str(e->sun_path, sizeof(e->sun_path), uaddr + 2);
		if (e->sun_path[0] == 0) /* abstract socket: keep the name after the NUL */
			bpf_probe_read_user(e->sun_path, sizeof(e->sun_path) - 1, uaddr + 2);
	}
}

static __always_inline void ustr(struct sg_event *e, const char *p)
{
	if (p && bpf_probe_read_user_str(e->ustr, sizeof(e->ustr), p) > 0)
		e->flags |= SG_F_USTR;
}

/* syscall numbers (x86_64) */
enum {
	NR_read = 0, NR_write = 1, NR_open = 2, NR_mmap = 9, NR_mprotect = 10,
	NR_readv = 19, NR_writev = 20, NR_access = 21, NR_dup2 = 33,
	NR_socket = 41, NR_connect = 42, NR_accept = 43, NR_sendto = 44,
	NR_recvfrom = 45, NR_sendmsg = 46, NR_recvmsg = 47, NR_bind = 49,
	NR_listen = 50, NR_clone = 56, NR_fork = 57, NR_vfork = 58,
	NR_execve = 59, NR_kill = 62, NR_truncate = 76, NR_ftruncate = 77,
	NR_getdents = 78, NR_chdir = 80, NR_fchdir = 81, NR_rename = 82,
	NR_mkdir = 83, NR_rmdir = 84, NR_creat = 85, NR_link = 86,
	NR_unlink = 87, NR_symlink = 88, NR_chmod = 90, NR_fchmod = 91,
	NR_chown = 92, NR_fchown = 93, NR_lchown = 94, NR_ptrace = 101,
	NR_setuid = 105, NR_setgid = 106, NR_setreuid = 113, NR_setregid = 114,
	NR_setresuid = 117, NR_setresgid = 119, NR_capset = 126,
	NR_pivot_root = 155, NR_prctl = 157, NR_chroot = 161, NR_mount = 165,
	NR_umount2 = 166, NR_reboot = 169, NR_sethostname = 170,
	NR_init_module = 175, NR_delete_module = 176, NR_tkill = 200,
	NR_getdents64 = 217, NR_tgkill = 234, NR_kexec_load = 246,
	NR_openat = 257, NR_mkdirat = 258, NR_fchownat = 260, NR_unlinkat = 263,
	NR_renameat = 264, NR_linkat = 265, NR_symlinkat = 266,
	NR_fchmodat = 268, NR_faccessat = 269, NR_unshare = 272,
	NR_accept4 = 288, NR_dup3 = 292, NR_setns = 308,
	NR_process_vm_readv = 310, NR_process_vm_writev = 311,
	NR_finit_module = 313, NR_renameat2 = 316, NR_seccomp = 317,
	NR_memfd_create = 319, NR_bpf = 321, NR_execveat = 322,
	NR_sendmmsg = 307, NR_io_uring_setup = 425, NR_clone3 = 435,
	NR_openat2 = 437, NR_faccessat2 = 439,
};

SEC("tp_btf/sys_enter")
int BPF_PROG(sg_enter, struct pt_regs *regs, long id)
{
	if (id < 0 || id >= SG_MAXNR)
		return 0;
	__u32 nr = id;
	__u8 *w = bpf_map_lookup_elem(&wanted, &nr);
	if (!w || !*w)
		return 0;
	if (!traced())
		return 0;

	__u64 a0 = regs->di, a1 = regs->si, a2 = regs->dx, a3 = regs->r10, a4 = regs->r8, a5 = regs->r9;

	/* cheap pre-filters that avoid any copy */
	switch (nr) {
	case NR_read: case NR_write: case NR_readv: case NR_writev:
	case NR_recvfrom: case NR_recvmsg: case NR_sendmsg: case NR_sendmmsg:
		if (!fd_sock((int)a0))
			return 0;
		break;
	case NR_mmap:
		if (!(a2 & PROT_EXEC) || !(a3 & MAP_ANONYMOUS))
			return 0;
		break;
	case NR_mprotect:
		if (!(a2 & PROT_EXEC))
			return 0;
		break;
	}

	struct sg_event *e = fresh();
	if (!e)
		return 0;
	struct task_struct *t = bpf_get_current_task_btf();
	fill_task(e, t);
	e->kind = SG_SYSCALL;
	e->nr = nr;
	e->a[0] = a0; e->a[1] = a1; e->a[2] = a2; e->a[3] = a3; e->a[4] = a4; e->a[5] = a5;

	switch (nr) {
	case NR_open: case NR_creat: case NR_access: case NR_truncate: case NR_chdir:
	case NR_mkdir: case NR_rmdir: case NR_unlink: case NR_chmod: case NR_chown:
	case NR_lchown: case NR_chroot: case NR_pivot_root: case NR_umount2:
		ustr(e, (const char *)a0);
		break;
	case NR_openat: case NR_openat2: case NR_mkdirat: case NR_fchownat: case NR_unlinkat:
	case NR_fchmodat: case NR_faccessat: case NR_faccessat2: case NR_rename: case NR_link:
	case NR_symlink: case NR_mount:
		ustr(e, (const char *)a1);
		break;
	case NR_symlinkat:
		ustr(e, (const char *)a2);
		break;
	case NR_renameat: case NR_renameat2: case NR_linkat:
		ustr(e, (const char *)a3);
		break;
	case NR_execve: {
		ustr(e, (const char *)a0);
		const char *argv0 = NULL;
		if (a1 && !bpf_probe_read_user(&argv0, sizeof(argv0), (const void *)a1) && argv0 &&
		    bpf_probe_read_user_str(e->argv0, sizeof(e->argv0), argv0) > 0)
			e->flags |= SG_F_ARGV0;
		break;
	}
	case NR_execveat: {
		ustr(e, (const char *)a1);
		const char *argv0 = NULL;
		if (a2 && !bpf_probe_read_user(&argv0, sizeof(argv0), (const void *)a2) && argv0 &&
		    bpf_probe_read_user_str(e->argv0, sizeof(e->argv0), argv0) > 0)
			e->flags |= SG_F_ARGV0;
		break;
	}
	case NR_memfd_create: case NR_delete_module:
		ustr(e, (const char *)a0);
		break;
	case NR_fchmod: case NR_fchown: case NR_ftruncate: case NR_getdents:
	case NR_getdents64: case NR_fchdir: case NR_finit_module:
		walk_fd(e, (int)a0);
		break;
	case NR_connect: case NR_bind:
		user_sockaddr(e, (const void *)a1, a2);
		break;
	case NR_sendto:
		if (a4)
			user_sockaddr(e, (const void *)a4, a5);
		else
			sock_endpoint(e, fd_sock((int)a0), false);
		if (fd_sock((int)a0))
			e->flags |= SG_F_SOCKFD;
		break;
	case NR_read: case NR_write: case NR_readv: case NR_writev:
	case NR_recvfrom: case NR_recvmsg: case NR_sendmsg: case NR_sendmmsg:
		sock_endpoint(e, fd_sock((int)a0), false);
		e->flags |= SG_F_SOCKFD;
		break;
	case NR_listen:
		sock_endpoint(e, fd_sock((int)a0), true);
		break;
	case NR_dup2: case NR_dup3: {
		struct sock *sk = fd_sock((int)a0);
		if (sk) {
			sock_endpoint(e, sk, false);
			e->flags |= SG_F_SOCKFD;
		} else {
			walk_fd(e, (int)a0);
		}
		break;
	}
	case NR_clone3: {
		__u64 fl = 0;
		if (a0)
			bpf_probe_read_user(&fl, sizeof(fl), (const void *)a0);
		e->a[0] = fl; /* report clone3 flags where clone has them */
		break;
	}
	}

	__u32 tid = (__u32)bpf_get_current_pid_tgid();  /* global tid: unique key across namespaces */
	bpf_map_update_elem(&inflight, &tid, e, BPF_ANY);
	return 0;
}

SEC("tp_btf/sys_exit")
int BPF_PROG(sg_exit, struct pt_regs *regs, long ret)
{
	__u32 tid = (__u32)bpf_get_current_pid_tgid();
	struct sg_event *e = bpf_map_lookup_elem(&inflight, &tid);
	if (!e)
		return 0;
	e->ret = ret;
	e->ts_ns = bpf_ktime_get_ns();
	struct task_struct *t = bpf_get_current_task_btf();

	switch (e->nr) {
	case NR_open: case NR_openat: case NR_openat2: case NR_creat:
		if (ret >= 0)
			walk_fd(e, (int)ret);
		break;
	case NR_execve: case NR_execveat:
		if (ret == 0) {
			/* new image: refresh comm/exe and resolve the executable path */
			bpf_get_current_comm(e->comm, sizeof(e->comm));
			struct file *xf = BPF_CORE_READ(t, mm, exe_file);
			if (xf) {
				e->exe_ino = BPF_CORE_READ(xf, f_inode, i_ino);
				e->exe_dev = BPF_CORE_READ(xf, f_inode, i_sb, s_dev);
				walk_path(e, BPF_CORE_READ(xf, f_path.dentry), BPF_CORE_READ(xf, f_path.mnt));
			}
			task_pids(e, t);  /* a multithreaded exec makes the caller the leader */
		}
		break;
	case NR_accept: case NR_accept4:
		if (ret >= 0) {
			sock_endpoint(e, fd_sock((int)ret), false);
			e->flags |= SG_F_SOCKFD;
		}
		break;
	case NR_connect:
		/* keep the user sockaddr; the socket is connected only on success */
		break;
	case NR_setuid: case NR_setgid: case NR_setreuid: case NR_setregid:
	case NR_setresuid: case NR_setresgid:
		e->uid = (__u32)bpf_get_current_uid_gid();
		break;
	}

	if (bpf_ringbuf_output(&events, e, sizeof(*e), 0))
		bump(1);
	else
		bump(0);
	bpf_map_delete_elem(&inflight, &tid);
	return 0;
}

SEC("tp_btf/sched_process_fork")
int BPF_PROG(sg_fork, struct task_struct *parent, struct task_struct *child)
{
	if (!traced())
		return 0;
	struct sg_event *e = fresh();
	if (!e)
		return 0;
	fill_task(e, bpf_get_current_task_btf());
	e->kind = SG_PROC_FORK;
	{
		struct pid *cp = BPF_CORE_READ(child, thread_pid);
		unsigned int lvl = BPF_CORE_READ(cp, level);
		e->a[0] = pid_at(cp, lvl);
		e->child_pid = pid_at(BPF_CORE_READ(child, group_leader, thread_pid), lvl);
	}
	if (bpf_ringbuf_output(&events, e, sizeof(*e), 0))
		bump(1);
	else
		bump(0);
	return 0;
}

SEC("tp_btf/sched_process_exit")
int BPF_PROG(sg_pexit, struct task_struct *p)
{
	if (!traced())
		return 0;
	struct sg_event *e = fresh();
	if (!e)
		return 0;
	fill_task(e, p);
	e->kind = SG_PROC_EXIT;
	e->ret = BPF_CORE_READ(p, exit_code);
	if (bpf_ringbuf_output(&events, e, sizeof(*e), 0))
		bump(1);
	else
		bump(0);
	return 0;
}
