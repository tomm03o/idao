/* SPDX-License-Identifier: (GPL-2.0-only OR Apache-2.0) */
/*
 * Sentinel Core — ABI shared between the eBPF programs and the userspace agent.
 *
 * Every struct here is mirrored in crates/sentinel-agent/src/abi.rs with
 * #[repr(C)] and compile-time size/offset assertions. Change both or neither.
 */
#ifndef SENTINEL_H
#define SENTINEL_H

/* ---------------------------------------------------------------------------
 * Taint bits (per thread-group, monotonic: bits are only ever OR-ed in).
 * ------------------------------------------------------------------------- */
#define T_SECRET_READ     (1ULL << 0)  /* opened/read an inode labelled SECRET          */
#define T_SECRET_DERIVED  (1ULL << 1)  /* received data from a SECRET-tainted writer    */
#define T_FILELESS_EXEC   (1ULL << 2)  /* executed an unlinked inode (memfd, deleted)   */
#define T_ANON_EXEC       (1ULL << 3)  /* created executable anonymous memory           */
#define T_IOURING         (1ULL << 4)  /* created an io_uring instance                  */
#define T_BPF_LOAD        (1ULL << 5)  /* loaded a BPF program                          */
#define T_PTRACE          (1ULL << 6)  /* ptrace / process_vm_* / /proc/pid/mem peer    */
#define T_KMOD            (1ULL << 7)  /* attempted kernel module load                  */
#define T_REVOKED         (1ULL << 63) /* CUT by the fusion gate: no egress, no exec    */

#define T_SECRET_ANY      (T_SECRET_READ | T_SECRET_DERIVED)
/* Bits that travel along data flows (file, pipe, unix socket, ptrace). */
#define T_PROPAGATING     (T_SECRET_READ | T_SECRET_DERIVED)

/* ---------------------------------------------------------------------------
 * Badge flags: privileges bound to the identity (dev, ino) of the executable.
 * Replaced (never merged) on every execve: privileges do not survive exec,
 * taint does.
 * ------------------------------------------------------------------------- */
#define B_ALLOW_ANON_EXEC  (1U << 0)  /* JIT runtimes                                  */
#define B_ALLOW_IOURING    (1U << 1)
#define B_ALLOW_SQPOLL     (1U << 2)
#define B_SECRET_HOLDER    (1U << 3)  /* may answer on inbound sockets while tainted   */
#define B_TAINT_SINK       (1U << 4)  /* never acquires propagated taint (log sinks)   */
#define B_ALLOW_BPF        (1U << 5)
#define B_ALLOW_PTRACE     (1U << 6)  /* debuggers                                     */
#define B_ALLOW_FILELESS   (1U << 7)
#define B_ALLOW_KMOD       (1U << 8)
#define B_ADMIN            (1U << 9)  /* may signal the agent (sentinelctl)            */
#define B_REVOKED          (1U << 31) /* identity revoked by the fusion gate: every     */
                                      /* process executing it starts with T_REVOKED   */

/* ---------------------------------------------------------------------------
 * Enforcement switches (cfg.enforce). A rule that is not enforced is still
 * evaluated and reported as an "observe" verdict.
 * ------------------------------------------------------------------------- */
#define E_EGRESS      (1U << 0)
#define E_FILELESS    (1U << 1)
#define E_ANON_EXEC   (1U << 2)
#define E_IOURING     (1U << 3)
#define E_SQPOLL      (1U << 4)
#define E_BPF         (1U << 5)   /* deny dangerous helpers                         */
#define E_BPF_LOCK    (1U << 6)   /* deny every non-agent BPF program load          */
#define E_KMOD        (1U << 7)
#define E_PTRACE      (1U << 8)   /* deny ptrace between tainted/untainted tasks    */
#define E_SELF_PROT   (1U << 9)   /* protect agent process, maps, progs, links      */
#define E_REVOKE      (1U << 10)  /* honour T_REVOKED                               */
#define E_EXEC_ALLOW  (1U << 11)  /* per-cgroup execve allow-list                   */

/* ---------------------------------------------------------------------------
 * Event types (ring buffer).
 * ------------------------------------------------------------------------- */
enum snt_event_type {
	EV_TAINT        = 1,  /* taint bits changed; aux = reason (enum snt_reason) */
	EV_EGRESS       = 2,  /* egress decision on a tainted task                  */
	EV_FILELESS     = 3,
	EV_ANON_EXEC    = 4,
	EV_IOURING      = 5,
	EV_SQPOLL       = 6,
	EV_BPF_LOAD     = 7,  /* aux = bitmap of dangerous helpers found             */
	EV_KMOD         = 8,
	EV_PTRACE       = 9,
	EV_SELF_PROT    = 10, /* aux = what was attempted                             */
	EV_EXEC         = 11, /* badge assignment on exec                             */
	EV_REVOKED      = 12, /* action refused because the task is revoked           */
	EV_EXEC_DENIED  = 13, /* execve outside the cgroup allow-list; aux = scope depth */
};

enum snt_reason {
	R_OPEN_SECRET     = 1,
	R_READ_TAINTED    = 2,  /* read from a tainted inode (file/pipe/fifo)  */
	R_UNIX_RECV       = 3,
	R_PTRACE_MERGE    = 4,
	R_FORK            = 5,
	R_EXEC_CARRY      = 6,
	R_SELF            = 7,  /* the task itself performed the tainting act  */
	R_MMAP_TAINTED    = 8,
	R_INODE_TAINTED   = 9,  /* event describes an inode that became tainted (ino/dev set) */
	R_SOCK_TAINTED    = 10, /* a unix socket became tainted                               */
};

/* verdict field */
#define V_ALLOW    0
#define V_OBSERVE  1  /* rule matched, enforcement off */
#define V_DENY     2

/* helper bitmap reported by EV_BPF_LOAD */
#define H_PROBE_WRITE_USER   (1U << 0)
#define H_OVERRIDE_RETURN    (1U << 1)
#define H_SEND_SIGNAL        (1U << 2)
#define H_SEND_SIGNAL_THREAD (1U << 3)
#define H_SCAN_TRUNCATED     (1U << 31)

/* self-protection aux codes */
#define SP_SIGNAL   1
#define SP_MAP_FD   2
#define SP_PROG_FD  3
#define SP_LINK_FD  4
#define SP_PTRACE   5

struct snt_task {
	__u64 taint;
	__u64 first_taint_ns;   /* monotonic ns of the first non-zero taint      */
	__u32 badge_flags;
	__u32 badge_id;         /* 0 = no badge                                  */
};

struct snt_inode_label {
	__u64 taint;            /* bits a reader of this inode acquires          */
};

struct snt_sock {
	__u64 taint;            /* AF_UNIX: bits a receiver acquires             */
	__u32 inbound;          /* AF_INET*: created by accept() (inet_csk_clone) */
	__u32 _pad;
};

struct snt_badge_key {
	__u64 ino;
	__u32 dev;              /* kernel dev_t encoding: (major << 20) | minor  */
	__u32 _pad;
};

struct snt_badge {
	__u32 flags;
	__u32 id;
};

/* LPM key: 16-byte IPv6 address (IPv4 stored as ::ffff:a.b.c.d). */
struct snt_lpm_key {
	__u32 prefixlen;
	__u8  addr[16];
};

#define SNT_MAX_PORTS 8
struct snt_allow {
	__u16 nports;           /* 0 = any port                                  */
	__u16 ports[SNT_MAX_PORTS];
};

/*
 * Exec allow-list. snt_exec_scope: cgroup id -> 1 for every cgroup that has an
 * allow-list (it governs its whole subtree; the deepest configured ancestor
 * wins). snt_exec_allow: (scope cgroup id, executable dev, ino) -> 1.
 */
#define SNT_EXEC_MAX_DEPTH 16
struct snt_exec_key {
	__u64 scope;
	__u64 ino;
	__u32 dev;
	__u32 _pad;
};

struct snt_cfg {
	__u32 enforce;          /* E_* bits                                      */
	__u32 agent_tgid;
	__u32 enabled;          /* 0 = all programs return immediately (allow)   */
	__u32 _pad;
};

struct snt_cg_stats {
	__u64 tx_bytes;
	__u64 tx_pkts;
	__u64 rx_bytes;
	__u64 rx_pkts;
	__u64 dropped_pkts;     /* dropped by quarantine                         */
};

/* Global counters (array map, index = enum). */
enum snt_stat {
	S_RB_DROPS = 0,         /* ring buffer full                               */
	S_EGRESS_DENIED,
	S_EXEC_DENIED,
	S_MAX,
};

struct snt_event {
	__u64 ts_ns;
	__u64 cgroup_id;
	__u64 taint_before;
	__u64 taint_after;
	__u64 ino;              /* file/exe inode when relevant                   */
	__u32 type;             /* enum snt_event_type                            */
	__u32 tgid;
	__u32 pid;
	__u32 uid;
	__u32 dev;
	__u32 aux;              /* reason / helper bitmap / sp code / prot bits   */
	__s32 verdict;          /* V_*                                            */
	__u32 badge_id;
	__u16 family;
	__u16 dport;            /* host byte order                                */
	__u8  daddr[16];        /* IPv6 or ::ffff:IPv4                            */
	__u32 peer_tgid;        /* ptrace/kill/peer target                        */
	char  comm[16];
	__u64 exe_ino;          /* identity of the acting program, read in-kernel */
	__u32 exe_dev;          /* (current->mm->exe_file), race-free vs. exit    */
	__u32 ppid;             /* tgid of current->real_parent                   */
};

#endif /* SENTINEL_H */
