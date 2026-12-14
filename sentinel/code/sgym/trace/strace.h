/* SPDX-License-Identifier: Apache-2.0 */
/* Shared ABI between sgym-trace BPF programs and the userspace loader. */
#ifndef SGYM_TRACE_H
#define SGYM_TRACE_H

#define SG_NCOMP     12   /* path components collected by the dentry walk */
#define SG_COMPLEN   48
#define SG_USTR      192  /* user string (path argument when no fd resolved) */
#define SG_ARGV0     64
#define SG_MAXNR     512

enum sg_kind {
	SG_SYSCALL = 1,
	SG_PROC_EXIT = 2,
	SG_PROC_FORK = 3,
};

/* which payload fields are valid */
#define SG_F_PATH_WALK  (1u << 0)  /* comp[] holds a resolved path (leaf first) */
#define SG_F_USTR       (1u << 1)  /* ustr holds a raw user string */
#define SG_F_SOCKADDR   (1u << 2)  /* fam/port/addr valid */
#define SG_F_ARGV0      (1u << 3)
#define SG_F_WALK_TRUNC (1u << 4)  /* walk hit SG_NCOMP before reaching the root */
#define SG_F_SOCKFD     (1u << 5)  /* fd argument is a socket */
#define SG_F_EXE        (1u << 6)
#define SG_F_PSEUDO     (1u << 7)  /* object on an internal mount (pipe, socket, anon inode, memfd) */

struct sg_event {
	unsigned long long ts_ns;
	unsigned long long cgid;
	unsigned long long exe_ino;
	long long ret;
	unsigned long long a[6];
	unsigned int pid, tid, ppid, uid;
	unsigned int mntns;
	unsigned int exe_dev;
	unsigned int nr;
	unsigned int child_pid;   /* SG_PROC_FORK */
	unsigned short kind;
	unsigned short flags;
	unsigned short fam;
	unsigned short port;      /* host order */
	unsigned char addr[16];
	unsigned char ncomp;
	unsigned char pad[3];
	unsigned int sb_magic;    /* set with SG_F_PSEUDO */
	char comm[16];
	char argv0[SG_ARGV0];
	char ustr[SG_USTR];
	char sun_path[64];
	char comp[SG_NCOMP][SG_COMPLEN];
};

#endif
