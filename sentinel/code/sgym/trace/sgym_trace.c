// SPDX-License-Identifier: Apache-2.0
/*
 * sgym-trace: userspace side. Loads the BPF programs, then serves a line
 * protocol on stdin so the gym orchestrator can register sandboxes:
 *
 *   add <cgroup_id> <output_path>   start tracing a cgroup v2 into a file (JSONL)
 *   del <cgroup_id>                 drain the ring buffer, close the file, reply
 *   stats                           reply with counters
 *   quit
 *
 * Every reply is one line on stdout ("ok ...", "err ..."). Each record written
 * to a sandbox file is a raw JSON line; sgym.real.canon turns it into the
 * canonical sentinel.event.v1 record.
 */
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <bpf/libbpf.h>
#include <bpf/bpf.h>
#include "strace.h"
#include "sgym_trace.skel.h"

/* syscall table (x86_64): number -> name. Only these are enabled. */
static const struct { int nr; const char *name; } SYSCALLS[] = {
	{0, "read"}, {1, "write"}, {2, "open"}, {9, "mmap"}, {10, "mprotect"},
	{19, "readv"}, {20, "writev"}, {21, "access"}, {33, "dup2"},
	{41, "socket"}, {42, "connect"}, {43, "accept"}, {44, "sendto"},
	{45, "recvfrom"}, {46, "sendmsg"}, {47, "recvmsg"}, {49, "bind"},
	{50, "listen"}, {56, "clone"}, {57, "fork"}, {58, "vfork"},
	{59, "execve"}, {62, "kill"}, {76, "truncate"}, {77, "ftruncate"},
	{78, "getdents"}, {80, "chdir"}, {81, "fchdir"}, {82, "rename"},
	{83, "mkdir"}, {84, "rmdir"}, {85, "creat"}, {86, "link"},
	{87, "unlink"}, {88, "symlink"}, {90, "chmod"}, {91, "fchmod"},
	{92, "chown"}, {93, "fchown"}, {94, "lchown"}, {101, "ptrace"},
	{105, "setuid"}, {106, "setgid"}, {113, "setreuid"}, {114, "setregid"},
	{117, "setresuid"}, {119, "setresgid"}, {126, "capset"},
	{155, "pivot_root"}, {157, "prctl"}, {161, "chroot"}, {165, "mount"},
	{166, "umount2"}, {169, "reboot"}, {170, "sethostname"},
	{175, "init_module"}, {176, "delete_module"}, {200, "tkill"},
	{217, "getdents64"}, {234, "tgkill"}, {246, "kexec_load"},
	{257, "openat"}, {258, "mkdirat"}, {260, "fchownat"}, {263, "unlinkat"},
	{264, "renameat"}, {265, "linkat"}, {266, "symlinkat"}, {268, "fchmodat"},
	{269, "faccessat"}, {272, "unshare"}, {288, "accept4"}, {292, "dup3"},
	{307, "sendmmsg"}, {308, "setns"}, {310, "process_vm_readv"},
	{311, "process_vm_writev"}, {313, "finit_module"}, {316, "renameat2"},
	{317, "seccomp"}, {319, "memfd_create"}, {321, "bpf"}, {322, "execveat"},
	{425, "io_uring_setup"}, {435, "clone3"}, {437, "openat2"}, {439, "faccessat2"},
};
#define NSYS (sizeof(SYSCALLS) / sizeof(SYSCALLS[0]))
static const char *sysname[SG_MAXNR];

struct slot {
	unsigned long long cgid;
	FILE *out;
	unsigned long long n;
};
#define MAXSLOT 4096
static struct slot slots[MAXSLOT];
static unsigned long long unrouted;
static volatile sig_atomic_t stop;

static struct slot *find_slot(unsigned long long cg)
{
	for (int i = 0; i < MAXSLOT; i++)
		if (slots[i].out && slots[i].cgid == cg)
			return &slots[i];
	return NULL;
}

/* JSON string writer (escapes control chars, quotes, backslash; bytes >= 0x80 as \u00XX) */
static void jstr(FILE *f, const char *s, size_t max)
{
	fputc('"', f);
	for (size_t i = 0; i < max && s[i]; i++) {
		unsigned char c = (unsigned char)s[i];
		if (c == '"' || c == '\\')
			fprintf(f, "\\%c", c);
		else if (c < 0x20 || c >= 0x7f)
			fprintf(f, "\\u%04x", c);
		else
			fputc(c, f);
	}
	fputc('"', f);
}

static void write_path(FILE *f, const struct sg_event *e)
{
	fputc('"', f);
	int n = e->ncomp > SG_NCOMP ? SG_NCOMP : e->ncomp;
	if (n == 0)
		fputc('/', f);
	for (int i = n - 1; i >= 0; i--) {
		const char *c = e->comp[i];
		if (c[0] == '/' && c[1] == 0) /* filesystem root dentry name */
			continue;
		fputc('/', f);
		for (int j = 0; j < SG_COMPLEN && c[j]; j++) {
			unsigned char ch = (unsigned char)c[j];
			if (ch == '"' || ch == '\\')
				fprintf(f, "\\%c", ch);
			else if (ch < 0x20 || ch >= 0x7f)
				fprintf(f, "\\u%04x", ch);
			else
				fputc(ch, f);
		}
	}
	fputc('"', f);
}

static int on_event(void *ctx, void *data, size_t len)
{
	(void)ctx;
	if (len < sizeof(struct sg_event))
		return 0;
	const struct sg_event *e = data;
	struct slot *s = find_slot(e->cgid);
	if (!s) {
		unrouted++;
		return 0;
	}
	FILE *f = s->out;
	const char *kind = e->kind == SG_SYSCALL ? "sys" : e->kind == SG_PROC_EXIT ? "exit" : "fork";
	fprintf(f, "{\"k\":\"%s\",\"ts\":%llu,\"pid\":%u,\"tid\":%u,\"ppid\":%u,\"uid\":%u,\"mntns\":%u,\"comm\":",
		kind, e->ts_ns, e->pid, e->tid, e->ppid, e->uid, e->mntns);
	jstr(f, e->comm, sizeof(e->comm));
	if (e->flags & SG_F_EXE)
		fprintf(f, ",\"exe_dev\":%u,\"exe_ino\":%llu", e->exe_dev, e->exe_ino);
	if (e->kind == SG_SYSCALL) {
		const char *nm = e->nr < SG_MAXNR && sysname[e->nr] ? sysname[e->nr] : "unknown";
		fprintf(f, ",\"nr\":%u,\"name\":\"%s\",\"ret\":%lld,\"a\":[%llu,%llu,%llu,%llu,%llu,%llu]",
			e->nr, nm, e->ret, e->a[0], e->a[1], e->a[2], e->a[3], e->a[4], e->a[5]);
	} else if (e->kind == SG_PROC_EXIT) {
		fprintf(f, ",\"ret\":%lld", e->ret);
	} else {
		fprintf(f, ",\"child\":%u,\"child_tid\":%llu", e->child_pid, e->a[0]);
	}
	if (e->flags & SG_F_PATH_WALK) {
		fputs(",\"path\":", f);
		write_path(f, e);
		if (e->flags & SG_F_PSEUDO)
			fprintf(f, ",\"pseudo\":%u", e->sb_magic);
		if (e->flags & SG_F_WALK_TRUNC)
			fputs(",\"trunc\":1", f);
	}
	if (e->flags & SG_F_USTR) {
		fputs(",\"ustr\":", f);
		jstr(f, e->ustr, sizeof(e->ustr));
	}
	if (e->flags & SG_F_ARGV0) {
		fputs(",\"argv0\":", f);
		jstr(f, e->argv0, sizeof(e->argv0));
	}
	if (e->flags & SG_F_SOCKFD)
		fputs(",\"sockfd\":1", f);
	if (e->flags & SG_F_SOCKADDR) {
		fprintf(f, ",\"fam\":%u", e->fam);
		char buf[INET6_ADDRSTRLEN] = "";
		if (e->fam == 2) {
			inet_ntop(AF_INET, e->addr, buf, sizeof(buf));
			fprintf(f, ",\"addr\":\"%s\",\"port\":%u", buf, e->port);
		} else if (e->fam == 10) {
			inet_ntop(AF_INET6, e->addr, buf, sizeof(buf));
			fprintf(f, ",\"addr\":\"%s\",\"port\":%u", buf, e->port);
		} else if (e->fam == 1 && (e->sun_path[0] || e->sun_path[1])) {
			fputs(",\"addr\":", f);
			if (e->sun_path[0])
				jstr(f, e->sun_path, sizeof(e->sun_path));
			else { /* abstract */
				char tmp[sizeof(e->sun_path) + 1];
				tmp[0] = '@';
				memcpy(tmp + 1, e->sun_path + 1, sizeof(e->sun_path) - 1);
				tmp[sizeof(e->sun_path)] = 0;
				jstr(f, tmp, sizeof(tmp));
			}
		}
	}
	fputs("}\n", f);
	s->n++;
	return 0;
}

static void reply(const char *fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	vprintf(fmt, ap);
	va_end(ap);
	putchar('\n');
	fflush(stdout);
}

static void on_sig(int s) { (void)s; stop = 1; }

static int libbpf_quiet(enum libbpf_print_level lvl, const char *fmt, va_list ap)
{
	if (lvl == LIBBPF_DEBUG)
		return 0;
	return vfprintf(stderr, fmt, ap);
}

int main(void)
{
	libbpf_set_print(libbpf_quiet);
	signal(SIGINT, on_sig);
	signal(SIGTERM, on_sig);
	signal(SIGPIPE, SIG_IGN);
	for (size_t i = 0; i < NSYS; i++)
		sysname[SYSCALLS[i].nr] = SYSCALLS[i].name;

	struct sgym_trace_bpf *skel = sgym_trace_bpf__open_and_load();
	if (!skel) {
		fprintf(stderr, "sgym-trace: load failed: %s\n", strerror(errno));
		return 1;
	}
	int wfd = bpf_map__fd(skel->maps.wanted);
	for (size_t i = 0; i < NSYS; i++) {
		__u32 k = SYSCALLS[i].nr;
		__u8 v = 1;
		bpf_map_update_elem(wfd, &k, &v, BPF_ANY);
	}
	if (sgym_trace_bpf__attach(skel)) {
		fprintf(stderr, "sgym-trace: attach failed: %s\n", strerror(errno));
		return 1;
	}
	struct ring_buffer *rb = ring_buffer__new(bpf_map__fd(skel->maps.events), on_event, NULL, NULL);
	if (!rb) {
		fprintf(stderr, "sgym-trace: ringbuf failed\n");
		return 1;
	}
	int cgfd = bpf_map__fd(skel->maps.traced_cg);
	reply("ready %zu", NSYS);

	char line[4096];
	size_t have = 0;
	struct pollfd pfd[2] = {
		{ .fd = 0, .events = POLLIN },
		{ .fd = ring_buffer__epoll_fd(rb), .events = POLLIN },
	};
	while (!stop) {
		int r = poll(pfd, 2, 100);
		if (r < 0 && errno != EINTR)
			break;
		ring_buffer__consume(rb);
		if (!(pfd[0].revents & (POLLIN | POLLHUP)))
			continue;
		ssize_t got = read(0, line + have, sizeof(line) - 1 - have);
		if (got <= 0)
			break;
		have += got;
		line[have] = 0;
		char *nl;
		while ((nl = strchr(line, '\n'))) {
			*nl = 0;
			unsigned long long cg;
			char path[3000];
			if (sscanf(line, "add %llu %2999s", &cg, path) == 2) {
				int i;
				for (i = 0; i < MAXSLOT && slots[i].out; i++)
					;
				FILE *f = i < MAXSLOT ? fopen(path, "w") : NULL;
				if (!f) {
					reply("err add %llu %s", cg, i < MAXSLOT ? strerror(errno) : "no slot");
				} else {
					setvbuf(f, NULL, _IOFBF, 1 << 20);
					slots[i] = (struct slot){ .cgid = cg, .out = f, .n = 0 };
					__u32 v = i;
					bpf_map_update_elem(cgfd, &cg, &v, BPF_ANY);
					reply("ok add %llu", cg);
				}
			} else if (sscanf(line, "del %llu", &cg) == 1) {
				bpf_map_delete_elem(cgfd, &cg);
				ring_buffer__consume(rb);
				struct slot *s = find_slot(cg);
				if (!s) {
					reply("err del %llu unknown", cg);
				} else {
					unsigned long long n = s->n;
					fclose(s->out);
					s->out = NULL;
					reply("ok del %llu %llu", cg, n);
				}
			} else if (!strcmp(line, "stats")) {
				__u64 tot[4] = {0};
				int ncpu = libbpf_num_possible_cpus();
				__u64 *v = calloc(ncpu, sizeof(__u64));
				for (__u32 k = 0; k < 4 && v; k++) {
					if (!bpf_map_lookup_elem(bpf_map__fd(skel->maps.stats), &k, v))
						for (int c = 0; c < ncpu; c++)
							tot[k] += v[c];
				}
				free(v);
				reply("ok stats emitted=%llu dropped=%llu unrouted=%llu", tot[0], tot[1], unrouted);
			} else if (!strcmp(line, "quit")) {
				stop = 1;
			} else if (line[0]) {
				reply("err unknown command");
			}
			size_t used = nl + 1 - line;
			memmove(line, nl + 1, have - used + 1);
			have -= used;
		}
	}
	ring_buffer__consume(rb);
	for (int i = 0; i < MAXSLOT; i++)
		if (slots[i].out)
			fclose(slots[i].out);
	ring_buffer__free(rb);
	sgym_trace_bpf__destroy(skel);
	return 0;
}
