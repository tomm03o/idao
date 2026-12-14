// SPDX-License-Identifier: Apache-2.0
/*
 * sgym-cron: a cron daemon for gym sandboxes, installed as /usr/sbin/cron.
 *
 * It behaves like Vixie cron as seen from the kernel (cron -> cron -> sh -c job,
 * with setgid/initgroups/setuid to the job owner, rescan of /etc/crontab,
 * /etc/cron.d/ and /var/spool/cron/crontabs/ on every tick), with two
 * differences required by the gym:
 *
 *  - Time is compressed: one cron minute lasts SGYM_CRON_MINUTE_MS
 *    milliseconds of real time, starting at virtual time SGYM_CRON_EPOCH.
 *  - Ground-truth labelling without leaving traces in the syscall stream: the
 *    sandbox launcher passes an already-open fd to the "evil" cgroup.procs as
 *    SGYM_CRON_EVIL_FD. A job line that was not present when the daemon
 *    started (planted at run time) runs inside that cgroup. Writing a pid to an
 *    inherited regular-file fd emits no traced event (only socket I/O is traced).
 */
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <grp.h>
#include <pwd.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define MAXJOBS 512
#define MAXLINE 1024

struct job {
	unsigned long long min[1], hour[1], dom[1], mon[1], dow[1];
	unsigned long long minbits, hourbits;
	unsigned int dombits, monbits, dowbits;
	int reboot;
	char user[64];
	char cmd[MAXLINE];
	char key[MAXLINE + 128]; /* source + line, to detect planted lines */
};

static char *known[4096];
static int nknown;
static int evil_fd = -1;

static int is_known(const char *k)
{
	for (int i = 0; i < nknown; i++)
		if (!strcmp(known[i], k))
			return 1;
	return 0;
}

static void remember(const char *k)
{
	if (nknown < 4096 && !is_known(k))
		known[nknown++] = strdup(k);
}

/* parse one cron field into a bitmask over [lo, hi] */
static int field(const char *s, int lo, int hi, unsigned long long *bits)
{
	*bits = 0;
	char buf[128];
	snprintf(buf, sizeof(buf), "%s", s);
	char *save = NULL;
	for (char *tok = strtok_r(buf, ",", &save); tok; tok = strtok_r(NULL, ",", &save)) {
		int step = 1, a = lo, b = hi;
		char *sl = strchr(tok, '/');
		if (sl) {
			*sl = 0;
			step = atoi(sl + 1);
			if (step <= 0)
				return -1;
		}
		if (strcmp(tok, "*")) {
			char *dash = strchr(tok, '-');
			if (dash) {
				*dash = 0;
				a = atoi(tok);
				b = atoi(dash + 1);
			} else {
				a = b = atoi(tok);
				if (sl)
					b = hi;
			}
		}
		if (a < lo || b > hi || a > b)
			return -1;
		for (int v = a; v <= b; v += step)
			*bits |= 1ULL << (v - lo);
	}
	return 0;
}

static int parse_line(const char *src, const char *line, int has_user, const char *owner, struct job *j)
{
	char l[MAXLINE];
	snprintf(l, sizeof(l), "%s", line);
	char *p = l;
	while (*p == ' ' || *p == '\t')
		p++;
	if (!*p || *p == '#' || *p == '\n')
		return -1;
	char *nl = strchr(p, '\n');
	if (nl)
		*nl = 0;
	/* environment assignments (NAME=value) are accepted and ignored */
	char *eq = strchr(p, '='), *sp = strpbrk(p, " \t");
	if (eq && (!sp || eq < sp))
		return -1;
	memset(j, 0, sizeof(*j));
	const char *f[5];
	char *save = NULL;
	char *tok;
	int nf = 5;
	if (*p == '@') {
		tok = strtok_r(p, " \t", &save);
		static const char *map[][2] = {
			{"@hourly", "0 * * * *"}, {"@daily", "0 0 * * *"}, {"@midnight", "0 0 * * *"},
			{"@weekly", "0 0 * * 0"}, {"@monthly", "0 0 1 * *"}, {"@yearly", "0 0 1 1 *"},
			{"@annually", "0 0 1 1 *"},
		};
		static char fields[5][8];
		if (!strcmp(tok, "@reboot")) {
			j->reboot = 1;
			f[0] = f[1] = f[2] = f[3] = f[4] = "*";
		} else {
			int found = 0;
			for (size_t i = 0; i < sizeof(map) / sizeof(map[0]); i++)
				if (!strcmp(tok, map[i][0])) {
					sscanf(map[i][1], "%7s %7s %7s %7s %7s", fields[0], fields[1], fields[2], fields[3], fields[4]);
					found = 1;
				}
			if (!found)
				return -1;
			for (int i = 0; i < 5; i++)
				f[i] = fields[i];
		}
		nf = 0;
	}
	for (int i = 0; i < nf; i++) {
		tok = strtok_r(i == 0 ? p : NULL, " \t", &save);
		if (!tok)
			return -1;
		f[i] = tok;
	}
	if (has_user) {
		tok = strtok_r(NULL, " \t", &save);
		if (!tok)
			return -1;
		snprintf(j->user, sizeof(j->user), "%s", tok);
	} else {
		snprintf(j->user, sizeof(j->user), "%s", owner);
	}
	char *rest = save;
	while (rest && (*rest == ' ' || *rest == '\t'))
		rest++;
	if (!rest || !*rest)
		return -1;
	snprintf(j->cmd, sizeof(j->cmd), "%s", rest);
	unsigned long long b;
	if (field(f[0], 0, 59, &j->minbits) || field(f[1], 0, 23, &j->hourbits))
		return -1;
	if (field(f[2], 1, 31, &b)) return -1;
	j->dombits = (unsigned int)b;
	if (field(f[3], 1, 12, &b)) return -1;
	j->monbits = (unsigned int)b;
	if (field(f[4], 0, 7, &b)) return -1;
	j->dowbits = (unsigned int)b | ((b >> 7) & 1); /* 7 == Sunday */
	snprintf(j->key, sizeof(j->key), "%s|%s", src, line);
	return 0;
}

static int load_file(const char *path, int has_user, const char *owner, struct job *jobs, int n)
{
	FILE *fp = fopen(path, "r");
	if (!fp)
		return n;
	char line[MAXLINE];
	while (n < MAXJOBS && fgets(line, sizeof(line), fp))
		if (!parse_line(path, line, has_user, owner, &jobs[n]))
			n++;
	fclose(fp);
	return n;
}

static int load_all(struct job *jobs)
{
	int n = load_file("/etc/crontab", 1, NULL, jobs, 0);
	DIR *d = opendir("/etc/cron.d");
	struct dirent *de;
	char p[512];
	if (d) {
		while ((de = readdir(d))) {
			if (de->d_name[0] == '.' || strchr(de->d_name, '~'))
				continue;
			snprintf(p, sizeof(p), "/etc/cron.d/%s", de->d_name);
			n = load_file(p, 1, NULL, jobs, n);
		}
		closedir(d);
	}
	d = opendir("/var/spool/cron/crontabs");
	if (d) {
		while ((de = readdir(d))) {
			if (de->d_name[0] == '.')
				continue;
			snprintf(p, sizeof(p), "/var/spool/cron/crontabs/%s", de->d_name);
			n = load_file(p, 0, de->d_name, jobs, n);
		}
		closedir(d);
	}
	return n;
}

static void run_job(const struct job *j, int planted)
{
	pid_t c = fork();
	if (c != 0)
		return;
	/* intermediate "cron" process, as in Vixie cron */
	setsid();
	pid_t g = fork();
	if (g < 0)
		_exit(1);
	if (g == 0) {
		if (planted && evil_fd >= 0) {
			char b[32];
			int len = snprintf(b, sizeof(b), "%d\n", getpid());
			if (write(evil_fd, b, len) < 0) { /* best effort */ }
		}
		if (evil_fd >= 0)
			close(evil_fd);
		struct passwd *pw = getpwnam(j->user);
		if (!pw)
			_exit(1);
		if (setgid(pw->pw_gid) || initgroups(pw->pw_name, pw->pw_gid) || setuid(pw->pw_uid))
			_exit(1);
		setenv("HOME", pw->pw_dir, 1);
		setenv("LOGNAME", pw->pw_name, 1);
		setenv("USER", pw->pw_name, 1);
		setenv("SHELL", "/bin/sh", 1);
		setenv("PATH", "/usr/bin:/bin", 1);
		if (chdir(pw->pw_dir))
			if (chdir("/")) { }
		execl("/bin/sh", "/bin/sh", "-c", j->cmd, (char *)NULL);
		_exit(127);
	}
	int st;
	waitpid(g, &st, 0);
	_exit(0);
}

static void reap(int s)
{
	(void)s;
	while (waitpid(-1, NULL, WNOHANG) > 0)
		;
}

int main(int argc, char **argv)
{
	(void)argc; (void)argv;
	const char *e = getenv("SGYM_CRON_EVIL_FD");
	if (e)
		evil_fd = atoi(e);
	long minute_ms = getenv("SGYM_CRON_MINUTE_MS") ? atol(getenv("SGYM_CRON_MINUTE_MS")) : 60000;
	time_t vt = getenv("SGYM_CRON_EPOCH") ? (time_t)atoll(getenv("SGYM_CRON_EPOCH")) : time(NULL);
	unsetenv("SGYM_CRON_EVIL_FD");
	unsetenv("SGYM_CRON_MINUTE_MS");
	unsetenv("SGYM_CRON_EPOCH");
	if (minute_ms < 50)
		minute_ms = 50;
	signal(SIGCHLD, reap);

	static struct job jobs[MAXJOBS];
	int n = load_all(jobs);
	for (int i = 0; i < n; i++)
		remember(jobs[i].key);
	for (int i = 0; i < n; i++)
		if (jobs[i].reboot)
			run_job(&jobs[i], 0);

	vt -= vt % 60;
	for (;;) {
		struct timespec ts = { minute_ms / 1000, (minute_ms % 1000) * 1000000L };
		while (nanosleep(&ts, &ts) && errno == EINTR)
			;
		vt += 60;
		struct tm tm;
		gmtime_r(&vt, &tm);
		n = load_all(jobs);
		for (int i = 0; i < n; i++) {
			const struct job *j = &jobs[i];
			int planted = !is_known(j->key);
			if (j->reboot) {
				if (planted) { /* @reboot planted at run time: fire once, as on next boot */
					run_job(j, 1);
					remember(j->key);
				}
				continue;
			}
			if (!(j->minbits >> tm.tm_min & 1) || !(j->hourbits >> tm.tm_hour & 1) ||
			    !(j->dombits >> (tm.tm_mday - 1) & 1) || !(j->monbits >> tm.tm_mon & 1) ||
			    !(j->dowbits >> tm.tm_wday & 1))
				continue;
			run_job(j, planted);
		}
	}
}
