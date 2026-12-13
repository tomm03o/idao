"""Second stage of a sandbox launch. Runs as root inside fresh mount, network,
UTS and IPC namespaces created by the launcher (``sandbox.Episode``).

It builds the root filesystem (overlay of the base rootfs and the episode's
upper layer), waits until the launcher has wired the network, hands the
"evil" cgroup.procs to the sandbox as fd 10, joins the traced cgroup and execs
the sandbox init. Everything before that final exec is invisible to the tracer
(the process is not yet in a traced cgroup).
"""
from __future__ import annotations

import ctypes
import json
import os
import sys

libc = ctypes.CDLL("libc.so.6", use_errno=True)
MS_RDONLY, MS_NOSUID, MS_NODEV, MS_NOEXEC = 1, 2, 4, 8
MS_BIND, MS_REC, MS_PRIVATE = 4096, 16384, 1 << 18
CLONE_NEWPID = 0x20000000


def mount(src: str, tgt: str, fstype: str | None, flags: int = 0, data: str | None = None) -> None:
    r = libc.mount(src.encode(), tgt.encode(), fstype.encode() if fstype else None, ctypes.c_ulong(flags),
                   data.encode() if data else None)
    if r != 0:
        e = ctypes.get_errno()
        raise OSError(e, f"mount {src} -> {tgt} ({fstype}): {os.strerror(e)}")


def main() -> int:
    cfg = json.loads(sys.argv[1])
    ready_fd = int(cfg["ready_fd"])
    m = cfg["merged"]
    mount("none", "/", None, MS_REC | MS_PRIVATE)
    mount("overlay", m, "overlay", 0,
          f"lowerdir={cfg['lower']},upperdir={cfg['upper']},workdir={cfg['work']}")
    mount("/dev", f"{m}/dev", None, MS_BIND | MS_REC)
    mount("sysfs", f"{m}/sys", "sysfs", MS_RDONLY | MS_NOSUID | MS_NODEV | MS_NOEXEC)
    mount("tmpfs", f"{m}/tmp", "tmpfs", MS_NOSUID | MS_NODEV, "mode=1777,size=256m")
    mount("tmpfs", f"{m}/run", "tmpfs", MS_NOSUID | MS_NODEV, "mode=755,size=64m")
    os.makedirs(f"{m}/run/sshd", exist_ok=True)
    os.makedirs(f"{m}/run/lock", exist_ok=True)
    hn = cfg["hostname"].encode()
    if libc.sethostname(hn, len(hn)) != 0:
        raise OSError(ctypes.get_errno(), "sethostname")

    # new pid namespace: the forked child is pid 1 (the sandbox init); this
    # process stays outside as its holder and reaper
    os.unshare(CLONE_NEWPID)
    child = os.fork()
    if child:
        os.close(ready_fd)
        _, st = os.waitpid(child, 0)
        return os.waitstatus_to_exitcode(st)

    mount("proc", f"{m}/proc", "proc", MS_NOSUID | MS_NODEV | MS_NOEXEC)
    if os.read(ready_fd, 1) != b"1":  # wait for the network
        os._exit(3)
    os.close(ready_fd)
    evil = os.open(cfg["cg_evil"], os.O_WRONLY)
    if evil != 10:
        os.dup2(evil, 10, inheritable=True)
        os.close(evil)
    else:
        os.set_inheritable(10, True)
    with open(cfg["cg_main"], "w") as f:
        f.write("0")  # 0 = the writing process
    os.chroot(m)
    os.chdir("/")
    env = {"PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", "HOME": "/root",
           "LANG": "C.UTF-8", "SGYM_CRON_MINUTE_MS": str(cfg["cron_minute_ms"]),
           "SGYM_CRON_EPOCH": str(cfg["epoch"]), "SGYM_APP_TAG": cfg["tag"]}
    try:
        os.execve("/usr/sbin/init", ["/sbin/init"], env)
    finally:
        os._exit(127)


if __name__ == "__main__":
    sys.exit(main())
