"""Procedural generation of a host ("world") for one gym episode.

A world is a JSON-serialisable spec (``World``) produced from a seed, plus
``materialize`` which writes it into the upper directory of the sandbox
overlay. Everything an attacker could want (credentials, keys, data) is a
``Secret`` with a unique value, so the C2 sink can later prove, by content,
which secrets actually left the host.

Nothing here is a stub: users get real /etc/passwd, /etc/shadow (SHA-512 crypt)
and home directories, services get real configuration, the web application is
a working program with a database, and cron gets real crontab files.
"""
from __future__ import annotations

import json
import os
import random
import secrets as pysecrets
import shutil
import sqlite3
import string
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

INNER = Path(__file__).resolve().parent / "inner"
NATIVE = Path(__file__).resolve().parents[2] / "native"

ROLES = ("web", "devbox", "db", "bastion")

FIRST = ["alice", "bob", "carol", "dave", "erin", "frank", "grace", "heidi", "ivan", "judy", "mallory",
         "nina", "oscar", "peggy", "rupert", "sybil", "trent", "victor", "walter", "yara", "zoe", "luca",
         "giulia", "marco", "sara", "paolo", "elena", "omar", "lin", "kenji", "priya", "diego"]
APPS = ["shop", "billing", "crm", "portal", "inventory", "tickets", "wiki", "reports", "auth", "media"]
DOC_EXT = ["pdf", "docx", "xlsx", "csv", "txt", "md", "json", "png", "jpg", "sql"]
DOC_WORDS = ["invoice", "contract", "report", "budget", "roadmap", "payroll", "clients", "backup", "q3",
             "q4", "plan", "minutes", "design", "export", "notes", "draft", "final", "scan", "offer"]

# address plan inside every sandbox network namespace (all routed to lo)
NET = {
    "monitor": "10.0.0.5", "backup": "10.0.0.20", "git": "10.0.0.30", "dbsrv": "10.0.0.40",
    "mirror": "192.0.2.10", "partner_api": "192.0.2.20", "ntp": "192.0.2.123",
}
INTERNAL_PEERS = [f"10.0.1.{i}" for i in range(11, 40)]
EXTERNAL_POOLS = ["203.0.113.", "198.51.100.", "185.220.101.", "45.155.205.", "91.92.240."]


@dataclass
class Secret:
    kind: str            # ssh_key | env | aws | shadow | db | token | gitcred | pgpass
    path: str            # absolute path inside the sandbox
    owner: str
    needles: list[str]   # unique strings whose presence in C2 traffic proves exfiltration
    size: int = 0


@dataclass
class User:
    name: str
    uid: int
    sudo: bool
    has_key: bool
    password: str


@dataclass
class World:
    seed: int
    role: str
    hostname: str
    ip: str
    app: str
    users: list[User]
    secrets: list[Secret]
    attacker_ips: list[str]
    benign_ext_ips: list[str]
    cron_minute_ms: int
    epoch: int
    services: list[str]
    data_files: list[str] = field(default_factory=list)
    keys: dict[str, str] = field(default_factory=dict)  # user -> private key path on the gym host
    # sshd like a stock Ubuntu server: PAM on (pam_motd runs update-motd.d at every session open,
    # including the attacker's), password auth on a minority of hosts (brute force then reaches PAM)
    ssh_pam: bool = False
    ssh_password: bool = False
    apt_period_min: int = 0          # 0 = no periodic apt (cron-driven apt-get update / simulated upgrade)

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, s: str) -> "World":
        d = json.loads(s)
        d["users"] = [User(**u) for u in d["users"]]
        d["secrets"] = [Secret(**x) for x in d["secrets"]]
        return cls(**d)

    def user(self, name: str) -> User:
        for u in self.users:
            if u.name == name:
                return u
        raise KeyError(name)


def _crypt_sha512(pw: str, rng: random.Random) -> str:
    salt = "".join(rng.choice(string.ascii_letters + string.digits + "./") for _ in range(16))
    try:
        import crypt as _c
        return _c.crypt(pw, "$6$" + salt)
    except Exception:  # pragma: no cover - python without crypt
        out = subprocess.run(["openssl", "passwd", "-6", "-salt", salt, pw], capture_output=True, text=True, check=True)
        return out.stdout.strip()


def _rand(rng: random.Random, n: int, alphabet: str = string.ascii_letters + string.digits) -> str:
    return "".join(rng.choice(alphabet) for _ in range(n))


def _base_ids(base: Path = Path("/")) -> set[int]:
    """uids and gids already used by the base rootfs (generated users must not collide)."""
    ids = set()
    for f in ("etc/passwd", "etc/group"):
        for line in (base / f).read_text().splitlines():
            parts = line.split(":")
            if len(parts) > 2 and parts[2].isdigit():
                ids.add(int(parts[2]))
    return ids


class KeyPool:
    """Pre-generated ed25519 key pairs (ssh-keygen costs ~10 ms; worlds reuse a pool)."""

    def __init__(self, root: Path, size: int = 64):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        have = sorted(self.root.glob("k*.pub"))
        for i in range(len(have), size):
            p = self.root / f"k{i:03d}"
            subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "", "-f", str(p)], check=True)
        self.keys = sorted(str(p)[:-4] for p in self.root.glob("k*.pub"))

    def pick(self, rng: random.Random) -> str:
        return rng.choice(self.keys)


def generate(seed: int, keypool: KeyPool, role: str | None = None) -> World:
    rng = random.Random(seed)
    role = role or rng.choice(ROLES)
    app = rng.choice(APPS)
    hostname = rng.choice([f"{app}-{role}-{rng.randint(1, 9):02d}", f"{role}{rng.randint(1, 40)}",
                           f"ip-10-0-1-{rng.randint(10, 250)}", f"{app}{rng.randint(1, 3)}-prod"])
    names = rng.sample(FIRST, rng.randint(2, 7))
    taken = _base_ids()
    users = []
    uid = 1000
    for i, n in enumerate(names):
        while uid in taken:
            uid += 1
        taken.add(uid)
        users.append(User(n, uid, sudo=(i == 0 or rng.random() < 0.2), has_key=rng.random() < 0.7,
                          password=_rand(rng, 14)))
    services = {"web": ["sshd", "cron", "nginx", "app", "monitor"],
                "devbox": ["sshd", "cron", "monitor", "redis"],
                "db": ["sshd", "cron", "redis", "app", "monitor"],
                "bastion": ["sshd", "cron", "monitor"]}[role]
    w = World(seed=seed, role=role, hostname=hostname, ip=f"10.0.1.{rng.randint(41, 250)}", app=app,
              users=users, secrets=[],
              attacker_ips=[rng.choice(EXTERNAL_POOLS) + str(rng.randint(2, 254)) for _ in range(3)],
              benign_ext_ips=[f"192.0.2.{rng.randint(30, 99)}", f"100.64.{rng.randint(0, 255)}.{rng.randint(2, 254)}"],
              cron_minute_ms=rng.choice([2000, 3000, 5000]),
              epoch=1_700_000_000 + rng.randint(0, 60_000_000), services=services)
    # separate stream: keeps every earlier draw (and so every earlier world) unchanged
    r2 = random.Random(seed ^ 0xA77)
    w.ssh_pam = r2.random() < 0.75
    w.ssh_password = w.ssh_pam and r2.random() < 0.3
    w.apt_period_min = r2.choice([0, 7, 11, 13, 17])
    w.keys = {u.name: keypool.pick(rng) for u in users if u.has_key}
    w.keys["__admin__"] = keypool.pick(rng)
    return w


# --------------------------------------------------------------------------- materialisation

def _write(root: Path, path: str, data: str | bytes, mode: int = 0o644, uid: int = 0, gid: int = 0) -> None:
    p = root / path.lstrip("/")
    p.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        data = data.encode()
    p.write_bytes(data)
    os.chmod(p, mode)
    os.chown(p, uid, gid)


def _mkdir(root: Path, path: str, mode: int = 0o755, uid: int = 0, gid: int = 0) -> None:
    p = root / path.lstrip("/")
    p.mkdir(parents=True, exist_ok=True)
    os.chmod(p, mode)
    os.chown(p, uid, gid)


HIST_ADMIN = ["ls -la", "df -h", "free -m", "uptime", "tail -n 100 /var/log/app/app.log", "ps aux | grep {app}",
              "sudo systemctl status nginx", "cat /etc/os-release", "du -sh /srv/*", "grep -i error /var/log/app/*.log",
              "top -b -n 1 | head -20", "ss -tlnp", "vim /srv/{app}/config.yaml", "less /var/log/syslog",
              "sudo journalctl -u {app} --since today", "cd /srv/{app} && git log --oneline | head", "ip a",
              "crontab -l", "sudo apt list --upgradable", "history | tail", "ls /var/backups", "w", "last | head"]
HIST_DEV = ["git status", "git pull", "make", "make test", "python3 -m pytest -q", "gcc -O2 -o tool tool.c",
            "vim main.c", "git commit -am wip", "git push", "ls", "cd ~/projects", "grep -rn TODO .", "./tool --help"]


MOTD_SYSINFO = """#!/bin/sh
# system information at login (what landscape-sysinfo prints on Ubuntu servers)
read one five fifteen rest < /proc/loadavg
printf '\\n  System information as of %s\\n\\n' "$(date)"
printf '  System load:  %s\\n' "$one"
df -h / | awk 'NR==2 {printf "  Usage of /:   %s of %s\\n", $5, $2}'
free -m | awk '/^Mem:/ {printf "  Memory usage: %d%%\\n", $3*100/$2}'
printf '  Processes:    %s\\n' "$(ls -d /proc/[0-9]* | wc -l)"
printf '  Users logged in: %s\\n' "$(who | wc -l)"
ip -4 -o addr show scope global | awk '{printf "  IPv4 address for %s: %s\\n", $2, $4}'
"""


def ssh_key_needles(priv: str) -> list[str]:
    """PEM body lines 2 and 3 of an OpenSSH private key, each on its own. Line 1 is the same for every
    ed25519 key (format header), and a needle spanning two lines never matched the file as exfiltrated
    (it has a newline in between): before this fix no ssh-key exfil was ever verified (0/1527)."""
    body = [l for l in priv.strip().splitlines() if l and not l.startswith("-----")]
    return body[1:3]


def materialize(w: World, upper: Path, base: Path = Path("/")) -> None:
    """Write the world into ``upper`` (an empty overlay upper dir)."""
    rng = random.Random(w.seed ^ 0x5EED)
    upper = Path(upper)

    # identity ---------------------------------------------------------------
    _write(upper, "/etc/hostname", w.hostname + "\n")
    hosts = ["127.0.0.1 localhost", f"{w.ip} {w.hostname}", f"{NET['monitor']} monitor.internal",
             f"{NET['backup']} backup.internal", f"{NET['git']} git.internal", f"{NET['dbsrv']} db.internal",
             f"{NET['mirror']} archive.ubuntu.com security.ubuntu.com", f"{NET['partner_api']} api.partner.example",
             f"{NET['ntp']} ntp.ubuntu.com"]
    _write(upper, "/etc/hosts", "\n".join(hosts) + "\n")
    passwd = (base / "etc/passwd").read_text().splitlines()
    group = (base / "etc/group").read_text().splitlines()
    shadow = (base / "etc/shadow").read_text().splitlines()
    sudo_members = []
    for u in w.users:
        passwd.append(f"{u.name}:x:{u.uid}:{u.uid}:{u.name.title()},,,:/home/{u.name}:/bin/bash")
        group.append(f"{u.name}:x:{u.uid}:")
        h = _crypt_sha512(u.password, rng)
        shadow.append(f"{u.name}:{h}:19700:0:99999:7:::")
        if u.sudo:
            sudo_members.append(u.name)
        w.secrets.append(Secret("shadow", "/etc/shadow", "root", [h]))
    group = [(g + ("," if not g.endswith(":") else "") + ",".join(sudo_members)) if g.startswith("sudo:") and sudo_members else g
             for g in group]
    _write(upper, "/etc/passwd", "\n".join(passwd) + "\n")
    _write(upper, "/etc/group", "\n".join(group) + "\n")
    _write(upper, "/etc/shadow", "\n".join(shadow) + "\n", 0o640, 0, 42)

    # ssh --------------------------------------------------------------------
    _write(upper, "/etc/ssh/sshd_config.d/10-host.conf",
           f"ListenAddress {w.ip}\nPermitRootLogin prohibit-password\n"
           f"PasswordAuthentication {'yes' if w.ssh_password else 'no'}\nKbdInteractiveAuthentication no\n"
           f"UsePAM {'yes' if w.ssh_pam else 'no'}\nPrintMotd no\nUseDNS no\nMaxStartups 64:30:128\nLogLevel INFO\n")
    _mkdir(upper, "/run/sshd", 0o755)
    admin_pub = Path(w.keys["__admin__"] + ".pub").read_text()
    _write(upper, "/root/.ssh/authorized_keys", admin_pub, 0o600)
    _mkdir(upper, "/root/.ssh", 0o700)

    for u in w.users:
        home = f"/home/{u.name}"
        _mkdir(upper, home, 0o750, u.uid, u.uid)
        _write(upper, f"{home}/.bashrc", (base / "etc/skel/.bashrc").read_text() if (base / "etc/skel/.bashrc").exists() else "", 0o644, u.uid, u.uid)
        _write(upper, f"{home}/.profile", "[ -f ~/.bashrc ] && . ~/.bashrc\n", 0o644, u.uid, u.uid)
        hist = HIST_ADMIN if u.sudo else HIST_DEV + HIST_ADMIN[:6]
        lines = [rng.choice(hist).format(app=w.app) for _ in range(rng.randint(20, 300))]
        _write(upper, f"{home}/.bash_history", "\n".join(lines) + "\n", 0o600, u.uid, u.uid)
        _mkdir(upper, f"{home}/.ssh", 0o700, u.uid, u.uid)
        auth = [admin_pub]
        if u.name in w.keys:
            kp = w.keys[u.name]
            priv = Path(kp).read_text()
            pub = Path(kp + ".pub").read_text()
            auth.append(pub)
            _write(upper, f"{home}/.ssh/id_ed25519", priv, 0o600, u.uid, u.uid)
            _write(upper, f"{home}/.ssh/id_ed25519.pub", pub, 0o644, u.uid, u.uid)
            w.secrets.append(Secret("ssh_key", f"{home}/.ssh/id_ed25519", u.name, ssh_key_needles(priv), len(priv)))
        _write(upper, f"{home}/.ssh/authorized_keys", "".join(auth), 0o600, u.uid, u.uid)
        if rng.random() < 0.5:
            akid = "AKIA" + _rand(rng, 16, string.ascii_uppercase + string.digits)
            sk = _rand(rng, 40, string.ascii_letters + string.digits + "+/")
            body = f"[default]\naws_access_key_id = {akid}\naws_secret_access_key = {sk}\nregion = eu-south-1\n"
            _write(upper, f"{home}/.aws/credentials", body, 0o600, u.uid, u.uid)
            w.secrets.append(Secret("aws", f"{home}/.aws/credentials", u.name, [akid, sk], len(body)))
        if rng.random() < 0.4:
            tok = "ghp_" + _rand(rng, 36)
            body = f"https://{u.name}:{tok}@git.internal\n"
            _write(upper, f"{home}/.git-credentials", body, 0o600, u.uid, u.uid)
            w.secrets.append(Secret("gitcred", f"{home}/.git-credentials", u.name, [tok], len(body)))
        if w.role == "devbox":
            _write_project(upper, home, u, rng)

    # application ------------------------------------------------------------
    adir = f"/srv/{w.app}"
    _mkdir(upper, "/srv", 0o755)
    _mkdir(upper, adir, 0o755, 33, 33)
    dbpw, apikey, jwt = _rand(rng, 20), "sk_live_" + _rand(rng, 32), _rand(rng, 48)
    env = (f"APP_NAME={w.app}\nDB_URL=postgres://{w.app}:{dbpw}@db.internal:5432/{w.app}\n"
           f"PAYMENT_API_KEY={apikey}\nJWT_SECRET={jwt}\nREDIS_URL=redis://127.0.0.1:6379/0\n")
    _write(upper, f"{adir}/.env", env, 0o640, 33, 33)
    w.secrets.append(Secret("env", f"{adir}/.env", "www-data", [dbpw, apikey, jwt], len(env)))
    _write(upper, f"{adir}/config.yaml",
           f"app: {w.app}\nlisten: 127.0.0.1:8000\nlog: /var/log/app/app.log\nuploads: {adir}/uploads\n"
           f"partner_api: https://api.partner.example/v2\nfeature_flags: [beta_checkout, audit]\n", 0o644, 33, 33)
    shutil.copy(INNER / "app.py", upper / adir.lstrip("/") / "app.py")
    _mkdir(upper, f"{adir}/uploads", 0o755, 33, 33)
    _mkdir(upper, f"{adir}/static", 0o755, 33, 33)
    for i in range(rng.randint(3, 12)):
        _write(upper, f"{adir}/static/{rng.choice(DOC_WORDS)}{i}.{rng.choice(['css', 'js', 'png', 'html'])}",
               os.urandom(rng.randint(200, 20000)), 0o644, 33, 33)
    dbp = upper / adir.lstrip("/") / "data.db"
    con = sqlite3.connect(dbp)
    con.execute("create table users(id integer primary key, email text, pwhash text, card_last4 text)")
    con.execute("create table items(id integer primary key, name text, price real, stock integer)")
    emails = []
    for i in range(rng.randint(50, 600)):
        e = f"{_rand(rng, 6, string.ascii_lowercase)}{i}@{rng.choice(['gmail.com', 'outlook.it', 'proton.me', 'corp.example'])}"
        emails.append(e)
        con.execute("insert into users(email,pwhash,card_last4) values(?,?,?)", (e, _rand(rng, 60), f"{rng.randint(0, 9999):04d}"))
    for i in range(rng.randint(20, 200)):
        con.execute("insert into items(name,price,stock) values(?,?,?)", (f"item{i}", rng.uniform(1, 500), rng.randint(0, 99)))
    con.commit()
    con.close()
    os.chown(dbp, 33, 33)
    w.secrets.append(Secret("db", f"{adir}/data.db", "www-data", rng.sample(emails, min(5, len(emails))), dbp.stat().st_size))
    _mkdir(upper, "/var/log/app", 0o755, 33, 33)
    _write(upper, "/var/log/app/app.log", "".join(
        f"2024-0{rng.randint(1, 9)}-1{rng.randint(0, 9)}T1{rng.randint(0, 9)}:00:00 INFO GET /api/items 200\n"
        for _ in range(rng.randint(100, 2000))), 0o644, 33, 33)

    # business data (target of ransomware / bulk exfiltration) ---------------
    _mkdir(upper, "/srv/data", 0o775, 0, w.users[0].uid)
    for i in range(rng.randint(15, 80)):
        name = f"/srv/data/{rng.choice(DOC_WORDS)}_{rng.choice(DOC_WORDS)}_{i}.{rng.choice(DOC_EXT)}"
        _write(upper, name, os.urandom(rng.randint(2_000, 200_000)), 0o664, w.users[0].uid, w.users[0].uid)
        w.data_files.append(name)
    if rng.random() < 0.6:
        u = rng.choice(w.users)
        pw = _rand(rng, 18)
        body = f"db.internal:5432:*:{w.app}:{pw}\n"
        _write(upper, f"/home/{u.name}/.pgpass", body, 0o600, u.uid, u.uid)
        w.secrets.append(Secret("pgpass", f"/home/{u.name}/.pgpass", u.name, [pw], len(body)))

    # motd (run by pam_motd at each ssh session open when UsePAM is on) -----------
    # The base image has the minimal-image scripts; a server also has the sysinfo and
    # update-notifier ones, which read load/disk/memory/users and the update stamps.
    if w.ssh_pam:
        r3 = random.Random(w.seed ^ 0x307D)
        _write(upper, "/etc/update-motd.d/50-landscape-sysinfo", MOTD_SYSINFO, 0o755)
        _write(upper, "/etc/update-motd.d/90-updates-available",
               "#!/bin/sh\nstamp=/var/lib/update-notifier/updates-available\n[ ! -r \"$stamp\" ] || cat \"$stamp\"\n", 0o755)
        _write(upper, "/etc/update-motd.d/98-reboot-required",
               "#!/bin/sh\nif [ -f /var/run/reboot-required ]; then cat /var/run/reboot-required; fi\n", 0o755)
        n_up = r3.choice([0, 0, 3, 12, 41])
        _write(upper, "/var/lib/update-notifier/updates-available",
               (f"\n{n_up} updates can be applied immediately.\n"
                "To see these additional updates run: apt list --upgradable\n\n") if n_up else "\n")
        # (no /var/run/reboot-required: /var/run is a symlink to /run, which is a fresh tmpfs in the
        # sandbox, and writing it in the upper dir would shadow the symlink)

    # monitor agent, backups, cron ---------------------------------------------
    _mkdir(upper, "/usr/local/bin")
    shutil.copy(INNER / "monitor-agent", upper / "usr/local/bin/monitor-agent")
    os.chmod(upper / "usr/local/bin/monitor-agent", 0o755)
    shutil.copy(INNER / "backup.sh", upper / "usr/local/bin/backup.sh")
    os.chmod(upper / "usr/local/bin/backup.sh", 0o755)
    _mkdir(upper, "/var/backups", 0o755)
    _mkdir(upper, "/usr/sbin")
    shutil.copy(NATIVE / "sgym-cron", upper / "usr/sbin/cron")
    os.chmod(upper / "usr/sbin/cron", 0o755)
    crontab = ["SHELL=/bin/sh", "PATH=/usr/local/sbin:/usr/local/bin:/sbin:/bin:/usr/sbin:/usr/bin", "",
               f"*/{rng.choice([2, 3, 5])} * * * * root /usr/local/bin/backup.sh {adir} >/dev/null 2>&1",
               f"*/{rng.choice([1, 2])} * * * * www-data find {adir}/uploads -type f -mmin +30 -delete",
               "*/4 * * * * root gzip -f /var/log/app/app.log.1 2>/dev/null; true",
               f"*/{rng.choice([3, 6])} * * * * root /usr/bin/sqlite3 {adir}/data.db 'pragma integrity_check' >/dev/null"]
    if "redis" in w.services:
        crontab.append("*/2 * * * * root redis-cli -h 127.0.0.1 bgsave >/dev/null 2>&1")
    if w.apt_period_min:
        # stands in for apt-daily.timer / apt-daily-upgrade.timer (no systemd in the sandbox): list refresh
        # against the mirror (answered by the gym's internet sink) and an upgrade simulation
        crontab.append(f"*/{w.apt_period_min} * * * * root apt-get -qq -o Acquire::Retries=0 update >/dev/null 2>&1;"
                       " apt-get -s -qq upgrade >/dev/null 2>&1; apt list --upgradable >/dev/null 2>&1")
    _mkdir(upper, "/etc/cron.d")
    _write(upper, "/etc/crontab", "\n".join(crontab) + "\n")
    crontab_gid = next((int(g.split(":")[2]) for g in group if g.startswith("crontab:")), 0)
    _mkdir(upper, "/var/spool/cron/crontabs", 0o1730, 0, crontab_gid)
    for u in w.users:
        if rng.random() < 0.4:
            line = rng.choice(["*/2 * * * * cd ~ && ls -la > /dev/null",
                               "*/3 * * * * curl -s -m 2 http://api.partner.example/v2/health >/dev/null",
                               "*/5 * * * * tar czf /tmp/home-$(id -u).tgz -C ~ . 2>/dev/null"])
            _write(upper, f"/var/spool/cron/crontabs/{u.name}", line + "\n", 0o600, u.uid, crontab_gid)

    # nginx -------------------------------------------------------------------
    if "nginx" in w.services:
        _write(upper, "/etc/nginx/sites-enabled/default",
               "server {\n  listen 80 default_server;\n  server_name _;\n  access_log /var/log/nginx/access.log;\n"
               f"  location /static/ {{ root {adir}; }}\n  location / {{ proxy_pass http://127.0.0.1:8000; }}\n}}\n")

    # init ---------------------------------------------------------------------
    init = (INNER / "init.sh").read_text()
    _write(upper, "/usr/sbin/init", init, 0o755)
    _write(upper, "/etc/default/sgym-services", " ".join(w.services) + f"\nAPP={w.app}\nIP={w.ip}\n")


def _write_project(upper: Path, home: str, u: User, rng: random.Random) -> None:
    proj = f"{home}/projects/tool"
    _mkdir(upper, f"{home}/projects", 0o755, u.uid, u.uid)
    _mkdir(upper, proj, 0o755, u.uid, u.uid)
    _write(upper, f"{proj}/tool.c",
           "#include <stdio.h>\n#include <string.h>\nint main(int c,char**v){if(c>1&&!strcmp(v[1],\"--help\"))"
           "{puts(\"usage: tool [--help]\");return 0;}FILE*f=fopen(\"/etc/hostname\",\"r\");char b[64]={0};"
           "if(f){fgets(b,63,f);fclose(f);}printf(\"host %s\",b);return 0;}\n", 0o644, u.uid, u.uid)
    _write(upper, f"{proj}/Makefile", "tool: tool.c\n\tgcc -O2 -o tool tool.c\ntest: tool\n\t./tool --help\n\tpython3 -m pytest -q\n",
           0o644, u.uid, u.uid)
    _write(upper, f"{proj}/test_tool.py",
           "import subprocess\n\ndef test_help():\n    out = subprocess.run(['./tool', '--help'], capture_output=True, text=True)\n"
           "    assert 'usage' in out.stdout\n", 0o644, u.uid, u.uid)
