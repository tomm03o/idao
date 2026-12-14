# sgym_traces: real gym episodes in stpu format

Produced by `python -m sgym.real.export` (in `sgym-rl-gyms.zip`), 13 Dec 2026.

* `<run>/<campaign>.parquet`: one file per episode. Columns = `stpu.schema.COLUMNS` in order,
  plus `campaign` (episode id) and `run`. `host` is unique per episode: every episode is its own
  procedurally generated host (users, secrets, services, app), so a split by host is a split by campaign.
* `manifest.csv`: one row per episode: family (`benign` = no attack), channel (ssh / webshell /
  revshell), role, stealth, primitives executed, n_events, n_evil_events, exfil_verified (checked
  on the content that arrived at the sink).
* `processes.parquet`: process-level ground truth (campaign, pid, ppid, uid, comms, evil, evil_frac,
  stages, prims, family).

Labels: `label_evil` per event = the attacker's cgroup + provenance (exec of files the attacker
wrote, rc files the attacker modified, ptrace/process_vm_writev injection, fork inheritance).
`label_attack_family` is set on evil events. `verdict` and `taint` are empty: these are raw sensor
traces, not enforcement output.

Content: 744 episodes, 16.07 M events, 384,227 processes. 577 attack episodes across 10 families
(db_dump, cryptominer, lateral, ransomware, insider, fileless, cred_exfil, backdoor, explore =
random walk over primitives, replay = chains found by the red agent) and 167 benign-only episodes.

Runs: real1-3 and drift1 (488 episodes) predate the server background; real4 (256 episodes) has it:
199 hosts with sshd UsePAM + pam_motd (update-motd.d runs at every ssh session, the attacker's
included), 207 with periodic apt (list refresh against the mirror + upgrade simulation), 174 with
internet SSH noise (4,219 attempts: version scanners and password guessers, common names and
sometimes a real user). manifest.csv columns ssh_pam_motd, ssh_password_auth, apt_period_min and
internet_ssh_attempts say which host has what. All of it is labelled benign.

exfil_verified: re-verified on 13 Dec from the saved captures after two verifier fixes (ssh-key
needles never matched; DNS datagrams were not reassembled). 7 episodes of real1-3 gained a
verified exfil.

Read this before you use them as "independent campaigns":
1. Hosts, users, secrets, timing, order and parameters vary per episode, but every attack is
   built from the same 46 primitives written by us. They count as independent draws from ONE
   attack grammar, not as 392 independent real-world campaigns. For a transfer test, hold out
   whole families (as in RESULTS.md: lateral, fileless, cryptominer, explore), not episodes.
2. The benign side comes from our generator: admin/dev/DBA sessions with hard negatives (an admin
   reading .env, a backup that sends secrets to the internal server, legitimate use of the diag
   endpoint, base64, outbound ssh, sqlite dumps), web clients, cron, monitoring, and in real4 also
   pam_motd, apt and internet SSH noise. Still missing: systemd units and timers (no systemd in the
   sandbox: apt runs from cron), unattended-upgrades actually installing packages, package
   installs by admins, log rotation by logrotate. FPR measured here remains optimistic.
3. The base rootfs is the container's root via overlay (not a clean distro image): a few files
   are foreign to a real server.
4. Cron runs with a compressed minute (seconds instead of 60 s): cron timing is not realistic.
5. pids are relative to the episode's pid namespace (pid 1 = the host's init).
