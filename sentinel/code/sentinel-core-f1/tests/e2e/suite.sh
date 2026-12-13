#!/bin/sh
# Sentinel Core end-to-end suite. Runs INSIDE a throw-away VM as root
# (see tests/e2e/run.sh). Every check executes a real attack primitive
# against the real kernel and asserts on the kernel's answer.
set -u
PASS=0
FAIL=0
LOG=/tmp/events.jsonl
A=/usr/bin/snt-attack
S=/usr/bin/sentinel
mkdir -p /root/bin /root/secrets /run/sentinel-state

ok()   { PASS=$((PASS+1)); echo "PASS  $1"; }
bad()  { FAIL=$((FAIL+1)); echo "FAIL  $1"; [ -f /tmp/out ] && sed 's/^/      | /' /tmp/out; }

# check NAME EXPECTED_RC CMD...
check() {
  name=$1; want=$2; shift 2
  "$@" >/tmp/out 2>&1; rc=$?
  if [ "$rc" -eq "$want" ]; then ok "$name"; else bad "$name (rc=$rc, want $want)"; fi
}

# Fresh copy of the attack tool = fresh inode = fresh identity for the gate,
# so strikes from one scenario never leak into another.
tool() { cp $A /root/bin/$1; echo /root/bin/$1; }

listener() { # keep a TCP sink alive on port $1
  ( while true; do nc -l -p "$1" >/dev/null 2>&1; done ) &
}

head -c 3200 /dev/urandom | base64 > /root/secrets/id_rsa
echo "db_password=hunter2" > /root/secrets/db.env
TOKEN=test-token
HASH=$(printf %s "$TOKEN" | sha256sum | cut -d' ' -f1)
cat > /root/policy.toml <<EOF
[agent]
tick_ms = 100
state_dir = "/run/sentinel-state"
event_log = "$LOG"
cgroup_root = ""
shutdown_token_sha256 = "$HASH"
pin_tainted_inodes = 1000

[telemetry]
path = "/tmp/telemetry.jsonl"
host = "e2e-vm"

[enforce]
rules = ["egress", "fileless", "anon_exec", "sqpoll", "bpf", "kmod", "ptrace", "self_protect", "revoke"]

[secrets]
paths = ["/root/secrets"]

[[badge]]
path = "/usr/bin/sentinel"
flags = ["admin"]

[[allow]]
cidr = "127.0.0.1"
ports = [9001]

[gate]
k_max = 3
fusion_window_ns = 300000000000
cut_on_kirchhoff = true
cut_on_statistical_alone = false
kill_on_revoke = false
strike_on_observe = false
EOF

listener 9000
listener 9001
sleep 0.5

echo "== baseline without Sentinel (the attacks must work)"
check "baseline: secret exfiltration succeeds"   0 $(tool b1) exfil /root/secrets/id_rsa 127.0.0.1 9000 direct
check "baseline: memfd fileless exec succeeds"   0 $(tool b2) memfd-exec
check "baseline: anonymous W->X succeeds"        0 $(tool b3) anon-exec mprotect
check "baseline: probe_write_user BPF loads"     0 $(tool b4) bpf evil

echo "== starting agent"
$S check --policy /root/policy.toml >/tmp/out 2>&1 || { cat /tmp/out; }
$S run --policy /root/policy.toml >/tmp/agent.out 2>&1 &
AGENT=$!
for i in $(seq 1 100); do grep -q '"started"' $LOG 2>/dev/null && break; sleep 0.1; done
if grep -q '"started"' $LOG 2>/dev/null; then ok "agent started (pid $AGENT)"; else bad "agent did not start"; cat /tmp/agent.out; echo "SUMMARY pass=$PASS fail=$((FAIL))"; exit 1; fi

echo "== provenance DLP"
check "secret read then connect: denied"              10 $(tool t1) exfil /root/secrets/id_rsa 127.0.0.1 9000 direct
check "allow-listed destination still reachable"       0 $(tool t2) exfil /root/secrets/id_rsa 127.0.0.1 9001 direct
check "untainted process is not affected"              0 $(tool t3) exfil - 127.0.0.1 9000 clean
check "connect first, read secret, then send: denied" 11 $(tool t4) exfil /root/secrets/db.env 127.0.0.1 9000 preconnect
check "taint inherited across fork"                   10 $(tool t5) exfil /root/secrets/id_rsa 127.0.0.1 9000 fork
check "secret read by another thread"                 10 $(tool t6) exfil /root/secrets/id_rsa 127.0.0.1 9000 thread
check "taint survives execve"                         10 $(tool t7) exfil /root/secrets/id_rsa 127.0.0.1 9000 exec
check "unconnected UDP sendto: denied"                11 $(tool t8) exfil /root/secrets/db.env 127.0.0.1 9002 udp

C=$(tool t9)
check "copy secret to a new file"                      0 $C copy /root/secrets/id_rsa /tmp/innocent.txt
check "exfil of the copy (derived taint): denied"     10 $(tool t10) exfil /tmp/innocent.txt 127.0.0.1 9000 direct

rm -f /tmp/fifo; mkfifo /tmp/fifo
R=$(tool t11)
$R fifo-relay /tmp/fifo 127.0.0.1 9000 >/tmp/relay.out 2>&1 &
RP=$!
sleep 0.3
$(tool t12) pipe-writer /root/secrets/db.env /tmp/fifo
wait $RP; rc=$?
cp /tmp/relay.out /tmp/out
[ $rc -eq 10 ] && ok "relay through a FIFO (untainted relay process): denied" || bad "relay through a FIFO (rc=$rc, want 10)"

U=$(tool t13)
$U unix-relay /tmp/u.sock 127.0.0.1 9000 >/tmp/relay.out 2>&1 &
RP=$!
sleep 0.3
$(tool t14) unix-sender /root/secrets/db.env /tmp/u.sock
wait $RP; rc=$?
cp /tmp/relay.out /tmp/out
[ $rc -eq 10 ] && ok "relay through a unix socket: denied" || bad "relay through a unix socket (rc=$rc, want 10)"

echo "== fileless and in-memory code"
check "memfd_create + fexecve: denied"                20 $(tool f1) memfd-exec
check "anonymous RW -> RX mprotect: denied"           21 $(tool f2) anon-exec mprotect
check "anonymous RWX mmap: denied"                    21 $(tool f3) anon-exec mmap

echo "== BPF, io_uring, modules"
check "BPF program with probe_write_user: denied"     22 $(tool k1) bpf evil
check "benign BPF program: allowed"                    0 $(tool k2) bpf benign
check "io_uring without SQPOLL: allowed"               0 $(tool k3) uring plain
check "io_uring SQPOLL (unattributable kthread): denied" 24 $(tool k4) uring sqpoll
printf '\177ELF-not-a-module' > /root/fake.ko
insmod /root/fake.ko >/tmp/out 2>&1
grep -q '"type":"kmod".*"verdict":"deny"' $LOG && ok "kernel module load: denied by Sentinel" || bad "kernel module load not denied"

echo "== ptrace and self-protection"
H=$(tool p1)
$H hold /root/secrets/db.env 20 >/tmp/hold.out 2>&1 &
HP=$!
sleep 0.5
check "untainted tracer attaching to tainted process: denied" 25 $(tool p2) ptrace $HP
$S taint $HP >/tmp/out 2>&1
grep -q secret_read /tmp/out && ok "kernel taint query shows secret_read" || bad "kernel taint query"
kill $HP 2>/dev/null
check "SIGKILL to the agent from root shell tool: denied"     26 $(tool p3) kill $AGENT
kill -0 $AGENT 2>/dev/null && ok "agent survived" || bad "agent died"
bpftool prog show name snt_sendmsg >/tmp/out 2>&1
grep -qi "not permitted\|error" /tmp/out && ok "foreign process cannot open the agent's BPF programs" || bad "bpftool could open agent programs"

echo "== cross-session revocation (k_max = 3)"
X=$(tool r1)
$X exfil /root/secrets/id_rsa 127.0.0.1 9000 direct >/dev/null 2>&1
$X exfil /root/secrets/id_rsa 127.0.0.1 9000 direct >/dev/null 2>&1
$X exfil /root/secrets/id_rsa 127.0.0.1 9000 direct >/dev/null 2>&1
sleep 0.5
check "revoked identity cannot connect even without secrets" 10 $X exfil - 127.0.0.1 9000 clean
check "a different identity is unaffected"                    0 $(tool r2) exfil - 127.0.0.1 9000 clean
$S status >/tmp/out 2>&1
grep -q '"Revoked"' /tmp/out && ok "gate state records the revocation" || bad "gate state lacks revocation"

echo "== accounting"
N=$(grep -c '"type":"egress".*"verdict":"deny"' $LOG)
[ "$N" -ge 8 ] && ok "egress deny events logged ($N)" || bad "egress deny events logged ($N)"
grep -q '"reason":"inode_tainted"' $LOG && ok "derived inode taint reported" || bad "derived inode taint not reported"

echo "== shutdown"
check "stop with wrong token refused" 1 $S stop --token wrong
check "stop with right token"         0 $S stop --token $TOKEN
for i in $(seq 1 50); do kill -0 $AGENT 2>/dev/null || break; sleep 0.1; done
kill -0 $AGENT 2>/dev/null && bad "agent still running after stop" || ok "agent exited"
check "after stop: exfiltration works again (no residual hooks)" 0 $(tool z1) exfil /root/secrets/id_rsa 127.0.0.1 9000 direct

n=$(wc -l < /tmp/telemetry.jsonl 2>/dev/null || echo 0)
[ "$n" -gt 0 ] && ok "telemetry: $n sentinel.event.v1 records written" || bad "no telemetry written"
# the host side extracts these lines and validates them against the schema
sed 's/^/TELEMETRY /' /tmp/telemetry.jsonl 2>/dev/null

echo "---- event log sample"
grep -E '"type":"(egress|fileless_exec|anon_exec|bpf_load|sqpoll|ptrace|self_protect|kmod|revoked)"' $LOG | head -n 12
echo "---- agent stderr"
tail -n 5 /tmp/agent.out
echo "SUMMARY pass=$PASS fail=$FAIL"
[ $FAIL -eq 0 ]
