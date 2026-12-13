#!/bin/sh
# Statistical pipeline end-to-end. Runs INSIDE the throw-away VM as root
# (tests/e2e/run.sh <vmlinuz> tests/e2e/detect.sh).
#
#   record (accounting only) -> sign Golden Pool -> agent with pool
#   -> benign traffic: no quarantine
#   -> bulk exfiltration from an untainted process: Kirchhoff quarantine
#   -> quarantine enforced in kernel, other cgroups unaffected
#   -> quarantine survives an agent restart -> admin release lifts it
#
# The exfiltrating process never touches a labelled secret, so provenance
# DLP cannot see it: only the per-cgroup statistical layer can.
set -u
PASS=0
FAIL=0
LOG=/tmp/detect.jsonl
A=/usr/bin/snt-attack
S=/usr/bin/sentinel
CG=/sys/fs/cgroup
TICK=50
mkdir -p /run/sentinel-state /root/keys /root/secrets
echo "unused=1" > /root/secrets/placeholder.env

ok()  { PASS=$((PASS+1)); echo "PASS  $1"; }
bad() { FAIL=$((FAIL+1)); echo "FAIL  $1"; [ -f /tmp/out ] && sed 's/^/      | /' /tmp/out; }
summary() { echo "SUMMARY pass=$PASS fail=$FAIL"; [ "$FAIL" -eq 0 ]; exit $?; }

# incg CGROUP CMD... : run CMD inside cgroup CGROUP (created on demand)
incg() {
  g=$1; shift
  mkdir -p "$CG/$g"
  sh -c 'echo $$ > "$0/cgroup.procs" && exec "$@"' "$CG/$g" "$@"
}
# benign CGROUP TICKS SEED : steady service traffic, 2 KB/tick +/-60%
benign() { incg "$1" $A pace 127.0.0.1 9000 2000 $TICK "$2" 60 "$3" >/dev/null 2>&1; }
# can_send CGROUP : 0 if a fresh TCP connection + write succeeds in 5 s
can_send() { incg "$1" timeout 5 $A exfil - 127.0.0.1 9000 clean >/tmp/out 2>&1; }
wait_log() { # wait_log PATTERN SECONDS
  i=0; while [ $i -lt $(($2*10)) ]; do grep -q "$1" $LOG 2>/dev/null && return 0; sleep 0.1; i=$((i+1)); done; return 1
}

$A sink 9000 >/dev/null 2>&1 &
sleep 0.3

echo "== record a clean calibration window"
# block 5 needs >= 143 blocks (8 fit + 100 calibration at fit 0.3) = 715 ticks
REC_SECS=48
benign svc 1100 11 & B1=$!
benign peer 1100 12 & B2=$!
sleep 1
$S record --tick-ms $TICK --duration-secs $REC_SECS --out /root/rec.json >/tmp/out 2>&1
if [ -s /root/rec.json ]; then ok "recording written"; else bad "record failed"; summary; fi
wait $B1 $B2

echo "== sign the Golden Pool"
$S keygen --secret /root/keys/pool.sk --public /root/keys/pool.pk >/tmp/out 2>&1 || { bad "keygen"; summary; }
$S pool build --recording /root/rec.json --secret /root/keys/pool.sk --out /root/pool.json \
   --block 5 --kirchhoff-floor-bytes 16384 >/tmp/out 2>&1
cat /tmp/out
if grep -q '"/svc"' /tmp/out && grep -q '"/peer"' /tmp/out; then ok "pool covers /svc and /peer"; else bad "pool build"; summary; fi
check_v() { $S pool verify --pool /root/pool.json --pubkey /root/keys/pool.pk >/tmp/out 2>&1; }
if check_v; then ok "pool signature verifies"; else bad "pool verify"; fi
cp /root/pool.json /root/pool.tampered.json
sed -i 's/"payload":"./"payload":"A/' /root/pool.tampered.json
if $S pool verify --pool /root/pool.tampered.json --pubkey /root/keys/pool.pk >/tmp/out 2>&1; then
  bad "tampered pool accepted"; else ok "tampered pool rejected"; fi

TOKEN=detect-token
HASH=$(printf %s "$TOKEN" | sha256sum | cut -d' ' -f1)
cat > /root/policy.toml <<EOP
[agent]
tick_ms = $TICK
state_dir = "/run/sentinel-state"
event_log = "$LOG"
cgroup_root = ""
shutdown_token_sha256 = "$HASH"

[enforce]
rules = ["egress", "self_protect", "revoke"]

[secrets]
paths = ["/root/secrets"]

[[badge]]
path = "/usr/bin/sentinel"
flags = ["admin"]

[detector]
pool = "/root/pool.json"
pubkey = "/root/keys/pool.pk"

[gate]
k_max = 3
cut_on_kirchhoff = true
cut_on_statistical_alone = false
EOP

start_agent() {
  $S run --policy /root/policy.toml >>/tmp/agent.out 2>&1 &
  AGENT=$!
  n0=$(grep -c '"started"' $LOG 2>/dev/null || echo 0)
  i=0; while [ $i -lt 100 ]; do
    n=$(grep -c '"started"' $LOG 2>/dev/null || echo 0); [ "$n" -gt "$n0" ] && return 0; sleep 0.1; i=$((i+1))
  done
  return 1
}
stop_agent() {
  $S stop --token $TOKEN >/dev/null 2>&1
  i=0; while kill -0 $AGENT 2>/dev/null && [ $i -lt 50 ]; do sleep 0.1; i=$((i+1)); done
}

echo "== agent with the signed pool"
if start_agent; then ok "agent started with statistical layer"; else bad "agent start"; cat /tmp/agent.out; summary; fi
grep -q '"/svc"' $LOG && ok "tracker armed for /svc" || bad "no tracker for /svc"

echo "== benign traffic (15 s)"
benign svc 300 21 & B1=$!
benign peer 300 22 & B2=$!
wait $B1 $B2
if grep -q '"quarantine_cgroup"' $LOG; then bad "benign traffic caused a quarantine"; grep quarantine $LOG; else ok "benign traffic: no quarantine"; fi
if can_send svc; then ok "/svc egress works before the attack"; else bad "/svc egress before attack"; fi

echo "== bulk exfiltration from an untainted process in /svc"
incg svc $A pace 127.0.0.1 9000 200000 $TICK 40 10 31 >/tmp/burst.out 2>&1 &
BURST=$!
if wait_log '"action":"quarantine_cgroup".*"cgroup":"/svc".*"ok":true' 15 \
   || wait_log '"cgroup":"/svc".*"action":"quarantine_cgroup"' 1; then
  ok "Kirchhoff budget quarantined /svc"
else bad "no quarantine of /svc"; tail -20 $LOG; fi
wait $BURST
grep '"stat_alarm"' $LOG | grep -q '"Kirchhoff"' && ok "Kirchhoff alarm logged with evidence" || bad "no Kirchhoff alarm"
grep -q '"type":"taint"' $LOG && bad "burst process was tainted (test invalid)" || ok "attacker never touched a secret (DLP blind)"

if can_send svc; then bad "quarantined /svc can still send"; else ok "quarantined /svc cannot send (kernel drop)"; fi
if can_send peer; then ok "/peer unaffected"; else bad "/peer blocked"; fi

echo "== quarantine persists across agent restart"
stop_agent
start_agent || { bad "agent restart"; cat /tmp/agent.out; summary; }
if can_send svc; then bad "quarantine lost on restart"; else ok "quarantine re-applied after restart"; fi

echo "== administrator release"
$S release --cgroup /svc --token wrong >/tmp/out 2>&1
if can_send svc; then bad "release with wrong token worked"; else ok "release with wrong token refused"; fi
$S release --cgroup /svc --token $TOKEN >/tmp/out 2>&1
sleep 0.3
if can_send svc; then ok "release lifts the quarantine"; else bad "still blocked after release"; fi
benign svc 60 41
sleep 0.5
if can_send svc; then ok "no immediate re-quarantine after release"; else bad "re-quarantined after release"; fi

stop_agent
summary
