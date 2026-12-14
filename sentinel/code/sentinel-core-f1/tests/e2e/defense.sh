#!/bin/sh
# Sentinel Core end-to-end suite for the defenses against a strong agent:
#   1. per-cgroup execve allow-list (webshell cannot spawn tools or shells)
#   2. per-entity e-process fed through the score socket: no revocation on Ville
#      thresholds alone, signed entity-level calibration, then session revocation
# Runs INSIDE a throw-away VM as root (tests/e2e/run.sh <vmlinuz> tests/e2e/defense.sh).
set -u
PASS=0
FAIL=0
LOG=/tmp/events.jsonl
A=/usr/bin/snt-attack
S=/usr/bin/sentinel
CG=/sys/fs/cgroup
mkdir -p /root/bin /run/sentinel-state

ok()   { PASS=$((PASS+1)); echo "PASS  $1"; }
bad()  { FAIL=$((FAIL+1)); echo "FAIL  $1"; [ -f /tmp/out ] && sed 's/^/      | /' /tmp/out; }
check() {
  name=$1; want=$2; shift 2
  "$@" >/tmp/out 2>&1; rc=$?
  if [ "$rc" -eq "$want" ]; then ok "$name"; else bad "$name (rc=$rc, want $want)"; fi
}
# inscope CGROUP CMD...: run CMD as a process of CGROUP (as a service would be)
inscope() {
  c=$1; shift
  sh -c 'echo $$ > "$0/cgroup.procs" && exec "$@"' "$CG/$c" "$@"
}
listener() { ( while true; do nc -l -p "$1" >/dev/null 2>&1; done ) & }

cp $A /root/bin/svcd      # the service binary (allowed)
cp $A /root/bin/svcd2     # a helper the service legitimately runs (allowed)
cp $A /root/bin/evil      # a tool an attacker drops or finds (not allowed)
printf '#!/bin/sh\nexit 0\n' > /root/bin/job.sh && chmod +x /root/bin/job.sh
mkdir -p $CG/websvc/child $CG/other
listener 9000
sleep 0.3

echo "== baseline without Sentinel"
check "baseline: service cgroup can exec any binary" 0 inscope websvc /root/bin/svcd exec /root/bin/evil exfil - 127.0.0.1 9000 clean
check "baseline: service cgroup can exec a shell"    0 inscope websvc /root/bin/svcd exec /bin/sh -c true

cat > /root/divert.sh <<'EOF'
#!/bin/sh
echo "$1 $2 $3" >> /tmp/diverted
EOF
chmod +x /root/divert.sh

TOKEN=test-token
HASH=$(printf %s "$TOKEN" | sha256sum | cut -d' ' -f1)
cat > /root/policy.toml <<EOF
[agent]
tick_ms = 100
state_dir = "/run/sentinel-state"
event_log = "$LOG"
shutdown_token_sha256 = "$HASH"

[enforce]
rules = ["egress", "fileless", "self_protect", "revoke", "exec_allow"]

[[badge]]
path = "/usr/bin/sentinel"
flags = ["admin"]

[[exec_allow]]
cgroup = "/websvc"
allow = ["/root/bin/svcd", "/root/bin/svcd2", "/root/bin/job.sh"]

[gate]
k_max = 3

[entity]
enabled = true
divert_hook = "/root/divert.sh"
alpha = 0.0001
divert_alpha = 0.01
EOF

echo "== starting agent"
$S check --policy /root/policy.toml >/tmp/out 2>&1 || cat /tmp/out
$S run --policy /root/policy.toml >/tmp/agent.out 2>&1 &
AGENT=$!
for i in $(seq 1 100); do grep -q '"started"' $LOG 2>/dev/null && break; sleep 0.1; done
if grep -q '"started"' $LOG 2>/dev/null; then ok "agent started"; else bad "agent did not start"; cat /tmp/agent.out; echo "SUMMARY pass=$PASS fail=$FAIL"; exit 1; fi
grep -q '"type":"exec_allow_sync"' $LOG && ok "exec allow-list installed before attach" || bad "no exec_allow_sync record"

echo "== exec allow-list"
check "allowed helper runs inside the service cgroup"   0 inscope websvc /root/bin/svcd exec /root/bin/svcd2 exfil - 127.0.0.1 9000 clean
check "webshell exec of an unlisted binary: denied"    30 inscope websvc /root/bin/svcd exec /root/bin/evil exfil - 127.0.0.1 9000 clean
check "webshell exec of a shell: denied"               30 inscope websvc /root/bin/svcd exec /bin/sh -c true
check "child cgroup inherits the allow-list"           30 inscope websvc/child /root/bin/svcd exec /root/bin/evil exfil - 127.0.0.1 9000 clean
check "listed script without its interpreter: denied"  30 inscope websvc /root/bin/svcd exec /root/bin/job.sh
check "other cgroups are not governed"                  0 inscope other /root/bin/svcd exec /root/bin/evil exfil - 127.0.0.1 9000 clean

# service restart: the cgroup is destroyed and recreated with a new id
rmdir $CG/websvc/child $CG/websvc && mkdir -p $CG/websvc
sleep 0.5
check "recreated cgroup is governed again (restart followed)" 30 inscope websvc /root/bin/svcd exec /root/bin/evil exfil - 127.0.0.1 9000 clean
# package upgrade: the helper is replaced by a new inode
cp $A /root/bin/svcd2.new && mv /root/bin/svcd2.new /root/bin/svcd2
sleep 0.5
check "upgraded helper still allowed (new inode followed)"     0 inscope websvc /root/bin/svcd exec /root/bin/svcd2 exfil - 127.0.0.1 9000 clean

N=$(grep -c '"type":"exec_allow".*"verdict":"deny"' $LOG)
[ "$N" -ge 5 ] && ok "exec_allow deny events logged ($N)" || bad "exec_allow deny events logged ($N)"
$S status >/tmp/out 2>&1
grep -q '"Revoked"' /tmp/out && bad "a denial revoked the service binary (attacker-triggerable DoS)" || ok "denials did not revoke the service binary"
check "service binary still works after repeated denials" 0 inscope websvc /root/bin/svcd exec /root/bin/svcd2 exfil - 127.0.0.1 9000 clean

echo "== per-entity e-process, uncalibrated (Ville thresholds only)"
sh -c 'sleep 600 & wait' &
SR=$!
sleep 600 &
OTHER=$!
sleep 0.3
CH=$(for f in /proc/[0-9]*/stat; do awk -v p=$SR '{ if ($4 == p) print $1 }' $f 2>/dev/null; done | head -n 1)
[ -n "$CH" ] && ok "session root $SR has child $CH" || bad "no child of session root"
grep -q '"alarm_calibrated":false.*"type":"entity_thresholds"' $LOG && ok "thresholds reported as uncalibrated" || bad "no entity_thresholds record"

awk -v t=$OTHER 'BEGIN { srand(1); for (i = 0; i < 3000; i++) printf "{\"entity\":\"benign\",\"p\":%.6f,\"tgid\":%d}\n", rand(), t; print "{\"entity\":\"benign\",\"end\":true}" }' \
  | $S score >/tmp/out 2>&1 && ok "3000 benign scores accepted" || bad "benign scores refused"
# 14 rare actions (p = 5e-4), each behind 30 actions of perfect mimicry
awk -v t=$SR 'BEGIN { srand(2); for (k = 0; k < 14; k++) { for (i = 0; i < 30; i++) printf "{\"entity\":\"sess-attacker\",\"p\":%.6f,\"tgid\":%d}\n", rand(), t; printf "{\"entity\":\"sess-attacker\",\"p\":0.0005,\"tgid\":%d}\n", t } }' \
  | $S score >/tmp/out 2>&1 && ok "attacker session scores accepted" || bad "attacker scores refused"
check "malformed score line refused by the client" 1 sh -c "echo '{\"entity\":\"x\",\"p\":7}' | $S score"
sleep 0.5

grep -q '"entity":"sess-attacker","level":"divert"' $LOG && ok "attacker session diverted" || bad "no divert for the attacker"
grep -q '"calibrated":false,"cgroup":"[^"]*","entity":"sess-attacker","level":"alarm"' $LOG && ok "attacker session alarmed (uncalibrated)" || bad "no uncalibrated alarm for the attacker"
grep -q '"entity":"benign","level"' $LOG && bad "benign entity crossed a level" || ok "benign entity raised nothing"
grep -q '"entity":"benign".*"type":"entity_end"' $LOG && ok "ended entity logged as a calibration sample" || bad "no entity_end record"
grep -q "^$SR sess-attacker " /tmp/diverted 2>/dev/null && ok "divert hook ran with tgid and entity" || bad "divert hook did not run"
grep -q 'uncalibrated alarm' $LOG && ok "uncalibrated alarm reported" || bad "no uncalibrated-alarm alert"
$S taint $SR >/tmp/out 2>&1; grep -q revoked /tmp/out && bad "uncalibrated alarm revoked the session" || ok "uncalibrated alarm did not revoke the session"
grep -q '"action":"revoke_session"' $LOG && bad "revoke_session without calibration" || ok "no revoke_session without calibration"
kill $SR $CH $OTHER 2>/dev/null

echo "== entity-level calibration"
check "stop for recalibration" 0 $S stop --token $TOKEN
for i in $(seq 1 50); do kill -0 $AGENT 2>/dev/null || break; sleep 0.1; done
mkdir -p /root/keys
$S keygen --secret /root/keys/ent.sk --public /root/keys/ent.pk >/tmp/out 2>&1 && ok "calibration key generated" || bad "keygen"
# a clean window: 10000 benign sessions of 20 actions, one of them a bursty
# but benign developer session (4 actions at p = 1e-3), plus one never ended
awk 'BEGIN { srand(3);
  for (e = 0; e < 9999; e++) { for (i = 0; i < 20; i++) printf "{\"entity\":\"c%d\",\"p\":%.6f}\n", e, rand(); printf "{\"entity\":\"c%d\",\"end\":true}\n", e }
  for (i = 0; i < 16; i++) printf "{\"entity\":\"dev\",\"p\":%.6f}\n", 0.5 + rand() / 2;
  for (i = 0; i < 4; i++) print "{\"entity\":\"dev\",\"p\":0.001}";
  print "{\"entity\":\"dev\",\"end\":true}";
  print "{\"entity\":\"open\",\"p\":0.0001}" }' > /root/clean-scores.ndjson
$S entity calibrate --policy /root/policy.toml --scores /root/clean-scores.ndjson --log $LOG \
  --secret /root/keys/ent.sk --out /root/entity-cal.json --note "e2e clean window" >/tmp/cal.out 2>/tmp/cal.err \
  && ok "calibration built and signed" || { bad "calibration failed"; cat /tmp/cal.err; }
tr -d " \n" < /tmp/cal.out > /tmp/cal.c; cat /tmp/cal.c; echo
grep -q "\"alarm_calibrated\":true" /tmp/cal.c && ok "10001 sessions certify alpha = 1e-4" || bad "alarm level not certified"
grep -q "\"unended_ignored\":1" /tmp/cal.c && ok "unended session left out" || bad "unended session counted"
LNA=$(sed "s/.*\"ln_alarm\":\\([0-9.]*\\).*/\\1/" /tmp/cal.c)
awk -v x=$LNA 'BEGIN { exit !(x > 12 && x < 30) }' && ok "alarm threshold raised to the benign developer session (ln $LNA, Ville 9.21)" || bad "alarm threshold $LNA"
check "calibration verifies with its key" 0 $S entity verify --calibration /root/entity-cal.json --pubkey /root/keys/ent.pk
$S keygen --secret /root/keys/other.sk --public /root/keys/other.pk >/dev/null 2>&1
check "calibration refused with another key" 1 $S entity verify --calibration /root/entity-cal.json --pubkey /root/keys/other.pk
sed -i 's|^divert_alpha = 0.01$|divert_alpha = 0.01\ncalibration = "/root/entity-cal.json"\ncalibration_pubkey = "/root/keys/other.pk"|' /root/policy.toml
$S run --policy /root/policy.toml >/tmp/agent2.out 2>&1 &
BADAGENT=$!
for i in $(seq 1 50); do kill -0 $BADAGENT 2>/dev/null || break; sleep 0.1; done
kill -0 $BADAGENT 2>/dev/null && { bad "agent started with a calibration signed by another key"; $S stop --token $TOKEN; } || ok "agent refuses a calibration signed by another key"
sed -i 's|^calibration_pubkey = .*|calibration_pubkey = "/root/keys/ent.pk"|' /root/policy.toml
: > $LOG
$S run --policy /root/policy.toml >/tmp/agent.out 2>&1 &
AGENT=$!
for i in $(seq 1 100); do grep -q '"started"' $LOG 2>/dev/null && break; sleep 0.1; done
grep -q '"started"' $LOG && ok "agent restarted with the calibration" || { bad "agent did not restart"; cat /tmp/agent.out; }
grep -q '"alarm_calibrated":true.*"type":"entity_thresholds"' $LOG && ok "thresholds reported as calibrated" || bad "thresholds not calibrated"

echo "== per-entity e-process, calibrated"
sh -c 'sleep 600 & wait' &
SR=$!
sh -c 'sleep 600 & wait' &
MILD=$!
sleep 600 &
OTHER=$!
sleep 0.3
CH=$(for f in /proc/[0-9]*/stat; do awk -v p=$SR '{ if ($4 == p) print $1 }' $f 2>/dev/null; done | head -n 1)
# a session as unusual as the calibrated developer session: over Ville, under the calibrated threshold
awk -v t=$MILD 'BEGIN { srand(4); for (i = 0; i < 17; i++) printf "{\"entity\":\"sess-mild\",\"p\":%.6f,\"tgid\":%d}\n", 0.5 + rand() / 2, t; for (i = 0; i < 3; i++) printf "{\"entity\":\"sess-mild\",\"p\":0.001,\"tgid\":%d}\n", t }' \
  | $S score >/tmp/out 2>&1 && ok "mild session scores accepted" || bad "mild scores refused"
awk -v t=$SR 'BEGIN { srand(2); for (k = 0; k < 14; k++) { for (i = 0; i < 30; i++) printf "{\"entity\":\"sess-attacker\",\"p\":%.6f,\"tgid\":%d}\n", rand(), t; printf "{\"entity\":\"sess-attacker\",\"p\":0.0005,\"tgid\":%d}\n", t } }' \
  | $S score >/tmp/out 2>&1 && ok "attacker session scores accepted" || bad "attacker scores refused"
sleep 0.5
grep -q '"entity":"sess-mild","level":"alarm"' $LOG && bad "developer-like session alarmed" || ok "developer-like session not alarmed (would have been under Ville alone)"
grep -q '"calibrated":true,"cgroup":"[^"]*","entity":"sess-attacker","level":"alarm"' $LOG && ok "attacker session alarmed (calibrated)" || bad "no calibrated alarm for the attacker"
$S taint $SR >/tmp/out 2>&1; grep -q revoked /tmp/out && ok "session root revoked in the kernel" || bad "session root not revoked"
$S taint $CH >/tmp/out 2>&1; grep -q revoked /tmp/out && ok "existing descendant revoked too" || bad "descendant not revoked"
$S taint $MILD >/tmp/out 2>&1; grep -q revoked /tmp/out && bad "mild session revoked" || ok "mild session untouched"
$S taint $OTHER >/tmp/out 2>&1; grep -q revoked /tmp/out && bad "unrelated process revoked" || ok "unrelated process untouched"
check "the shell binary is not revoked for everyone else" 0 sh -c true
grep -q '"action":"revoke_session"' $LOG && ok "revoke_session action logged" || bad "no revoke_session action"
kill $SR $CH $MILD $OTHER 2>/dev/null

echo "== shutdown"
check "stop with right token" 0 $S stop --token $TOKEN
for i in $(seq 1 50); do kill -0 $AGENT 2>/dev/null || break; sleep 0.1; done
kill -0 $AGENT 2>/dev/null && bad "agent still running after stop" || ok "agent exited"
check "after stop: no residual exec allow-list" 0 inscope websvc /root/bin/svcd exec /root/bin/evil exfil - 127.0.0.1 9000 clean

echo "---- event log sample"
grep -E '"type":"(exec_allow|exec_allow_sync|entity|action)"' $LOG | head -n 20
echo "---- agent stderr"
tail -n 5 /tmp/agent.out
echo "SUMMARY pass=$PASS fail=$FAIL"
[ $FAIL -eq 0 ]
