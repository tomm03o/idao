#!/bin/sh
# Host-bound credential broker, end to end. Runs INSIDE the VM as root:
#   SNT_VM_TPM=<swtpm ctrl socket> tests/e2e/run.sh <vmlinuz> tests/e2e/cred.sh
# Uses the VM's TPM (/dev/tpmrm0) when present, the soft backend otherwise.
set -u
PASS=0
FAIL=0
LOG=/tmp/events.jsonl
A=/usr/bin/snt-attack
S=/usr/bin/sentinel
mkdir -p /root/bin /run/sentinel-state /var/lib/sentinel-keys

ok()   { PASS=$((PASS+1)); echo "PASS  $1"; }
bad()  { FAIL=$((FAIL+1)); echo "FAIL  $1"; [ -f /tmp/out ] && sed 's/^/      | /' /tmp/out; }
check() {
  name=$1; want=$2; shift 2
  "$@" >/tmp/out 2>&1; rc=$?
  if [ "$rc" -eq "$want" ]; then ok "$name"; else bad "$name (rc=$rc, want $want)"; fi
}
listener() { ( while true; do nc -l -p "$1" >/dev/null 2>&1; done ) & }

if [ -c /dev/tpmrm0 ]; then BACKEND=tpm; else BACKEND=soft; fi
echo "backend: $BACKEND"
cp $S /root/bin/app      # the client program allowed to obtain proofs
cp $S /root/bin/other    # any other program on the host
listener 9000

TOKEN=test-token
HASH=$(printf %s "$TOKEN" | sha256sum | cut -d' ' -f1)
cat > /root/policy.toml <<EOF
[agent]
tick_ms = 100
state_dir = "/run/sentinel-state"
event_log = "$LOG"
shutdown_token_sha256 = "$HASH"

[enforce]
rules = ["egress", "fileless", "self_protect", "revoke"]

[secrets]
paths = ["/var/lib/sentinel-keys"]

[[badge]]
path = "/usr/bin/sentinel"
flags = ["admin"]

[entity]
enabled = true
alpha = 0.0001
divert_alpha = 0.01

[cred]
enabled = true
backend = "$BACKEND"
tcti = "device:/dev/tpmrm0"
key_path = "/var/lib/sentinel-keys/cred.key"
max_per_minute = 30

[[cred.client]]
exe = "/root/bin/app"
htu_prefixes = ["https://api.example.com/v1/"]
methods = ["GET", "POST"]
EOF

check "selftest signs and verifies with the $BACKEND backend" 0 $S cred selftest --policy /root/policy.toml
JKT=$($S cred pubkey --policy /root/policy.toml | grep '"jkt"' | cut -d'"' -f4)
[ -n "$JKT" ] && ok "public key thumbprint $JKT" || bad "no thumbprint"

$S run --policy /root/policy.toml >/tmp/agent.out 2>&1 &
AGENT=$!
for i in $(seq 1 100); do grep -q '"started"' $LOG 2>/dev/null && break; sleep 0.1; done
grep -q '"started"' $LOG && ok "agent started" || { bad "agent did not start"; cat /tmp/agent.out; echo "SUMMARY pass=$PASS fail=$FAIL"; exit 1; }
grep -q "\"type\":\"cred_broker\"" $LOG && grep -q "\"jkt\":\"$JKT\"" $LOG && ok "broker up with the same key" || bad "broker key differs or broker missing"

echo "== issuing"
/root/bin/app cred proof --htm POST --htu https://api.example.com/v1/items --access-token tok-1 >/tmp/proof 2>/tmp/out
[ -s /tmp/proof ] && ok "configured client obtains a proof" || bad "client got no proof"
check "proof verifies against the host key and the token" 0 $S cred verify --jwt "$(cat /tmp/proof)" --htm POST --url "https://api.example.com/v1/items?page=2" --jkt "$JKT" --access-token tok-1
check "stolen proof with another token is refused"   1 $S cred verify --jwt "$(cat /tmp/proof)" --htm POST --url https://api.example.com/v1/items --jkt "$JKT" --access-token stolen
check "proof replayed to another URL is refused"     1 $S cred verify --jwt "$(cat /tmp/proof)" --htm POST --url https://api.example.com/v1/admin --jkt "$JKT" --access-token tok-1

echo "== refusals"
check "an unlisted program is refused"               1 /root/bin/other cred proof --htm GET --htu https://api.example.com/v1/items
check "a URL outside the client's prefixes is refused" 1 /root/bin/app cred proof --htm GET --htu https://attacker.example.net/v1/
check "a method outside the client's list is refused"  1 /root/bin/app cred proof --htm DELETE --htu https://api.example.com/v1/items
grep -q '"type":"cred_refused".*"reason":"caller is not a configured cred client"' $LOG || grep -q '"reason":"caller is not a configured cred client"' $LOG && ok "refusal logged with reason" || bad "refusal not logged"

echo "== a revoked session loses the host's credentials"
/root/bin/app cred proof --htm GET --htu https://api.example.com/v1/me --hold-ms 2500 >/tmp/held 2>/tmp/held.err &
HELD=$!
sleep 0.5
awk -v t=$HELD 'BEGIN { for (k = 0; k < 14; k++) printf "{\"entity\":\"sess-x\",\"p\":0.0001,\"tgid\":%d}\n", t }' | $S score >/dev/null 2>&1
sleep 0.5
$S taint $HELD >/tmp/out 2>&1; grep -q revoked /tmp/out && ok "client process revoked by the entity alarm" || bad "client not revoked"
wait $HELD; rc=$?
cp /tmp/held.err /tmp/out
[ $rc -ne 0 ] && grep -q "caller is revoked" /tmp/held.err && ok "revoked client refused at request time" || bad "revoked client got a proof (rc=$rc)"

echo "== rate limit"
n=0
t0=$(date +%s)
for i in $(seq 1 40); do /root/bin/app cred proof --htm GET --htu https://api.example.com/v1/r >/dev/null 2>&1 && n=$((n+1)); done
el=$(( $(date +%s) - t0 + 1 ))
# bucket of 30 refilling at 0.5/s; 4 proofs were already issued above
cap=$(( 30 + el / 2 + 1 ))
[ $n -lt 40 ] && [ $n -le $cap ] && ok "rate limit holds ($n of 40 issued in ${el}s, cap $cap)" || bad "rate limit ($n of 40 issued in ${el}s, cap $cap)"

if [ "$BACKEND" = soft ]; then
  echo "== the software key is guarded by taint"
  check "root tool reading the key cannot reach the network" 10 $A exfil /var/lib/sentinel-keys/cred.key 127.0.0.1 9000 direct
fi

echo "== shutdown"
check "stop" 0 $S stop --token $TOKEN
for i in $(seq 1 50); do kill -0 $AGENT 2>/dev/null || break; sleep 0.1; done
kill -0 $AGENT 2>/dev/null && bad "agent still running" || ok "agent exited"
[ "$BACKEND" = tpm ] && { $S cred pubkey --policy /root/policy.toml | grep -q "$JKT" && ok "TPM re-derives the same key after restart" || bad "TPM key changed"; }
echo "---- log sample"
grep -E '"type":"(cred_broker|cred_proof|cred_refused)"' $LOG | head -n 8
echo "SUMMARY pass=$PASS fail=$FAIL"
[ $FAIL -eq 0 ]
