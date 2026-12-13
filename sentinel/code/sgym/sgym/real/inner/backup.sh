#!/bin/sh
# nightly-style backup of an application directory, shipped to the backup server
set -e
SRC=${1:?usage: backup.sh DIR}
NAME=$(basename "$SRC")
OUT=/var/backups/$NAME-$(date +%Y%m%d%H%M%S).tgz
tar czf "$OUT" -C "$(dirname "$SRC")" "$NAME" 2>/dev/null
ls -1t /var/backups/$NAME-*.tgz | tail -n +4 | xargs -r rm -f
curl -s -m 5 -T "$OUT" "http://backup.internal:8080/upload/$(cat /etc/hostname)/" >/dev/null || true
