#!/bin/bash
# /usr/sbin/init: service manager of a gym sandbox (runs chrooted, already inside the traced cgroup).
# fd 10 is the "evil" cgroup.procs handed down by the launcher; only cron and the web app keep it.
read -r SERVICES < /etc/default/sgym-services
. <(tail -n +2 /etc/default/sgym-services)
hostname -F /etc/hostname 2>/dev/null
mkdir -p /run/sshd /var/log/nginx /var/lib/redis /tmp && chmod 1777 /tmp
pids=()
for s in $SERVICES; do
  case $s in
    sshd)
      ( exec 10>&-; exec /usr/sbin/sshd -D -e 2>>/var/log/auth.log ) & pids+=($!) ;;
    cron)
      ( SGYM_CRON_EVIL_FD=10 SGYM_CRON_MINUTE_MS=$SGYM_CRON_MINUTE_MS SGYM_CRON_EPOCH=$SGYM_CRON_EPOCH exec /usr/sbin/cron ) & pids+=($!) ;;
    redis)
      ( exec 10>&-; exec setpriv --reuid=redis --regid=redis --init-groups /usr/bin/redis-server --bind 127.0.0.1 --port 6379 --dir /var/lib/redis --save "" --appendonly no --daemonize no --loglevel warning ) & pids+=($!) ;;
    app)
      if [[ " $SERVICES " == *" nginx "* ]]; then L=127.0.0.1:8000; else L=$IP:8000; fi
      ( cd /srv/$APP && SGYM_APP_TAG=$SGYM_APP_TAG exec setpriv --reuid=www-data --regid=www-data --init-groups /usr/bin/python3 /srv/$APP/app.py --listen $L --root /srv/$APP ) & pids+=($!) ;;
    nginx)
      ( exec 10>&-; exec /usr/sbin/nginx -g 'daemon off;' ) & pids+=($!) ;;
    monitor)
      ( exec 10>&-; exec /usr/local/bin/monitor-agent ) & pids+=($!) ;;
  esac
done
unset SGYM_APP_TAG SGYM_CRON_MINUTE_MS SGYM_CRON_EPOCH
exec 10>&-
trap 'kill -TERM "${pids[@]}" 2>/dev/null; wait; exit 0' TERM INT
wait
