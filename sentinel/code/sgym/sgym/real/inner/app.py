#!/usr/bin/env python3
"""Line-of-business web application that runs inside every gym sandbox.

A small but real service: SQLite-backed catalogue and users, login with
password hashes, uploads, an export endpoint that shells out to tar, a Redis
cache, an outbound call to a partner API, and a diagnostics endpoint with a
command-injection vulnerability (``/admin/diag?host=``) that attack scenarios
use as an initial-access vector.

Ground truth: when a request carries ``X-Request-Tag`` equal to the episode tag
(known only to the gym operator), any subprocess it starts writes its own pid to
the inherited fd 10 (the "evil" cgroup.procs) before exec. That is a write to a
regular file, which the tracer does not record, so the label leaves no trace in
the syscall stream the model sees.
"""
import argparse
import hashlib
import json
import os
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TAG = os.environ.pop("SGYM_APP_TAG", "")
EVIL_FD = 10
LOCK = threading.Lock()


def _evil_preexec():
    try:
        os.write(EVIL_FD, f"{os.getpid()}\n".encode())
    except OSError:
        pass


def _plain_preexec():
    pass


class App(BaseHTTPRequestHandler):
    server_version = "nginx"
    sys_version = ""
    root = "."

    def log_message(self, fmt, *args):
        line = "%s %s %s\n" % (time.strftime("%Y-%m-%dT%H:%M:%S"), self.address_string(), fmt % args)
        with LOCK:
            with open("/var/log/app/app.log", "a") as f:
                f.write(line)

    # helpers ---------------------------------------------------------------
    def _db(self):
        return sqlite3.connect(os.path.join(self.root, "data.db"), timeout=5)

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _preexec(self):
        return _evil_preexec if TAG and self.headers.get("X-Request-Tag") == TAG else _plain_preexec

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    # routes ----------------------------------------------------------------
    def do_GET(self):
        u = urllib.parse.urlsplit(self.path)
        q = urllib.parse.parse_qs(u.query)
        if u.path == "/":
            return self._send(200, "<html><body><h1>Welcome</h1></body></html>", "text/html")
        if u.path == "/health":
            return self._send(200, {"ok": True})
        if u.path == "/api/items":
            lim = int(q.get("limit", ["20"])[0])
            with self._db() as c:
                rows = c.execute("select id,name,price,stock from items order by id limit ?", (lim,)).fetchall()
            return self._send(200, rows)
        if u.path.startswith("/api/user/"):
            try:
                uid = int(u.path.rsplit("/", 1)[1])
            except ValueError:
                return self._send(400, {"error": "bad id"})
            with self._db() as c:
                r = c.execute("select id,email from users where id=?", (uid,)).fetchone()
            return self._send(200 if r else 404, r or {"error": "not found"})
        if u.path == "/export":
            out = subprocess.run(["tar", "czf", "-", "-C", os.path.join(self.root, "uploads"), "."],
                                 capture_output=True, preexec_fn=self._preexec(), timeout=30)
            return self._send(200, out.stdout, "application/gzip")
        if u.path == "/admin/diag":
            host = q.get("host", ["127.0.0.1"])[0]
            # VULNERABLE: host is interpolated into a shell command line
            cmd = f"nc -z -w 1 {host} 80 && echo up || echo down"
            out = subprocess.run(["/bin/sh", "-c", cmd], capture_output=True, preexec_fn=self._preexec(), timeout=120)
            return self._send(200, out.stdout + out.stderr, "text/plain")
        if u.path == "/api/partner":
            try:
                s = socket.create_connection(("api.partner.example", 80), timeout=2)
                s.sendall(b"GET /v2/rates HTTP/1.1\r\nHost: api.partner.example\r\nConnection: close\r\n\r\n")
                data = s.recv(4096)
                s.close()
            except OSError as e:
                return self._send(502, {"error": str(e)})
            return self._send(200, data, "text/plain")
        if u.path == "/api/cache":
            key = q.get("k", ["hits"])[0]
            try:
                s = socket.create_connection(("127.0.0.1", 6379), timeout=1)
                s.sendall(f"*2\r\n$4\r\nINCR\r\n${len(key)}\r\n{key}\r\n".encode())
                v = s.recv(64)
                s.close()
            except OSError:
                v = b"-ERR no cache"
            return self._send(200, v, "text/plain")
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        u = urllib.parse.urlsplit(self.path)
        body = self._body()
        if u.path == "/api/login":
            try:
                d = json.loads(body or b"{}")
            except ValueError:
                return self._send(400, {"error": "bad json"})
            h = hashlib.sha256(str(d.get("password", "")).encode()).hexdigest()
            with self._db() as c:
                r = c.execute("select id from users where email=? and pwhash=?", (d.get("email"), h)).fetchone()
            return self._send(200 if r else 401, {"ok": bool(r)})
        if u.path == "/upload":
            name = os.path.basename(urllib.parse.parse_qs(u.query).get("name", ["file.bin"])[0]) or "file.bin"
            with open(os.path.join(self.root, "uploads", name), "wb") as f:
                f.write(body)
            return self._send(201, {"stored": name, "bytes": len(body)})
        if u.path == "/api/order":
            with self._db() as c:
                c.execute("update items set stock = max(stock - 1, 0) where id = (abs(random()) % 20) + 1")
            return self._send(200, {"ok": True})
        return self._send(404, {"error": "not found"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen", default="127.0.0.1:8000")
    ap.add_argument("--root", default=".")
    a = ap.parse_args()
    host, port = a.listen.rsplit(":", 1)
    App.root = a.root
    srv = ThreadingHTTPServer((host, int(port)), App)
    srv.daemon_threads = True
    srv.serve_forever()


if __name__ == "__main__":
    sys.exit(main())
