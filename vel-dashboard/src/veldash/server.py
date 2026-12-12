"""Server HTTP: solo GET, solo loopback (di default), nessuna scrittura sulle sorgenti."""
from __future__ import annotations

import gzip
import mimetypes
import re
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .app import App
from .config import Settings

STATIC = Path(__file__).parent / "static"
CSP = ("default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; script-src 'self'; "
       "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
HOST_RE = re.compile(r"^(localhost|127\.\d+\.\d+\.\d+|\[::1\])(:\d+)?$", re.I)


def make_handler(app: App, s: Settings):
    class Handler(BaseHTTPRequestHandler):
        server_version = "veldash"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:  # silenzioso: la dashboard non e' un access log
            pass

        def _send(self, status: int, ctype: str, body: bytes, cache: str = "no-store") -> None:
            enc = self.headers.get("Accept-Encoding", "")
            headers = {}
            if len(body) > 2048 and "gzip" in enc and (ctype.startswith(("application/json", "text/", "application/javascript"))):
                body = gzip.compress(body, 5)
                headers["Content-Encoding"] = "gzip"
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", CSP)
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Vary", "Accept-Encoding")
            for k, v in headers.items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _deny(self, status: int, msg: str) -> None:
            self._send(status, "text/plain; charset=utf-8", msg.encode())

        def do_HEAD(self) -> None:  # noqa: N802
            self.do_GET()

        def do_GET(self) -> None:  # noqa: N802
            host = self.headers.get("Host", "")
            if not s.allow_remote and not HOST_RE.match(host):  # difesa da DNS rebinding
                return self._deny(403, "Host non consentito")
            path = self.path
            try:
                if path.startswith("/api/"):
                    status, ctype, body = app.handle(path)
                    if isinstance(body, Path):
                        data = body.read_bytes()
                        return self._send(status, ctype, data, cache="private, max-age=30")
                    return self._send(status, ctype, body)
                name = path.split("?", 1)[0]
                if name in ("/", "/index.html"):
                    name = "/index.html"
                f = (STATIC / name.lstrip("/")).resolve()
                if STATIC.resolve() not in f.parents or not f.is_file():
                    return self._deny(404, "non trovato")
                ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
                if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
                    ctype += "; charset=utf-8"
                self._send(200, ctype, f.read_bytes())
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:  # noqa: BLE001
                try:
                    self._deny(500, f"errore interno: {type(e).__name__}")
                except OSError:
                    pass

        def _method_not_allowed(self) -> None:
            self.send_response(405)
            self.send_header("Allow", "GET, HEAD")
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_POST = do_PUT = do_DELETE = do_PATCH = _method_not_allowed  # noqa: N815

    return Handler


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64

    def server_bind(self) -> None:
        if self.address_family == socket.AF_INET6:
            self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        super().server_bind()


def serve(app: App, s: Settings) -> Server:
    return Server((s.host, s.port), make_handler(app, s))
