"""Utilità comuni: pulizia JSON, mascheramento dei segreti, sicurezza dei percorsi."""
from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

# Token Kaggle (KGAT_...), chiavi tipo "sk-...", header Authorization: non devono MAI uscire dal
# processo, nemmeno dentro un log o un errore di un comando. Il server non legge ~/.kaggle: lo fa
# soltanto la CLI kaggle, che lancia lei.
_KEYED = re.compile(r"(?i)(authorization|api[_-]?key|access[_-]?token|password|secret)(\"?\s*[:=]\s*\"?)([^\s\"',;]{6,})")
_PLAIN = [
    re.compile(r"KGAT_[A-Za-z0-9]{8,}"),
    re.compile(r"(?i)\b(?:bearer|basic)\s+[A-Za-z0-9._~+/=\-]{8,}"),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
]
_SECRET_ENV = ("KAGGLE_KEY", "KAGGLE_API_TOKEN", "KAGGLE_USERNAME_TOKEN", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN",
               "GITHUB_TOKEN", "OPENAI_API_KEY", "ANTHROPIC_API_KEY")

# nomi di file che non si leggono né si elencano mai
DENY_NAMES = {"access_token", "kaggle.json", ".env", "id_rsa", "id_ed25519", ".netrc", "credentials", "credentials.json",
              "secrets.json", ".git-credentials"}
DENY_SUFFIXES = (".pem", ".key", ".pfx", ".p12", ".kdbx")


def scrub(text: str) -> str:
    """Rimuove da un testo i valori che somigliano a credenziali."""
    if not text:
        return text
    for name in _SECRET_ENV:
        v = os.environ.get(name)
        if v and len(v) >= 6:
            text = text.replace(v, "[segreto]")
    for p in _PLAIN:
        text = p.sub("[segreto]", text)
    return _KEYED.sub(lambda m: f"{m.group(1)}{m.group(2)}[segreto]", text)


def is_denied(path: Path | str) -> bool:
    p = Path(path)
    n = p.name.lower()
    return n in DENY_NAMES or n.endswith(DENY_SUFFIXES) or ".kaggle" in {x.lower() for x in p.parts}


def clean(o: Any, depth: int = 0) -> Any:
    """Rende un oggetto serializzabile in JSON stretto: NaN/inf -> None, tuple -> list, numpy -> python."""
    if depth > 40:
        return None
    if o is None or isinstance(o, (bool, str)):
        return o
    if isinstance(o, int):
        return o
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {str(k): clean(v, depth + 1) for k, v in o.items()}
    if isinstance(o, (list, tuple, set, frozenset)):
        return [clean(v, depth + 1) for v in o]
    if isinstance(o, Path):
        return str(o)
    item = getattr(o, "item", None)  # numpy scalar
    if callable(item):
        try:
            return clean(item(), depth + 1)
        except Exception:  # noqa: BLE001
            return None
    tolist = getattr(o, "tolist", None)
    if callable(tolist):
        try:
            return clean(tolist(), depth + 1)
        except Exception:  # noqa: BLE001
            return None
    return str(o)


def dumps(o: Any) -> bytes:
    return json.dumps(clean(o), separators=(",", ":"), allow_nan=False).encode("utf-8")


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_bytes(json.dumps(clean(obj), indent=1, allow_nan=False).encode("utf-8"))
    os.replace(tmp, path)


if os.name == "nt":  # pragma: no cover - verificato solo su Windows
    import ctypes
    import msvcrt
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                                 wintypes.DWORD, wintypes.HANDLE]
    _k32.CreateFileW.restype = wintypes.HANDLE
    _INVALID = ctypes.c_void_p(-1).value

    def open_shared(path: Path | str):
        """Apertura in lettura con FILE_SHARE_DELETE: chi scrive puo' ancora rinominare/cancellare il file
        (os.replace del manifest, rimozione di GPU_LOCK) mentre lo leggiamo. Senza, su Windows la nostra
        lettura potrebbe far fallire con PermissionError il processo che stiamo solo osservando."""
        h = _k32.CreateFileW(str(path), 0x80000000, 0x7, None, 3, 0x80, None)
        if h is None or h == _INVALID:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            fd = msvcrt.open_osfhandle(h, os.O_RDONLY | os.O_BINARY)
        except OSError:
            _k32.CloseHandle(h)
            raise
        return os.fdopen(fd, "rb")
else:
    def open_shared(path: Path | str):
        return open(path, "rb")


def read_bytes(path: Path | str, limit: int | None = None) -> bytes:
    with open_shared(path) as fh:
        return fh.read() if limit is None else fh.read(limit)


def read_text(path: Path | str, limit: int | None = None) -> str:
    return read_bytes(path, limit).decode("utf-8", errors="replace")


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(read_text(path))
    except (OSError, ValueError):
        return default


def mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def age_s(path: Path) -> float | None:
    m = mtime(path)
    return None if m is None else max(0.0, time.time() - m)


def is_inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except (ValueError, OSError):
        return False


def short_id(s: str) -> str:
    import hashlib

    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:10]
