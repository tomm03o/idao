#!/usr/bin/env python3
"""Independent check of Sentinel's DPoP proofs with jwcrypto (a separate JOSE
implementation): signature, header, claims and the RFC 7638 thumbprint.

Usage: sentinel cred selftest --policy P | python3 -I tests/cred/interop.py
"""
import json, sys
from jwcrypto import jwk, jws

out = json.load(sys.stdin)
token = out["dpop"]
header = json.loads(jws.base64url_decode(token.split(".")[0]))
assert header["typ"] == "dpop+jwt" and header["alg"] == "ES256", header
key = jwk.JWK(**header["jwk"])
assert not key.has_private, "proof header leaks a private key"
sig = jws.JWS()
sig.deserialize(token)
sig.verify(key)  # raises on a bad signature
claims = json.loads(sig.payload)
for c in ("jti", "htm", "htu", "iat"):
    assert c in claims, c
thumb = key.thumbprint()  # RFC 7638, SHA-256, base64url
assert thumb == out["jkt"], (thumb, out["jkt"])
print(json.dumps({"interop": "ok", "backend": out["backend"], "jkt": thumb, "htu": claims["htu"]}))
