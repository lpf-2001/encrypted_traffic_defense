from __future__ import annotations

import hashlib

from Crypto.Cipher import AES


DEFAULT_KEY = hashlib.sha256(b"lpf-encrypted-traffic-lab-fixed-key").digest()


def derive_nonce(source_name: str, packet_index: int) -> bytes:
    digest = hashlib.sha256(f"{source_name}:{packet_index}".encode("utf-8")).digest()
    return digest[:8]


def encrypt_payload(payload: bytes, source_name: str, packet_index: int, key: bytes = DEFAULT_KEY) -> bytes:
    nonce = derive_nonce(source_name, packet_index)
    cipher = AES.new(key, AES.MODE_CTR, nonce=nonce)
    return cipher.encrypt(payload)
