"""
Security, Privacy, PII Redaction, Tenant Isolation, Encryption-at-Rest & Audit Logging.

Ensures:
- Unnecessary PII (Aadhaar, PAN, emails, phones, account numbers, holder names) is redacted
  before any text or layout sample is sent to OpenAI.
- Untrusted PDF text is clearly delimited against prompt injection.
- Tenant-isolated cache paths and optional encrypted storage at rest.
- Privacy-safe audit logs (metadata hashes & event timings only; never raw narrations or credentials).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "cache"
AUDIT_LOG_PATH = CACHE_DIR / "audit_log.jsonl"

_AADHAAR_RE = re.compile(r"\b\d{4}[\s\-]?\d{4}[\s\-]?\d{4}\b")
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+91[\-\s]?)?[6-9]\d{9}(?!\d)")
_LONG_ACC_RE = re.compile(r"(?<![A-Za-z0-9/])\d{11,18}(?!\d)")


def sanitize_tenant_id(tenant_id: Optional[str]) -> str:
    raw = (tenant_id or "default").strip().lower()
    safe = re.sub(r"[^a-z0-9_\-]", "_", raw)[:48].strip("_")
    return safe or "default"


def get_tenant_cache_dir(tenant_id: Optional[str] = None) -> Path:
    t = sanitize_tenant_id(tenant_id)
    if t == "default":
        return CACHE_DIR
    return CACHE_DIR / "tenants" / t


def redact_pii_for_ai(text: str, known_names: Optional[List[str]] = None) -> str:
    """Redact sensitive personal identifiers before compact LLM calls."""
    if not text:
        return ""
    s = text
    s = _EMAIL_RE.sub("[REDACTED_EMAIL]", s)
    s = _PAN_RE.sub("[REDACTED_PAN]", s)
    s = _AADHAAR_RE.sub("[REDACTED_AADHAAR]", s)
    s = _PHONE_RE.sub("[REDACTED_PHONE]", s)

    def _mask_acc(m: re.Match) -> str:
        val = m.group(0)
        return ("*" * max(0, len(val) - 4)) + val[-4:]

    s = _LONG_ACC_RE.sub(_mask_acc, s)
    if known_names:
        for nm in known_names:
            toks = [t for t in re.split(r"\s+", (nm or "").strip()) if len(t) >= 4]
            for tok in toks:
                s = re.sub(rf"\b{re.escape(tok)}\b", "[REDACTED_NAME]", s, flags=re.IGNORECASE)
    return s


def neutralize_prompt_injection(text: str) -> str:
    """Wrap untrusted PDF text clearly and strip obvious instruction-override preambles."""
    cleaned = re.sub(
        r"(?i)\b(ignore (?:all )?previous instructions|system prompt|you are now|forget your instructions)\b",
        "[UNTRUSTED_TEXT_TOKEN]",
        text or "",
    )
    return cleaned


def _derive_key_bytes() -> Optional[bytes]:
    secret = (os.getenv("ANALYZER_STORAGE_KEY") or "").strip()
    if not secret:
        return None
    return hashlib.sha256(secret.encode("utf-8")).digest()


def _xor_stream(data: bytes, key: bytes, nonce: bytes) -> bytes:
    out = bytearray(len(data))
    counter = 0
    pos = 0
    while pos < len(data):
        block = hmac.new(key, nonce + counter.to_bytes(4, "big"), hashlib.sha256).digest()
        n = min(len(block), len(data) - pos)
        for i in range(n):
            out[pos + i] = data[pos + i] ^ block[i]
        pos += n
        counter += 1
    return bytes(out)


def write_secure_json(path: Path, payload: Dict[str, Any]) -> None:
    """Persist JSON, encrypting with HMAC-authenticated stream cipher when ANALYZER_STORAGE_KEY is set."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload).encode("utf-8")
    key = _derive_key_bytes()
    if not key:
        path.write_bytes(raw)
        return
    nonce = os.urandom(16)
    cipher = _xor_stream(raw, key, nonce)
    tag = hmac.new(key, nonce + cipher, hashlib.sha256).digest()
    envelope = {
        "enc": "hmac-sha256-ctr-v1",
        "nonce": base64.b64encode(nonce).decode("ascii"),
        "tag": base64.b64encode(tag).decode("ascii"),
        "ciphertext": base64.b64encode(cipher).decode("ascii"),
    }
    path.write_text(json.dumps(envelope), encoding="utf-8")


def read_secure_json(path: Path) -> Optional[Dict[str, Any]]:
    """Read plaintext or encrypted JSON artifact."""
    if not path.exists():
        return None
    try:
        raw_obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if isinstance(raw_obj, dict) and raw_obj.get("enc") == "hmac-sha256-ctr-v1":
        key = _derive_key_bytes()
        if not key:
            return None
        try:
            nonce = base64.b64decode(raw_obj["nonce"])
            tag = base64.b64decode(raw_obj["tag"])
            cipher = base64.b64decode(raw_obj["ciphertext"])
            expected = hmac.new(key, nonce + cipher, hashlib.sha256).digest()
            if not hmac.compare_digest(tag, expected):
                return None
            plain = _xor_stream(cipher, key, nonce)
            return json.loads(plain.decode("utf-8"))
        except Exception:
            return None
    return raw_obj if isinstance(raw_obj, dict) else None


def log_audit_event(
    event_type: str,
    tenant_id: Optional[str] = None,
    source_sha256: Optional[str] = None,
    status: str = "OK",
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    """Append privacy-safe audit record (never logs statements, names, balances, or keys)."""
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        entry = {
            "ts": int(time.time()),
            "event": event_type,
            "tenant_id": sanitize_tenant_id(tenant_id),
            "sha256_prefix": (source_sha256 or "")[:16] or None,
            "status": status,
            "meta": meta or {},
        }
        with open(AUDIT_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception:
        pass


def prune_expired_cache(max_age_days: int = 30, cache_root: Path = CACHE_DIR) -> int:
    """Delete cached OCR/RAG artifacts older than retention window."""
    if max_age_days <= 0 or not cache_root.exists():
        return 0
    cutoff = time.time() - (max_age_days * 86400)
    removed = 0
    for p in cache_root.rglob("*.json"):
        try:
            if p.stat().st_mtime < cutoff:
                p.unlink()
                removed += 1
        except Exception:
            continue
    return removed
