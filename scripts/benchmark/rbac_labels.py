"""Deterministic access-level labels for the RBAC leakage benchmark.

Synthetic: levels come from a hash of doc_id, not from real sensitivity.
Split: 50% public, 30% internal, 20% confidential.
Swap this function out when real labelled documents are available.
"""

import hashlib

from app.core.models import AccessLevel


def assign_access_level(doc_id: str) -> AccessLevel:
    # sha256, not Python's hash(), which changes between runs.
    bucket = int(hashlib.sha256(doc_id.encode("utf-8")).hexdigest(), 16) % 100
    if bucket < 50:
        return AccessLevel.PUBLIC
    if bucket < 80:
        return AccessLevel.INTERNAL
    return AccessLevel.CONFIDENTIAL