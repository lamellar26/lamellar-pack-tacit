"""Zero-plaintext 12-gram shingle hash index (anti_copy_index.sqlite) for Gate T4."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import sqlite3
import struct
import unicodedata
from typing import Iterable

# Strip punctuation, symbols, whitespace, and markdown markers before shingling
_NORM_STRIP_RE = re.compile(r"[\s\W_]+", re.UNICODE)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    k TEXT PRIMARY KEY,
    v TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS shingles (
    h INTEGER PRIMARY KEY
) WITHOUT ROWID;
"""


def normalize_for_shingles(text: str) -> str:
    """Normalize text for overlap detection (NFC, lowercase, strip spaces & punctuation)."""
    s = unicodedata.normalize("NFC", text or "").lower()
    return _NORM_STRIP_RE.sub("", s)


def hash_shingle_int64(shingle: str) -> int:
    """Deterministic signed 64-bit integer hash (SQLite INTEGER) via BLAKE2b."""
    digest = hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest()
    return struct.unpack("<q", digest)[0]


def iter_shingle_hashes(text: str, *, gram_size: int = 12) -> list[tuple[int, int, str]]:
    """Return list of (hash_int64, norm_pos, norm_slice) for all n-grams in text."""
    norm = normalize_for_shingles(text)
    n = len(norm)
    if n < gram_size:
        return []
    out: list[tuple[int, int, str]] = []
    for i in range(0, n - gram_size + 1):
        sl = norm[i : i + gram_size]
        out.append((hash_shingle_int64(sl), i, sl))
    return out


class AntiCopyIndex:
    """SQLite shingle hash store containing ONLY irreversible 64-bit hashes (ZERO source prose)."""

    def __init__(self, db_path: str | Path, *, gram_size: int = 12) -> None:
        self.db_path = Path(db_path)
        self.gram_size = int(gram_size)

    def build_from_texts(self, texts: Iterable[str], *, corpus_ref: str = "") -> dict[str, int]:
        """Build or overwrite hash index from source corpus texts (plaintext is never stored)."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if self.db_path.exists():
            os.remove(self.db_path)
        conn = sqlite3.connect(str(self.db_path))
        try:
            conn.execute("PRAGMA journal_mode=OFF")
            conn.execute("PRAGMA synchronous=OFF")
            conn.executescript(SCHEMA_SQL)
            doc_count = 0
            total_chars = 0
            batch: list[tuple[int]] = []
            BATCH_SIZE = 50000
            for txt in texts:
                if not txt:
                    continue
                doc_count += 1
                norm = normalize_for_shingles(txt)
                total_chars += len(norm)
                if len(norm) < self.gram_size:
                    continue
                g = self.gram_size
                for i in range(0, len(norm) - g + 1):
                    batch.append((hash_shingle_int64(norm[i : i + g]),))
                    if len(batch) >= BATCH_SIZE:
                        conn.executemany("INSERT OR IGNORE INTO shingles(h) VALUES (?)", batch)
                        batch.clear()
            if batch:
                conn.executemany("INSERT OR IGNORE INTO shingles(h) VALUES (?)", batch)
                batch.clear()
            uniq_hashes = int(conn.execute("SELECT COUNT(*) FROM shingles").fetchone()[0])
            conn.executemany(
                "INSERT OR REPLACE INTO meta(k, v) VALUES (?, ?)",
                [
                    ("gram_size", str(self.gram_size)),
                    ("doc_count", str(doc_count)),
                    ("total_norm_chars", str(total_chars)),
                    ("unique_shingles", str(uniq_hashes)),
                    ("corpus_ref", corpus_ref),
                ],
            )
            conn.commit()
            return {
                "doc_count": doc_count,
                "total_norm_chars": total_chars,
                "unique_shingles": uniq_hashes,
                "gram_size": self.gram_size,
            }
        finally:
            conn.close()

    def stats(self) -> dict[str, str]:
        if not self.db_path.is_file():
            return {}
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        try:
            return {k: v for k, v in conn.execute("SELECT k, v FROM meta").fetchall()}
        finally:
            conn.close()

    def find_overlaps(
        self,
        candidate_text: str,
        *,
        max_hits: int = 5,
        exempt_texts: Iterable[str] | None = None,
    ) -> list[str]:
        """Return merged normalized overlap snippets matching >= gram_size chars in source corpus.

        `exempt_texts` (e.g. public-domain Scripture verses from the current fuel) are excluded so
        accurate direct quotation of the passage text never triggers a false-positive copy violation.
        """
        if not self.db_path.is_file():
            return []
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        try:
            row = conn.execute("SELECT v FROM meta WHERE k='gram_size'").fetchone()
            g = int(row[0]) if row else self.gram_size
            norm = normalize_for_shingles(candidate_text)
            if len(norm) < g:
                return []

            exempt_h: set[int] = set()
            for et in exempt_texts or []:
                en = normalize_for_shingles(et)
                if len(en) >= g:
                    for i in range(0, len(en) - g + 1):
                        exempt_h.add(hash_shingle_int64(en[i : i + g]))

            items = [(hash_shingle_int64(norm[i : i + g]), i) for i in range(0, len(norm) - g + 1)]
            uniq_h = list({h for h, _ in items if h not in exempt_h})
            if not uniq_h:
                return []
            matched_h: set[int] = set()
            CHUNK = 800
            for start in range(0, len(uniq_h), CHUNK):
                sub = uniq_h[start : start + CHUNK]
                q = f"SELECT h FROM shingles WHERE h IN ({','.join('?' * len(sub))})"
                for (hval,) in conn.execute(q, sub).fetchall():
                    matched_h.add(hval)
            if not matched_h:
                return []
            # Merge contiguous hit positions into human-readable spans
            hit_pos = sorted(pos for h, pos in items if h in matched_h)
            spans: list[tuple[int, int]] = []
            for p in hit_pos:
                if spans and p <= spans[-1][1]:
                    spans[-1] = (spans[-1][0], max(spans[-1][1], p + g))
                else:
                    spans.append((p, p + g))
            return [norm[a:b][:40] for a, b in spans[:max_hits]]
        finally:
            conn.close()
