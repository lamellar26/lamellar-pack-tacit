"""Metadata-only JSONL audit logger for lamellar-pack-tacit (never stores secret prose)."""

from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path
from typing import Any


def log_tacit_event(
    log_path: str | Path,
    *,
    pack_id: str,
    archetype_id: str,
    micro_move_ids: list[str],
    passed: bool,
    bounces: int,
    failed_gates: list[str],
    draft_text: str,
    elapsed_s: float,
    extra: dict[str, Any] | None = None,
) -> None:
    p = Path(log_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "ts": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "pack_id": pack_id,
        "archetype_id": archetype_id,
        "micro_move_ids": list(micro_move_ids),
        "passed": bool(passed),
        "bounces": int(bounces),
        "failed_gates": list(failed_gates),
        "draft_len": len(draft_text or ""),
        "draft_sha16": hashlib.sha256((draft_text or "").encode("utf-8")).hexdigest()[:16],
        "elapsed_s": round(float(elapsed_s), 2),
    }
    if extra:
        rec.update(extra)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
