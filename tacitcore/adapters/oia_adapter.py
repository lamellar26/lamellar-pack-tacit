"""Native N-Language Bibleome v10 OIA FuelAdapter (ZERO hardcoded single-language regexes/phrases)."""

from __future__ import annotations

import json
import re
from typing import Any

from .base import FuelAdapter


class OiaFuelAdapter(FuelAdapter):
    """Connects Bibleome v10 OIA JSON (any language) + Stage 1.3a/1.3b audits to lamellar-pack-tacit."""

    adapter_id = "oia_v10"

    def extract_features(self, fuel: dict[str, Any]) -> dict[str, Any]:
        oia = fuel.get("oia") or {}
        d_audit = fuel.get("divine_audit") or {}
        h_audit = fuel.get("human_audit") or {}
        meta = oia.get("meta") or {}

        divine_bucket = str(d_audit.get("bucket") or "sovereign_wisdom")
        human_bucket = str(h_audit.get("bucket") or "structural_or_non_emotional")
        divine_signal = bool(d_audit.get("has_love_signal"))
        human_signal = bool(h_audit.get("has_human_signal"))

        tensions = oia.get("tensions") or []
        glossary = oia.get("glossary") or []
        mesh = fuel.get("mesh_facts") or {}

        return {
            "divine_bucket": divine_bucket,
            "divine_signal": divine_signal,
            "human_bucket": human_bucket,
            "human_signal": human_signal,
            "genre": str(meta.get("genre") or "narrative"),
            "has_tensions": len(tensions) >= 1,
            "has_historical_or_orig_term": bool(glossary or mesh),
            "has_named_entity_contrast": bool(glossary or (oia.get("observations") and len(oia["observations"]) >= 3)),
            "has_applications": bool(oia.get("applications")),
            "has_insight": bool(isinstance(oia.get("insight"), dict) and oia["insight"].get("body")),
        }

    def format_fuel_for_prompt(self, fuel: dict[str, Any]) -> str:
        ref = str(fuel.get("ref") or f"pid={fuel.get('passage_id', '')}")
        verses = fuel.get("verses") or []
        oia = fuel.get("oia") or {}
        d_audit = fuel.get("divine_audit") or {}
        h_audit = fuel.get("human_audit") or {}

        v_lines = "\n".join(f"- v{v['v']}: {v.get('text', '')}" for v in verses if isinstance(v, dict))
        compact_oia = {
            "meta": oia.get("meta") or {},
            "observations": [x.get("point") for x in (oia.get("observations") or [])[:5] if isinstance(x, dict)],
            "theses": [x.get("claim") for x in (oia.get("theses") or [])[:4] if isinstance(x, dict)],
            "tensions": [
                {"issue": t.get("issue"), "readings": [p.get("reading") for p in (t.get("positions") or [])[:2]]}
                for t in (oia.get("tensions") or [])[:2]
                if isinstance(t, dict)
            ],
            "insight": oia.get("insight") or {},
            "applications": [
                {"for_whom": a.get("for_whom"), "principle": a.get("principle"), "question": a.get("question")}
                for a in (oia.get("applications") or [])[:3]
                if isinstance(a, dict)
            ],
            "glossary": (oia.get("glossary") or [])[:6],
        }

        locks: list[str] = []
        if d_audit.get("has_love_signal"):
            locks.append(
                f"- Stage 1.3a Divine Character Audit (`{d_audit.get('bucket')}`): {d_audit.get('heart_summary', '')}"
                + (f" | Complementary peer cue: {d_audit.get('peer_note')}" if d_audit.get("peer_note") else "")
            )
        else:
            locks.append(
                f"- Stage 1.3a ANTI-EISEGESIS LOCK (`{d_audit.get('bucket', 'sovereign_wisdom')}`): "
                "No explicit divine-love claim was verified in this passage. NEVER force sentimental 'God loves you' clichés!"
            )
        if h_audit.get("has_human_signal"):
            locks.append(
                f"- Stage 1.3b Human Struggle Audit (`{h_audit.get('bucket')}`): {h_audit.get('inner_struggle_summary', '')}"
                + (f" | Complementary peer cue: {h_audit.get('peer_note')}" if h_audit.get("peer_note") else "")
            )
        else:
            locks.append(
                "- Stage 1.3b ANTI-PSYCHOLOGIZING LOCK (`structural_or_non_emotional`): "
                "No inner-emotion narrative in this passage. NEVER fabricate hidden trauma or psychological drama!"
            )

        return (
            f"## Sole Grounded Fuel (Bibleome v10 OIA · {ref})\n"
            f"### Passage Verses\n{v_lines}\n\n"
            "### Dual-Axis Audit Locks (MUST obey strictly)\n"
            + "\n".join(locks)
            + "\n\n### Verified OIA Findings\n"
            + json.dumps(compact_oia, ensure_ascii=False)
        )

    def exempt_anticopy_texts(self, fuel: dict[str, Any]) -> list[str]:
        verses = [str(v.get("text") or "").strip() for v in (fuel.get("verses") or []) if isinstance(v, dict)]
        verses = [v for v in verses if v]
        if len(verses) >= 2:
            verses.append("".join(verses))
        return verses

    def check_grounding(
        self,
        draft_obj: dict[str, Any],
        assembled_text: str,
        fuel: dict[str, Any],
        *,
        route: dict[str, Any] | None = None,
        locale: dict[str, Any] | None = None,
    ) -> list[str]:
        errs: list[str] = []
        d_audit = fuel.get("divine_audit") or {}
        h_audit = fuel.get("human_audit") or {}
        ref = str(fuel.get("ref") or "")
        guards = (locale or {}).get("grounding_guards") or {}
        low = assembled_text.lower()

        # 1. Locale-driven Anti-Eisegesis Lock (Stage 1.3a non-love buckets)
        if not d_audit.get("has_love_signal"):
            for pat in guards.get("forced_love_patterns") or []:
                p = str(pat or "").strip()
                if p and (p in assembled_text or p.lower() in low):
                    errs.append(f"violates Stage 1.3a anti-eisegesis lock ({d_audit.get('bucket')}): {p!r}")

        # 2. Locale-driven Anti-Psychologizing Lock (Stage 1.3b structural/non-emotional)
        if not h_audit.get("has_human_signal"):
            for pat in guards.get("forced_trauma_patterns") or []:
                p = str(pat or "").strip()
                if p and (p in assembled_text or p.lower() in low):
                    errs.append(f"violates Stage 1.3b anti-psychologizing lock: {p!r}")

        # 3. Locale-driven out-of-passage Scripture reference check (gracefully skipped if locale has no regex)
        ref_rx = guards.get("verse_ref_regex")
        if ref_rx:
            fuel_blob = json.dumps(fuel, ensure_ascii=False)
            cur_ch = str(fuel.get("chapter") or "")
            for m in re.finditer(ref_rx, assembled_text):
                cite = m.group(0)
                gd = m.groups()
                ch_no = gd[1] if len(gd) >= 2 else ""
                v_no = gd[2] if len(gd) >= 3 else ""
                bk_tok = gd[0] if gd else ""
                if (
                    cite in fuel_blob
                    or (ch_no and v_no and f"{ch_no}:{v_no}" in fuel_blob)
                    or (cur_ch and ch_no == cur_ch and bk_tok and bk_tok.lower() in ref.lower())
                ):
                    continue
                errs.append(f"unauthorized out-of-passage Scripture citation {cite!r} (only cite verses present in Fuel)")

        # 4. Open reflection question check (universal across all N languages)
        qmarks = guards.get("question_marks") or ["?", "？", "¿"]
        if "reflective_prayer" in draft_obj and not any(q in assembled_text for q in qmarks):
            errs.append("reflective_prayer slot is missing an open reflection question mark (? / ？)")

        return errs
