"""Deterministic N-Language 3-tier router: selects 1 Macro Archetype + 2-3 Micro-Moves."""

from __future__ import annotations

from typing import Any

from .schema import TacitPack


def _match_when(when: dict[str, Any] | None, features: dict[str, Any]) -> bool:
    if not when:
        return True
    for k, expected in when.items():
        if k.endswith("_in"):
            fkey = k[:-3]
            val = features.get(fkey)
            if not isinstance(expected, (list, tuple, set)) or val not in expected:
                return False
        elif k.endswith("_not_in"):
            fkey = k[:-7]
            val = features.get(fkey)
            if isinstance(expected, (list, tuple, set)) and val in expected:
                return False
        elif k.endswith("_gte"):
            fkey = k[:-4]
            val = features.get(fkey)
            if val is None or float(val) < float(expected):
                return False
        elif k.endswith("_lte"):
            fkey = k[:-4]
            val = features.get(fkey)
            if val is None or float(val) > float(expected):
                return False
        else:
            if features.get(k) != expected:
                return False
    return True


def scale_length_bounds(raw_bounds: list[int | float] | None, locale: dict[str, Any], *, is_base_words: bool) -> tuple[int, int] | None:
    """Convert language-agnostic `base_words` bounds to target locale's metric using `length_scale`."""
    if not (isinstance(raw_bounds, list) and len(raw_bounds) == 2):
        return None
    scale = float(locale.get("length_scale", 1.0)) if is_base_words else 1.0
    return int(round(raw_bounds[0] * scale)), int(round(raw_bounds[1] * scale))


def route_fuel(pack: TacitPack, features: dict[str, Any]) -> dict[str, Any]:
    """Deterministically route fuel features to 1 Macro Archetype + up to `max_micro_moves` Micro-Moves."""
    rr = pack.routing_rules or {}
    rules = sorted(
        [r for r in (rr.get("rules") or []) if isinstance(r, dict)],
        key=lambda r: int(r.get("priority", 0)),
        reverse=True,
    )
    matched_rule: dict[str, Any] | None = None
    for rule in rules:
        if _match_when(rule.get("when"), features):
            matched_rule = rule
            break

    arch_id = str(
        (matched_rule or {}).get("select")
        or rr.get("default_archetype")
        or (pack.archetypes[0]["id"] if pack.archetypes else "")
    )
    archetype = pack.archetypes_by_id[arch_id]
    max_moves = int(rr.get("max_micro_moves", 3))

    selected_moves: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    preferred = list((matched_rule or {}).get("preferred_moves") or [])

    for mid in preferred:
        if len(selected_moves) >= max_moves:
            break
        m = pack.micro_moves_by_id.get(mid)
        if m and mid not in seen_ids and _match_when(m.get("when"), features):
            selected_moves.append(m)
            seen_ids.add(mid)

    slot_ids = {str(s.get("id")) for s in (archetype.get("slots") or []) if isinstance(s, dict)}
    candidates = [
        m for m in pack.micro_moves
        if isinstance(m, dict)
        and str(m.get("id")) not in seen_ids
        and _match_when(m.get("when"), features)
        and (not m.get("target_slot") or str(m.get("target_slot")) in slot_ids)
    ]
    candidates.sort(key=lambda m: len(m.get("when") or {}), reverse=True)
    for m in candidates:
        if len(selected_moves) >= max_moves:
            break
        selected_moves.append(m)
        seen_ids.add(str(m["id"]))

    return {
        "rule_id": str((matched_rule or {}).get("id") or "default"),
        "archetype": archetype,
        "archetype_id": arch_id,
        "micro_moves": selected_moves,
        "micro_move_ids": [str(m["id"]) for m in selected_moves],
        "inject_directives": list((matched_rule or {}).get("inject_directives") or []),
    }


def render_tacit_prompt_block(pack: TacitPack, route: dict[str, Any], *, lang: str | None = None) -> str:
    """Render a compact, language-agnostic English meta-instruction block targeting any locale `lang`."""
    arch = route["archetype"]
    moves = route["micro_moves"]
    directives = route["inject_directives"]
    loc = pack.get_locale(lang)
    eff_lang = loc["lang"]
    display = loc.get("display_name") or eff_lang
    metric = loc.get("length_metric", "words")
    unit_lbl = "words" if metric == "words" else "characters"

    use_bw = arch.get("base_words") is not None
    tb = scale_length_bounds(arch.get("base_words") if use_bw else arch.get("total_chars"), loc, is_base_words=use_bw) or (300, 520)

    lines = [
        f"## Tacit Craft Specification (Pack: `{pack.pack_id}` | Archetype: `{arch['name']}` [`{arch['id']}`])",
        f"- **Target Output Language**: **{display} (`{eff_lang}`)** — write ALL reader-facing prose naturally and idiomatically in {display}.",
        "- **IRON LAW — TEXTUAL PRIMACY (Content Sovereignty)**: The Fuel (passage text + OIA study) is the SOLE source of theological claims, motives, plot events, and emotional posture. This tacit pack governs ONLY rhetorical craft, pacing, and closing cadence — NEVER import foreign doctrine, unstated motives, invented failures, or forced happy endings absent from the Fuel. Follow the passage's own movement honestly.",
        f"- **Archetype Role (Structural Container Only)**: {arch.get('description', '')}",
        f"- **Total Length Target**: {tb[0]}–{tb[1]} {unit_lbl} (output a single JSON object keyed strictly by the slot IDs below).",
        "",
        "### 1. Macro Archetype Skeleton (Required Slots — Fill Strictly With This Passage's Own Content)",
    ]
    for s in arch.get("slots") or []:
        req = "required" if s.get("required", True) else "optional"
        s_bw = s.get("base_words") is not None
        sb = scale_length_bounds(s.get("base_words") if s_bw else s.get("chars"), loc, is_base_words=s_bw)
        rng = f" ({sb[0]}–{sb[1]} {unit_lbl})" if sb else ""
        lines.append(f"- `{s['id']}` [{s['label']} · {req}{rng}]: {s['purpose']}")

    if moves:
        lines.append("")
        lines.append("### 2. Optional Micro-Moves (Apply ONLY where organic to the Fuel — SKIP any move that does not naturally fit)")
        lines.append("- **Skip-If-Unfit Rule**: Never invent events, failures, motives, or cross-book claims to force a move; skip any move below that does not arise naturally from this exact passage.")
        for m in moves:
            slot_hint = f" -> `{m['target_slot']}`" if m.get("target_slot") else ""
            ap = f" (Avoid: {m['anti_pattern']})" if m.get("anti_pattern") else ""
            lines.append(f"- `{m['id']}`{slot_hint}: {m['instruction']}{ap}")

    if directives:
        lines.append("")
        lines.append("### 3. Routing Directives")
        for d in directives:
            lines.append(f"- {d}")

    forbidden = list(arch.get("forbidden_moves") or [])
    cliches = list(loc.get("ai_cliche_blacklist") or [])
    meta_leaks = list(loc.get("meta_leak_blacklist") or [])
    const_pats: list[str] = []
    for co in loc.get("constitutional_overrides") or []:
        if isinstance(co, dict):
            for key in ("patterns", "banned_phrases"):
                if isinstance(co.get(key), list):
                    const_pats.extend(str(p) for p in co[key])

    lines.append("")
    lines.append(f"### 4. Seamless Craft, Locale Guardrails (`{eff_lang}`) & Constitutional Locks")
    lines.append("- **Seamless Prose Law**: Readers must experience warm, natural, lucid prose in the target language. NEVER echo meta-instructions, rule wording, or bare discourse cue labels (e.g. `轉折。`, `Pivot.`, `觀察：`, `應用：`) inside reader-facing prose, and NEVER stitch bare verse quotes without thoughtful prose weaving.")
    lines.append("- **Direct Passage Quotation**: You may accurately quote public-domain Scripture / source phrases provided in the Fuel (exempt from anti-copy checks), woven smoothly into your own clear prose.")
    if forbidden:
        for fm in forbidden:
            lines.append(f"- {fm}")
    if cliches:
        lines.append(f"- FORBIDDEN AI clichés in `{eff_lang}`: {', '.join(cliches[:20])}")
    if meta_leaks:
        lines.append(f"- FORBIDDEN meta-instruction leak phrases: {', '.join(meta_leaks[:12])}")
    if const_pats:
        lines.append(f"- CONSTITUTIONAL BANNED phrases (anti-preach / red-line): {', '.join(dict.fromkeys(const_pats[:18]))}")
    if loc.get("script_guard") == "zh_trad_big5":
        lines.append("- STRICT SCRIPT LOCK: Use 100% Traditional Chinese (zh-HK); ZERO Simplified Chinese characters allowed.")
    lines.append("- **Fuel-Only Grounding**: 100% of facts, citations, and figures must come exclusively from the Fuel below.")

    return "\n".join(lines)
