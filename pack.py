"""Lamellar 0.2.12 pack entry point for lamellar-pack-tacit (Native N-Language FDE Tacit Knowledge Plate)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from tacitcore.adapters.oia_adapter import OiaFuelAdapter
from tacitcore.audit import log_tacit_event
from tacitcore.checker import check_tacit_draft, format_bounce_feedback
from tacitcore.router import render_tacit_prompt_block, route_fuel
from tacitcore.schema import load_tacit_pack, validate_tacit_pack_dir

ADAPTERS = {
    "oia_v10": OiaFuelAdapter,
}


def _opts(cfg: dict[str, Any] | None) -> dict[str, Any]:
    raw = (cfg or {}).get("tacit") or {}
    return {
        "pack_dir": raw.get("pack_dir") or os.environ.get("LAMELLAR_TACIT_PACK") or os.path.join(HERE, "examples", "minimal-demo-pack"),
        "lang": raw.get("lang") or os.environ.get("LAMELLAR_TACIT_LANG") or None,
        "max_bounces": int(raw.get("max_bounces", 2)),
        "audit_log": raw.get("audit_log") or os.path.join(HERE, "data", "tacit_audit.jsonl"),
    }


def _get_adapter(adapter_id: str) -> Any | None:
    cls = ADAPTERS.get(adapter_id)
    return cls() if cls else None


TACIT_INSPECT_SPEC = {
    "type": "function",
    "function": {
        "name": "tacit_inspect_pack",
        "description": "Inspect the loaded Native N-Language 3-tier Tacit Skill Pack metadata (archetypes, micro-moves, supported locales).",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}

TACIT_ROUTE_SPEC = {
    "type": "function",
    "function": {
        "name": "tacit_route",
        "description": "Deterministically route a JSON fuel object to 1 Macro Archetype + 2-3 Micro-Moves for any target language.",
        "parameters": {
            "type": "object",
            "properties": {
                "fuel_json": {"type": "string"},
                "lang": {"type": "string", "description": "Optional BCP-47 target output language (e.g. en, zh-HK, ja, ko, es)"},
            },
            "required": ["fuel_json"],
        },
    },
}

TACIT_CHECK_SPEC = {
    "type": "function",
    "function": {
        "name": "tacit_check",
        "description": "Run the 4 deterministic N-language gates (T1 skeleton, T2 grounding, T3 locale style/constitution, T4 anti-copy) on a JSON draft.",
        "parameters": {
            "type": "object",
            "properties": {
                "fuel_json": {"type": "string"},
                "draft_json": {"type": "string"},
                "lang": {"type": "string"},
            },
            "required": ["fuel_json", "draft_json"],
        },
    },
}


def tool_tacit_inspect(ctx: dict[str, Any]) -> tuple[bool, str]:
    try:
        pack = load_tacit_pack(_opts(ctx.get("cfg"))["pack_dir"])
        info = {
            "pack_id": pack.pack_id,
            "default_locale": pack.default_locale,
            "supported_locales": pack.supported_locales,
            "archetypes": [a["id"] for a in pack.archetypes],
            "micro_moves_count": len(pack.micro_moves),
            "has_anticopy_index": pack.anticopy_db_path is not None,
            "sanitization_audit": pack.manifest.get("sanitization_audit"),
        }
        return True, json.dumps(info, ensure_ascii=False)
    except Exception as e:
        return False, f"tacit_inspect error: {e}"


def tool_tacit_route(ctx: dict[str, Any], fuel_json: str, lang: str | None = None) -> tuple[bool, str]:
    try:
        o = _opts(ctx.get("cfg"))
        pack = load_tacit_pack(o["pack_dir"])
        fuel = json.loads(fuel_json)
        eff_lang = lang or fuel.get("lang") or o["lang"] or pack.default_locale
        adapter = _get_adapter(str(pack.manifest.get("fuel_adapter") or ""))
        feats = adapter.extract_features(fuel) if adapter else (fuel.get("features") or {})
        rt = route_fuel(pack, feats)
        return True, json.dumps(
            {
                "lang": eff_lang,
                "rule_id": rt["rule_id"],
                "archetype_id": rt["archetype_id"],
                "micro_move_ids": rt["micro_move_ids"],
                "inject_directives": rt["inject_directives"],
            },
            ensure_ascii=False,
        )
    except Exception as e:
        return False, f"tacit_route error: {e}"


def tool_tacit_check(ctx: dict[str, Any], fuel_json: str, draft_json: str, lang: str | None = None) -> tuple[bool, str]:
    try:
        o = _opts(ctx.get("cfg"))
        pack = load_tacit_pack(o["pack_dir"])
        fuel = json.loads(fuel_json)
        eff_lang = lang or fuel.get("lang") or o["lang"] or pack.default_locale
        adapter = _get_adapter(str(pack.manifest.get("fuel_adapter") or ""))
        feats = adapter.extract_features(fuel) if adapter else (fuel.get("features") or {})
        rt = route_fuel(pack, feats)
        rep = check_tacit_draft(draft_json, pack=pack, route=rt, fuel=fuel, lang=eff_lang, adapter=adapter)
        return True, json.dumps({k: v for k, v in rep.items() if k != "parsed"}, ensure_ascii=False)
    except Exception as e:
        return False, f"tacit_check error: {e}"


def before_task(task: str, ctx: dict[str, Any]) -> str | None:
    st = ctx.setdefault("_tacit", {})
    st["started_at"] = time.time()
    st["bounces"] = 0
    fuel = ctx.get("tacit_fuel")
    if not isinstance(fuel, dict):
        return None
    o = _opts(ctx.get("cfg"))
    pack = load_tacit_pack(o["pack_dir"])
    eff_lang = ctx.get("tacit_lang") or fuel.get("lang") or o["lang"] or pack.default_locale
    adapter = _get_adapter(str(pack.manifest.get("fuel_adapter") or ""))
    feats = adapter.extract_features(fuel) if adapter else (fuel.get("features") or {})
    rt = route_fuel(pack, feats)
    st.update({"pack": pack, "adapter": adapter, "fuel": fuel, "route": rt, "lang": eff_lang})
    return render_tacit_prompt_block(pack, rt, lang=eff_lang)


def before_delivery(answer: str, ctx: dict[str, Any]) -> str | None:
    st = ctx.get("_tacit") or {}
    if "pack" not in st or "route" not in st:
        return None
    rep = check_tacit_draft(
        answer,
        pack=st["pack"],
        route=st["route"],
        fuel=st["fuel"],
        lang=st.get("lang"),
        adapter=st.get("adapter"),
    )
    st["last_report"] = rep
    if rep["passed"]:
        return None
    o = _opts(ctx.get("cfg"))
    bounces = int(st.get("bounces", 0))
    if bounces >= o["max_bounces"]:
        return None
    st["bounces"] = bounces + 1
    return format_bounce_feedback(rep)


def after_delivery(answer: str, ctx: dict[str, Any], checks: Any = None) -> None:
    st = ctx.get("_tacit") or {}
    if "pack" not in st or "route" not in st:
        return
    try:
        o = _opts(ctx.get("cfg"))
        rep = st.get("last_report") or check_tacit_draft(
            answer,
            pack=st["pack"],
            route=st["route"],
            fuel=st["fuel"],
            lang=st.get("lang"),
            adapter=st.get("adapter"),
        )
        failed_gates = [g for g, errs in (rep.get("gates") or {}).items() if errs]
        log_tacit_event(
            o["audit_log"],
            pack_id=st["pack"].pack_id,
            archetype_id=st["route"]["archetype_id"],
            micro_move_ids=st["route"]["micro_move_ids"],
            passed=bool(rep["passed"]),
            bounces=int(st.get("bounces", 0)),
            failed_gates=failed_gates,
            draft_text=rep.get("assembled_text") or answer,
            elapsed_s=time.time() - float(st.get("started_at") or time.time()),
            extra={"lang": rep.get("lang")},
        )
    except Exception as e:
        sys.stderr.write(f"[tacit] after_delivery audit error: {e}\n")


def _extract_lang_flag(args: list[str]) -> tuple[list[str], str | None]:
    clean: list[str] = []
    lang: str | None = None
    i = 0
    while i < len(args):
        if args[i] == "--lang" and i + 1 < len(args):
            lang = args[i + 1]
            i += 2
        else:
            clean.append(args[i])
            i += 1
    return clean, lang


def command(args: list[str], cfg: dict[str, Any]) -> int:
    pos, lang_arg = _extract_lang_flag(args)
    if not pos or pos[0] in ("-h", "--help", "help"):
        print(
            "Usage:\n"
            "  lamellar tacit inspect <pack_dir>\n"
            "  lamellar tacit route <pack_dir> <fuel.json> [--lang <lang>]\n"
            "  lamellar tacit check <pack_dir> <fuel.json> <draft.json> [--lang <lang>]"
        )
        return 0
    sub = pos[0]
    if sub == "inspect" and len(pos) >= 2:
        errs = validate_tacit_pack_dir(pos[1])
        if errs:
            print("INVALID:", "\n".join(errs), file=sys.stderr)
            return 1
        pack = load_tacit_pack(pos[1])
        print(json.dumps({
            "pack_id": pack.pack_id,
            "version": pack.manifest.get("version"),
            "default_locale": pack.default_locale,
            "supported_locales": pack.supported_locales,
            "archetypes": [a["id"] for a in pack.archetypes],
            "micro_moves_count": len(pack.micro_moves),
            "has_anticopy_index": pack.anticopy_db_path is not None,
        }, ensure_ascii=False, indent=2))
        return 0
    if sub == "route" and len(pos) >= 3:
        pack = load_tacit_pack(pos[1])
        fuel = json.loads(Path(pos[2]).read_text(encoding="utf-8"))
        eff_lang = lang_arg or fuel.get("lang") or pack.default_locale
        adapter = _get_adapter(str(pack.manifest.get("fuel_adapter") or ""))
        feats = adapter.extract_features(fuel) if adapter else (fuel.get("features") or {})
        rt = route_fuel(pack, feats)
        print(json.dumps({
            "lang": eff_lang,
            "rule_id": rt["rule_id"],
            "archetype_id": rt["archetype_id"],
            "micro_move_ids": rt["micro_move_ids"],
            "prompt_block": render_tacit_prompt_block(pack, rt, lang=eff_lang),
        }, ensure_ascii=False, indent=2))
        return 0
    if sub == "check" and len(pos) >= 4:
        pack = load_tacit_pack(pos[1])
        fuel = json.loads(Path(pos[2]).read_text(encoding="utf-8"))
        draft = Path(pos[3]).read_text(encoding="utf-8")
        eff_lang = lang_arg or fuel.get("lang") or pack.default_locale
        adapter = _get_adapter(str(pack.manifest.get("fuel_adapter") or ""))
        feats = adapter.extract_features(fuel) if adapter else (fuel.get("features") or {})
        rt = route_fuel(pack, feats)
        rep = check_tacit_draft(draft, pack=pack, route=rt, fuel=fuel, lang=eff_lang, adapter=adapter)
        print(json.dumps({k: v for k, v in rep.items() if k != "parsed"}, ensure_ascii=False, indent=2))
        return 0 if rep["passed"] else 1
    print(f"Unknown or incomplete subcommand: {' '.join(args)}", file=sys.stderr)
    return 2


def register(api: Any) -> None:
    api.add_tool(TACIT_INSPECT_SPEC, tool_tacit_inspect)
    api.add_tool(TACIT_ROUTE_SPEC, tool_tacit_route)
    api.add_tool(TACIT_CHECK_SPEC, tool_tacit_check)
    api.on("before_task", before_task)
    api.on("before_delivery", before_delivery)
    api.on("after_delivery", after_delivery)
    api.add_command("tacit", command, "Native N-Language FDE Tacit Knowledge Plate: inspect, route, check")
