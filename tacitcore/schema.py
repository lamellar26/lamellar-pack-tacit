"""Strict Native N-Language Schema loader & validator for 3-tier Tacit Skill Packs.

Architecture:
  - Core pack files (`manifest.json`, `archetypes.yaml`, `micro_moves.yaml`, `routing_rules.yaml`,
    `rubric.yaml`) are 100% language-agnostic (written in clean English with normalized `base_words`).
  - Surface language rules live in pluggable `locales/{lang}.json` files (adding language #N
    requires ZERO code changes — drop in one JSON file, or fallback gracefully to defaults).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import yaml

REQUIRED_CORE_FILES: tuple[str, ...] = (
    "manifest.json",
    "archetypes.yaml",
    "micro_moves.yaml",
    "routing_rules.yaml",
    "rubric.yaml",
)

DEFAULT_LOCALE_PROFILE: dict[str, Any] = {
    "lang": "en",
    "display_name": "English",
    "length_metric": "words",
    "length_scale": 1.0,
    "script_guard": None,
    "ai_cliche_blacklist": [],
    "meta_leak_blacklist": [],
    "constitutional_overrides": [],
    "grounding_guards": {},
}


@dataclass
class TacitPack:
    pack_dir: Path
    manifest: dict[str, Any]
    archetypes: list[dict[str, Any]]
    archetypes_by_id: dict[str, dict[str, Any]]
    micro_moves: list[dict[str, Any]]
    micro_moves_by_id: dict[str, dict[str, Any]]
    routing_rules: dict[str, Any]
    locales: dict[str, dict[str, Any]]
    rubric: dict[str, Any]
    anticopy_db_path: Path | None

    @property
    def pack_id(self) -> str:
        return str(self.manifest.get("pack_id") or self.pack_dir.name)

    @property
    def default_locale(self) -> str:
        return str(self.manifest.get("default_locale") or self.manifest.get("lang") or "en")

    @property
    def supported_locales(self) -> list[str]:
        return sorted(self.locales.keys())

    def get_locale(self, lang: str | None = None) -> dict[str, Any]:
        """Resolve locale with N-language graceful fallback: exact -> prefix -> default -> generic."""
        target = str(lang or self.default_locale or "en").strip()
        if target in self.locales:
            return self.locales[target]
        # Case-insensitive exact match
        low_map = {k.lower(): v for k, v in self.locales.items()}
        if target.lower() in low_map:
            return low_map[target.lower()]
        # Language prefix fallback (e.g. zh-TW -> zh-HK, en-US -> en)
        prefix = target.split("-")[0].lower()
        for k, v in self.locales.items():
            if k.split("-")[0].lower() == prefix:
                return v
        # Graceful generic profile for any brand-new N-th language (never crashes!)
        is_cjk = prefix in ("zh", "ja", "ko")
        fallback = dict(DEFAULT_LOCALE_PROFILE)
        fallback["lang"] = target
        fallback["display_name"] = target
        fallback["length_metric"] = "cjk_chars" if is_cjk else "words"
        fallback["length_scale"] = 1.65 if is_cjk else 1.0
        return fallback


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _valid_range(val: Any) -> bool:
    return isinstance(val, list) and len(val) == 2 and all(isinstance(x, (int, float)) for x in val) and 0 < val[0] <= val[1]


def validate_tacit_pack_dir(pack_dir: str | Path) -> list[str]:
    """Validate core 5 files + pluggable `locales/*.json` (or legacy `style_guards.json`)."""
    pdir = Path(pack_dir)
    errs: list[str] = []
    if not pdir.is_dir():
        return [f"pack_dir does not exist: {pdir}"]

    for fname in REQUIRED_CORE_FILES:
        if not (pdir / fname).is_file():
            errs.append(f"missing required file: {fname}")

    loc_dir = pdir / "locales"
    legacy_sg = pdir / "style_guards.json"
    loc_files = sorted(loc_dir.glob("*.json")) if loc_dir.is_dir() else []
    if not loc_files and not legacy_sg.is_file():
        errs.append("missing `locales/*.json` directory (or legacy `style_guards.json`)")
    if errs:
        return errs

    # 1. manifest.json
    try:
        manifest = _load_json(pdir / "manifest.json")
        if not isinstance(manifest, dict):
            errs.append("manifest.json must be a JSON object")
        else:
            for k in ("pack_id", "version", "domain", "fuel_adapter"):
                if not str(manifest.get(k) or "").strip():
                    errs.append(f"manifest.json missing required key: {k}")
    except Exception as exc:
        errs.append(f"manifest.json parse error: {exc}")

    # 2. archetypes.yaml
    arch_ids: set[str] = set()
    try:
        arch_doc = _load_yaml(pdir / "archetypes.yaml")
        archs = (arch_doc or {}).get("archetypes") if isinstance(arch_doc, dict) else None
        if not isinstance(archs, list) or not archs:
            errs.append("archetypes.yaml must contain a non-empty `archetypes` list")
        else:
            for i, a in enumerate(archs):
                if not isinstance(a, dict):
                    errs.append(f"archetypes[{i}] must be a mapping")
                    continue
                aid = str(a.get("id") or "").strip()
                if not aid or aid in arch_ids:
                    errs.append(f"archetypes[{i}] missing or duplicate `id`")
                else:
                    arch_ids.add(aid)
                if not str(a.get("name") or "").strip():
                    errs.append(f"archetypes[{i}] ({aid}) missing `name`")
                rng = a.get("base_words") if a.get("base_words") is not None else a.get("total_chars")
                if not _valid_range(rng):
                    errs.append(f"archetypes[{i}] ({aid}) invalid `base_words` [min, max]")
                slots = a.get("slots")
                if not isinstance(slots, list) or not slots:
                    errs.append(f"archetypes[{i}] ({aid}) must have non-empty `slots`")
                else:
                    sids: set[str] = set()
                    for j, s in enumerate(slots):
                        if not isinstance(s, dict):
                            errs.append(f"archetypes[{i}].slots[{j}] must be a mapping")
                            continue
                        sid = str(s.get("id") or "").strip()
                        if not sid or sid in sids:
                            errs.append(f"archetypes[{i}].slots[{j}] missing or duplicate `id`")
                        else:
                            sids.add(sid)
                        if not str(s.get("label") or "").strip() or not str(s.get("purpose") or "").strip():
                            errs.append(f"archetypes[{i}].slots[{j}] ({sid}) requires `label` and `purpose`")
                        srng = s.get("base_words") if s.get("base_words") is not None else s.get("chars")
                        if srng is not None and not _valid_range(srng):
                            errs.append(f"archetypes[{i}].slots[{j}] ({sid}) invalid `base_words` [min, max]")
    except Exception as exc:
        errs.append(f"archetypes.yaml parse error: {exc}")

    # 3. micro_moves.yaml
    move_ids: set[str] = set()
    try:
        mm_doc = _load_yaml(pdir / "micro_moves.yaml")
        moves = (mm_doc or {}).get("micro_moves") if isinstance(mm_doc, dict) else None
        if not isinstance(moves, list) or not moves:
            errs.append("micro_moves.yaml must contain a non-empty `micro_moves` list")
        else:
            for i, m in enumerate(moves):
                if not isinstance(m, dict):
                    errs.append(f"micro_moves[{i}] must be a mapping")
                    continue
                mid = str(m.get("id") or "").strip()
                if not mid or mid in move_ids:
                    errs.append(f"micro_moves[{i}] missing or duplicate `id`")
                else:
                    move_ids.add(mid)
                for k in ("category", "instruction"):
                    if not str(m.get(k) or "").strip():
                        errs.append(f"micro_moves[{i}] ({mid}) missing `{k}`")
                when = m.get("when")
                if when is not None and not isinstance(when, dict):
                    errs.append(f"micro_moves[{i}] ({mid}) `when` must be a mapping")
    except Exception as exc:
        errs.append(f"micro_moves.yaml parse error: {exc}")

    # 4. routing_rules.yaml
    try:
        rr_doc = _load_yaml(pdir / "routing_rules.yaml")
        if not isinstance(rr_doc, dict):
            errs.append("routing_rules.yaml must be a mapping")
        else:
            def_arch = str(rr_doc.get("default_archetype") or "").strip()
            if not def_arch or (arch_ids and def_arch not in arch_ids):
                errs.append(f"routing_rules.yaml invalid default_archetype: {def_arch!r}")
            max_mm = rr_doc.get("max_micro_moves", 3)
            if not isinstance(max_mm, int) or not (0 <= max_mm <= 6):
                errs.append(f"routing_rules.yaml invalid max_micro_moves: {max_mm!r}")
            rules = rr_doc.get("rules")
            if not isinstance(rules, list):
                errs.append("routing_rules.yaml `rules` must be a list")
            else:
                for i, r in enumerate(rules):
                    if not isinstance(r, dict):
                        errs.append(f"routing_rules.rules[{i}] must be a mapping")
                        continue
                    rid = str(r.get("id") or f"rule_{i}")
                    sel = str(r.get("select") or "").strip()
                    if not sel or (arch_ids and sel not in arch_ids):
                        errs.append(f"routing_rules[{rid}] selects unknown archetype: {sel!r}")
                    if not isinstance(r.get("when"), dict):
                        errs.append(f"routing_rules[{rid}] missing `when` mapping")
                    for pm in (r.get("preferred_moves") or []):
                        if move_ids and pm not in move_ids:
                            errs.append(f"routing_rules[{rid}] references unknown micro_move: {pm!r}")
    except Exception as exc:
        errs.append(f"routing_rules.yaml parse error: {exc}")

    # 5. locales/*.json (or legacy style_guards.json)
    for lf in loc_files:
        try:
            ld = _load_json(lf)
            if not isinstance(ld, dict):
                errs.append(f"locales/{lf.name} must be a JSON object")
                continue
            metric = ld.get("length_metric", "words")
            if metric not in ("words", "cjk_chars", "chars"):
                errs.append(f"locales/{lf.name} invalid length_metric: {metric!r}")
            scale = ld.get("length_scale", 1.0)
            if not isinstance(scale, (int, float)) or float(scale) <= 0:
                errs.append(f"locales/{lf.name} invalid length_scale: {scale!r}")
            if not isinstance(ld.get("ai_cliche_blacklist", []), list):
                errs.append(f"locales/{lf.name} `ai_cliche_blacklist` must be a list")
            if not isinstance(ld.get("constitutional_overrides", []), list):
                errs.append(f"locales/{lf.name} `constitutional_overrides` must be a list")
        except Exception as exc:
            errs.append(f"locales/{lf.name} parse error: {exc}")

    if not loc_files and legacy_sg.is_file():
        try:
            sg = _load_json(legacy_sg)
            if not isinstance(sg, dict):
                errs.append("style_guards.json must be a JSON object")
        except Exception as exc:
            errs.append(f"style_guards.json parse error: {exc}")

    # 6. rubric.yaml
    try:
        rb = _load_yaml(pdir / "rubric.yaml")
        dims = (rb or {}).get("dimensions") if isinstance(rb, dict) else None
        if not isinstance(dims, list) or len(dims) < 2:
            errs.append("rubric.yaml must contain `dimensions` list with >= 2 criteria")
    except Exception as exc:
        errs.append(f"rubric.yaml parse error: {exc}")

    return errs


def load_tacit_pack(pack_dir: str | Path, *, strict: bool = True) -> TacitPack:
    """Validate and load a Native N-Language 3-tier Tacit Skill Pack."""
    pdir = Path(pack_dir)
    if strict:
        errs = validate_tacit_pack_dir(pdir)
        if errs:
            raise ValueError(f"Invalid Tacit Skill Pack ({pdir}): " + "; ".join(errs[:6]))

    manifest = _load_json(pdir / "manifest.json")
    archs = (_load_yaml(pdir / "archetypes.yaml") or {}).get("archetypes") or []
    moves = (_load_yaml(pdir / "micro_moves.yaml") or {}).get("micro_moves") or []
    routing = _load_yaml(pdir / "routing_rules.yaml") or {}
    rubric = _load_yaml(pdir / "rubric.yaml") or {}
    ac_path = pdir / "anti_copy_index.sqlite"

    locales: dict[str, dict[str, Any]] = {}
    loc_dir = pdir / "locales"
    if loc_dir.is_dir():
        for lf in sorted(loc_dir.glob("*.json")):
            ld = _load_json(lf)
            lcode = str(ld.get("lang") or lf.stem)
            merged = dict(DEFAULT_LOCALE_PROFILE)
            merged.update(ld)
            merged["lang"] = lcode
            locales[lcode] = merged
    elif (pdir / "style_guards.json").is_file():
        # Legacy single-language fallback
        sg = _load_json(pdir / "style_guards.json")
        lcode = str(sg.get("lang") or manifest.get("lang") or "zh-HK")
        is_cjk = lcode.split("-")[0].lower() in ("zh", "ja", "ko")
        merged = dict(DEFAULT_LOCALE_PROFILE)
        merged.update(sg)
        merged["lang"] = lcode
        merged.setdefault("display_name", lcode)
        merged.setdefault("length_metric", "cjk_chars" if is_cjk else "words")
        merged.setdefault("length_scale", 1.0)
        if sg.get("forbid_simplified") and not merged.get("script_guard"):
            merged["script_guard"] = "zh_trad_big5"
        locales[lcode] = merged

    return TacitPack(
        pack_dir=pdir,
        manifest=manifest,
        archetypes=archs,
        archetypes_by_id={str(a["id"]): a for a in archs if isinstance(a, dict) and a.get("id")},
        micro_moves=moves,
        micro_moves_by_id={str(m["id"]): m for m in moves if isinstance(m, dict) and m.get("id")},
        routing_rules=routing,
        locales=locales,
        rubric=rubric,
        anticopy_db_path=ac_path if ac_path.is_file() else None,
    )
