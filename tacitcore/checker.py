"""Four language-agnostic deterministic gates (T1-T4) driven by pluggable `locales/{lang}.json`."""

from __future__ import annotations

import json
import re
from typing import Any

from .anticopy import AntiCopyIndex
from .router import scale_length_bounds
from .schema import TacitPack


def _is_big5(ch: str) -> bool:
    try:
        ch.encode("big5")
        return True
    except UnicodeEncodeError:
        return False


# Only activated when locale["script_guard"] == "zh_trad_big5"
_RAW_SIMP_CANDS = (
    "这为国发经义说时后会学来对从进动实开问体种当关过现让给应还点机样头产无长门间题"
    "与业东两严个临举么乐习书买乱亲亿仅们价众优传伤伦伪侦侧侨属节圣灵祷赎弥赛犹马"
    "亚匮仆彻层岁币师帐广庙废战拥择损换据显晓构权欢归毁济渎烦独献玛电画疗疯瘫确礼"
    "称笔粮纪纲纹线练组细织绊绘络继绩续维综绿缓编缘缚缝缩缴罗翘职聪胀脸芦范荣药获"
    "营萧萨虚虽虾蝇衬裤观规览觉誉计订认讨议讯记讲许论设访证评识诉诊词译试诗诚话诞"
    "询该详语误诱诲诵请诸诺读课谁调谅谈谊谋谎谐谒谓谚谜谢谣谦谨谬谭谱贝贞负贡财责"
    "贤败账货质贩贪贫贬购贯贱贴贵贷贸费贺贼贾贿赁赂赃资赊赋赌赏赐赔赖赞赠赢赵赶趋"
    "跃践踊踪车轨轩转轮软轰轻载较辅辆辈辉辑输辖辩边达迁迈运近返远违连迟迹适选逊递"
    "途通逛逝速造逢逻逼逾遇遍遗遥遭遮遵避邀邓郑邻郁酿释鉴针钉钓钞钟钢钥钦钧钮钱钳"
    "钻铁铅铭铬银铸铺链销锁锄锅锋错锡锦键锯镇镜闪闭闯闲闷闸闹闻阀阁阅阐队阶阻附际"
    "陆陈降限陕院除险陪阴阵陶陷隆随隐隔障难雏雕雾霸韦韩韵页顶项顺须顽顾顿颁颂预领"
    "颇颈频颗题额颜愿颠风飘飞饥饭饮饰饱饲饶饺饼养饵餐驱驳驴驶驼驾骂骄验骏骑骗骚骤"
    "鱼鲁鲜鲤鲸鸟鸡鸣鸦鸭鸿鹅鹊鹏鹰麦齐齿龄龙龟"
)
def _build_zh_simplified_strict() -> frozenset[str]:
    """Build complete unambiguous Simplified-Chinese detection set (OpenCC non-Big5 + safe Big5 collisions)."""
    s: set[str] = {ch for ch in _RAW_SIMP_CANDS if not _is_big5(ch)}
    s.update("体与并确儿么万当会欢劝观权归圣灵礼双发号听声处备没终争则带杀条总数结将写桩纠凭")
    try:
        import opencc
        s2t = opencc.OpenCC("s2t")
        t2s = opencc.OpenCC("t2s")
        for cp in range(0x4E00, 0x9FFF + 1):
            ch = chr(cp)
            if _is_big5(ch):
                continue
            t = s2t.convert(ch)
            if len(t) == 1 and t != ch and t2s.convert(t) == ch:
                s.add(ch)
    except Exception:
        pass
    return frozenset(s)


ZH_SIMPLIFIED_STRICT: frozenset[str] = _build_zh_simplified_strict()

_PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")),
    ("url", re.compile(r"https?://\S+", re.I)),
    ("phone", re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s-]?)?[5689]\d{3}[\s-]?\d{4}(?!\d)")),
]

_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9\u00C0-\u024F]+(?:['’-][A-Za-z0-9\u00C0-\u024F]+)*")
_BARE_LABEL_RE = re.compile(
    r"(?:^|\n)\s*(?:轉折|轉折點|觀察|解釋|應用|默想|總結|結語|Pivot|Transition|Observation|Application|Conclusion)\s*[。：:.!！](?:\s|$)",
    re.I,
)


def _extract_draft_json(raw: str | dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    if isinstance(raw, dict):
        return raw, ""
    s = (raw or "").strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", s, re.S | re.I)
    if m:
        s = m.group(1).strip()
    i, j = s.find("{"), s.rfind("}")
    if i != -1 and j > i:
        try:
            obj = json.loads(s[i : j + 1])
            if isinstance(obj, dict):
                return obj, ""
        except Exception as exc:
            return None, f"JSON parse error: {exc}"
    return None, "Output must be a JSON object keyed by archetype slot IDs"


def measure_length(text: str, *, metric: str) -> int:
    s = (text or "").strip()
    if metric == "words":
        return len(_WORD_TOKEN_RE.findall(s))
    if metric == "cjk_chars":
        return len(re.sub(r"\s+", "", s))
    return len(s)


def assemble_draft_text(draft_obj: dict[str, Any], archetype: dict[str, Any]) -> str:
    parts: list[str] = []
    title = str(draft_obj.get("title") or "").strip()
    if title:
        parts.append(title)
    for s in archetype.get("slots") or []:
        sid = str(s.get("id"))
        val = str(draft_obj.get(sid) or "").strip()
        if val:
            parts.append(val)
    return "\n\n".join(parts)


def check_tacit_draft(
    raw_draft: str | dict[str, Any],
    *,
    pack: TacitPack,
    route: dict[str, Any],
    fuel: dict[str, Any],
    lang: str | None = None,
    adapter: Any | None = None,
    anticopy_index: AntiCopyIndex | None = None,
    extra_pii_terms: list[str] | None = None,
) -> dict[str, Any]:
    """Run 4 deterministic N-language gates (T1 skeleton, T2 grounding, T3 locale style/constitution, T4 anti-copy)."""
    gates: dict[str, list[str]] = {
        "T1_skeleton": [],
        "T2_grounding": [],
        "T3_style_constitution": [],
        "T4_anticopy_pii": [],
    }
    arch = route["archetype"]
    loc = pack.get_locale(lang)
    eff_lang = loc["lang"]
    metric = str(loc.get("length_metric") or "words")
    unit_lbl = "words" if metric == "words" else "chars"

    draft_obj, parse_err = _extract_draft_json(raw_draft)
    if draft_obj is None:
        gates["T1_skeleton"].append(parse_err)
        return {
            "passed": False,
            "lang": eff_lang,
            "error_count": 1,
            "errors": [f"[T1_skeleton] {parse_err}"],
            "gates": gates,
            "parsed": None,
            "assembled_text": "",
        }

    # --- Gate T1: Macro Archetype Skeleton & Locale-Scaled Length Bounds ---
    total_len = 0
    for s in arch.get("slots") or []:
        sid = str(s["id"])
        req = bool(s.get("required", True))
        val = str(draft_obj.get(sid) or "").strip()
        if req and not val:
            gates["T1_skeleton"].append(f"missing required slot `{sid}` ({s.get('label', sid)})")
            continue
        slen = measure_length(val, metric=metric)
        total_len += slen
        use_bw = s.get("base_words") is not None
        sb = scale_length_bounds(s.get("base_words") if use_bw else s.get("chars"), loc, is_base_words=use_bw)
        if val and sb is not None:
            lo, hi = int(sb[0] * 0.80), int(sb[1] * 1.20)
            if slen < lo:
                gates["T1_skeleton"].append(f"slot `{sid}` too short ({slen} {unit_lbl}; target {sb[0]}-{sb[1]})")
            elif slen > hi:
                gates["T1_skeleton"].append(f"slot `{sid}` too long ({slen} {unit_lbl}; target {sb[0]}-{sb[1]})")

    use_tbw = arch.get("base_words") is not None
    tb = scale_length_bounds(arch.get("base_words") if use_tbw else arch.get("total_chars"), loc, is_base_words=use_tbw)
    if tb is not None:
        tlo, thi = int(tb[0] * 0.80), int(tb[1] * 1.20)
        if total_len < tlo:
            gates["T1_skeleton"].append(f"total length too short ({total_len} {unit_lbl}; target {tb[0]}-{tb[1]})")
        elif total_len > thi:
            gates["T1_skeleton"].append(f"total length too long ({total_len} {unit_lbl}; target {tb[0]}-{tb[1]})")

    assembled = assemble_draft_text(draft_obj, arch)

    # --- Gate T2: Fuel-Only Grounding (delegated to FuelAdapter with locale profile) ---
    if adapter is not None:
        try:
            g_errs = adapter.check_grounding(draft_obj, assembled, fuel, route=route, locale=loc)
            gates["T2_grounding"].extend(g_errs or [])
        except Exception as exc:
            gates["T2_grounding"].append(f"FuelAdapter grounding check exception: {exc}")

    # --- Gate T3: Locale Style Guards, Meta-Leak Guard & Constitutional Overrides ---
    low = assembled.lower()
    for cliche in loc.get("ai_cliche_blacklist") or []:
        c = str(cliche or "").strip()
        if c and (c in assembled or c.lower() in low):
            gates["T3_style_constitution"].append(f"forbidden AI cliché ({eff_lang}): {c!r}")

    for ml in loc.get("meta_leak_blacklist") or []:
        mstr = str(ml or "").strip()
        if mstr and (mstr in assembled or mstr.lower() in low):
            gates["T3_style_constitution"].append(f"meta-instruction leaked into prose: {mstr!r} (internalize seamlessly)")

    m_lbl = _BARE_LABEL_RE.search(assembled)
    if m_lbl:
        gates["T3_style_constitution"].append(
            f"bare discourse/section label leaked into prose: {m_lbl.group(0).strip()!r} (weave transition naturally into sentences)"
        )

    for co in loc.get("constitutional_overrides") or []:
        if not isinstance(co, dict):
            continue
        cid = str(co.get("id") or "override")
        pats = list(co.get("patterns") or []) + list(co.get("banned_phrases") or [])
        for pat in pats:
            p = str(pat or "").strip()
            if p and (p in assembled or p.lower() in low):
                gates["T3_style_constitution"].append(f"constitutional override `{cid}` violation: {p!r}")

    if loc.get("script_guard") == "zh_trad_big5":
        simp_hits = sorted({ch for ch in assembled if ch in ZH_SIMPLIFIED_STRICT})
        if simp_hits:
            gates["T3_style_constitution"].append(f"simplified Chinese chars found (zh-HK requires Traditional): {''.join(simp_hits[:10])}")

    # --- Gate T4: Anti-Copy 12-gram Shingle Lock (with fuel quote exemption) & PII Scan ---
    ac = anticopy_index
    if ac is None and pack.anticopy_db_path is not None:
        ac = AntiCopyIndex(pack.anticopy_db_path)
    if ac is not None:
        exempt_txts = adapter.exempt_anticopy_texts(fuel) if (adapter is not None and hasattr(adapter, "exempt_anticopy_texts")) else []
        overlaps = ac.find_overlaps(assembled, max_hits=5, exempt_texts=exempt_txts)
        for ov in overlaps:
            gates["T4_anticopy_pii"].append(f"verbatim >=12-char overlap with source corpus: {ov!r}")

    for pname, preg in _PII_PATTERNS:
        m = preg.search(assembled)
        if m:
            gates["T4_anticopy_pii"].append(f"unauthorized {pname} detected: {m.group(0)[:40]!r}")
    for term in extra_pii_terms or []:
        t = str(term or "").strip()
        if t and t in assembled:
            gates["T4_anticopy_pii"].append(f"forbidden private term detected: {t!r}")

    flat_errors = [f"[{g}] {msg}" for g, msgs in gates.items() for msg in msgs]
    return {
        "passed": len(flat_errors) == 0,
        "lang": eff_lang,
        "measured_length": total_len,
        "length_unit": unit_lbl,
        "error_count": len(flat_errors),
        "errors": flat_errors,
        "gates": gates,
        "parsed": draft_obj,
        "assembled_text": assembled,
    }


def format_bounce_feedback(report: dict[str, Any]) -> str:
    lines = [
        f"Your draft failed lamellar-pack-tacit deterministic gates (lang={report.get('lang', 'unknown')}). "
        "Fix ALL items below and return ONLY the corrected complete JSON object:"
    ]
    for err in (report.get("errors") or [])[:12]:
        lines.append(f"- {err}")
    lines.append("Keep all passing prose intact; stay strictly grounded in the Fuel with natural idiomatic prose.")
    return "\n".join(lines)
