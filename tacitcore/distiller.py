"""Offline 3-Tier Pyramid Distiller (0% local GPU): Parse -> CPU k-free Louvain Sample -> Grok Distill -> Privacy/Anti-Copy Sanitizer."""

from __future__ import annotations

import datetime
import json
from pathlib import Path
import re
import sys
from typing import Any, Callable

import networkx as nx
import numpy as np
import requests
import yaml

from .anticopy import AntiCopyIndex
from .schema import validate_tacit_pack_dir

CPU_EMBED_URL = "http://127.0.0.1:11436/api/embeddings"
CPU_EMBED_MODEL = "bge-m3"

# WhatsApp line header: e.g. "4/8/2020 09:51 - XYZAmy陳: ..."
_WA_MSG_RE = re.compile(r"^(\d{1,2}/\d{1,2}/\d{4}\s+\d{1,2}:\d{2})\s+-\s+([^:]{1,40}):\s*(.*)$")
_URL_RE = re.compile(r"https?://\S+", re.I)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?852[\s-]?)?[5689]\d{3}[\s-]?\d{4}(?!\d)")


def parse_whatsapp_devotionals(raw_text: str, *, min_chars: int = 160) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministically split WhatsApp devotional export into clean single devotional articles."""
    messages: list[tuple[str, str, str]] = []
    cur_ts, cur_sender, cur_lines = "", "", []

    for line in (raw_text or "").splitlines():
        m = _WA_MSG_RE.match(line)
        if m:
            if cur_lines:
                messages.append((cur_ts, cur_sender, "\n".join(cur_lines).strip()))
            cur_ts, cur_sender, cur_lines = m.group(1), m.group(2), [m.group(3)]
        else:
            if cur_lines:
                cur_lines.append(line)
    if cur_lines:
        messages.append((cur_ts, cur_sender, "\n".join(cur_lines).strip()))

    articles: list[dict[str, Any]] = []
    skipped = {"media": 0, "short_chat": 0, "url_admin": 0}

    for ts, sender, body in messages:
        if not body or "<媒體已略去>" in body or "<Media omitted>" in body:
            skipped["media"] += 1
            continue
        if "端對端加密" in body or "問卷調查" in body or "forms.gle" in body:
            skipped["url_admin"] += 1
            continue

        # Split dual-part daily broadcasts separated by 🛐~~~🛐 (or similar 🛐~+🛐)
        sub_parts = re.split(r"🛐\s*[~～\-—=_]{2,}\s*🛐", body)
        for p_idx, part in enumerate(sub_parts):
            cleaned = _URL_RE.sub("", part).strip()
            # Strip leading date + "早晨...早餐..." header banner so we keep pure devotional body
            cleaned = re.sub(r"^\d{4}年\d{1,2}月\d{1,2}日\s*", "", cleaned)
            cleaned = re.sub(r"^早晨[^\n]{0,20}早餐[^\n]{0,12}\s*", "", cleaned).strip()
            compact_len = len(re.sub(r"\s+", "", cleaned))
            if compact_len < min_chars:
                skipped["short_chat"] += 1
                continue
            # Filter obvious administrative / greeting messages that lack devotional prose
            if cleaned.startswith(("各位友好", "早晨 ", "請問收到", "我現將早前")):
                skipped["url_admin"] += 1
                continue
            articles.append({
                "id": f"wa_{len(articles) + 1:04d}",
                "ts": ts,
                "part": p_idx,
                "chars": compact_len,
                "text": cleaned,
            })

    lens = [a["chars"] for a in articles]
    stats = {
        "raw_messages": len(messages),
        "cleaned_articles": len(articles),
        "skipped": skipped,
        "avg_chars": int(round(sum(lens) / len(lens))) if lens else 0,
        "median_chars": int(sorted(lens)[len(lens) // 2]) if lens else 0,
        "min_chars": min(lens) if lens else 0,
        "max_chars": max(lens) if lens else 0,
    }
    return articles, stats


def compute_structural_fingerprint(text: str) -> str:
    """Pure-Python de-lexicalized structural descriptor (captures rhythm/shape, NOT content)."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text or "") if p.strip()]
    n_paras = len(paras)
    total = len(re.sub(r"\s+", "", text or ""))
    q_cnt = text.count("？") + text.count("?")
    paren_cnt = text.count("（") + text.count("(")
    has_list = bool(re.search(r"(?:一來|二來|第一|第二|一、|二、|\b1\.|\b2\.)", text))
    has_prayer_end = bool(re.search(r"(?:阿們|阿門|奉耶穌的名|禱告|祈求)", paras[-1] if paras else ""))
    has_verse_lead = bool(re.search(r"^(?:📖|「|『|【|詩|創|出|太|可|路|約|羅)", paras[0] if paras else ""))
    has_verse_end = bool(re.search(r"(?:🕎|📖|\([創出來民申書士得撒王代拉尼斯伯詩箴傳歌賽耶哀結但何珥摩俄拿彌鴻哈番該亞瑪太可路約徒羅林加弗腓西帖提多門來雅彼猶啟]\d+[:：]\d+)", paras[-1] if paras else ""))
    has_contrast = len(re.findall(r"(?:然而|但是|不過|可是|卻|反之|其實)", text))
    first_person = len(re.findall(r"(?:我們|我哋)", text))
    second_person = len(re.findall(r"(?:你|你們)", text))
    return (
        f"段落數:{n_paras} 總字數:{total} 問句:{q_cnt} 括號註解:{paren_cnt} "
        f"列點結構:{int(has_list)} 經文開頭:{int(has_verse_lead)} 經文結尾:{int(has_verse_end)} "
        f"禱告收束:{int(has_prayer_end)} 轉折詞:{has_contrast} 我們:{first_person} 你:{second_person}"
    )


def embed_texts_cpu_bge_m3(
    texts: list[str],
    *,
    embed_url: str = CPU_EMBED_URL,
    model: str = CPU_EMBED_MODEL,
    timeout: int = 30,
) -> np.ndarray:
    """Compute normalized embeddings via Server01 pure-CPU Ollama bge-m3 (127.0.0.1:11436, 0% GPU)."""
    vecs: list[np.ndarray] = []
    sess = requests.Session()
    for t in texts:
        r = sess.post(embed_url, json={"model": model, "prompt": t[:1500]}, timeout=timeout)
        r.raise_for_status()
        v = np.asarray(r.json()["embedding"], dtype=np.float32)
        n = float(np.linalg.norm(v))
        if n > 0:
            v = v / n
        vecs.append(v)
    return np.vstack(vecs) if vecs else np.zeros((0, 1024), dtype=np.float32)


def cluster_k_free_louvain(
    embeddings: np.ndarray,
    *,
    k_neighbors: int = 10,
    min_sim: float = 0.55,
    resolution: float = 1.0,
    seed: int = 42,
) -> list[list[int]]:
    """k-free community discovery via mutual/top-k cosine kNN graph + Louvain modularity."""
    n = embeddings.shape[0]
    if n == 0:
        return []
    if n <= 4:
        return [list(range(n))]

    sim = embeddings @ embeddings.T
    np.fill_diagonal(sim, -1.0)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    top_k = min(k_neighbors, n - 1)
    for i in range(n):
        nbrs = np.argpartition(-sim[i], top_k)[:top_k]
        for j in nbrs:
            w = float(sim[i, j])
            if w >= min_sim:
                G.add_edge(i, int(j), weight=w)
    # Fallback: connect isolated nodes to their single nearest neighbor so nothing drops silently
    for i in range(n):
        if G.degree(i) == 0:
            j = int(np.argmax(sim[i]))
            G.add_edge(i, j, weight=max(0.01, float(sim[i, j])))

    comms = nx.community.louvain_communities(G, weight="weight", resolution=resolution, seed=seed)
    clusters = sorted([sorted(list(c)) for c in comms], key=len, reverse=True)
    return clusters


def select_cluster_representatives(
    articles: list[dict[str, Any]],
    embeddings: np.ndarray,
    clusters: list[list[int]],
    *,
    target_total: int = 30,
) -> list[dict[str, Any]]:
    """Pick balanced medoid-nearest representatives from every k-free cluster."""
    if not articles or not clusters:
        return []
    total_n = sum(len(c) for c in clusters)
    picked: list[dict[str, Any]] = []
    for cid, idxs in enumerate(clusters):
        quota = max(2, int(round(target_total * len(idxs) / max(1, total_n))))
        quota = min(quota, len(idxs))
        sub = embeddings[idxs]
        centroid = sub.mean(axis=0)
        cn = float(np.linalg.norm(centroid))
        if cn > 0:
            centroid = centroid / cn
        scores = sub @ centroid
        order = np.argsort(-scores)
        # Take a mix of central medoids and mild spread within the cluster
        step = max(1, len(order) // max(1, quota))
        chosen_local = list(order[: max(1, quota // 2)])
        for pos in range(0, len(order), step):
            if len(chosen_local) >= quota:
                break
            if order[pos] not in chosen_local:
                chosen_local.append(order[pos])
        for li in chosen_local[:quota]:
            art = dict(articles[idxs[int(li)]])
            art["cluster_id"] = cid
            picked.append(art)
    return picked[:target_total]


def sanitize_pack_data(
    pack_blobs: dict[str, Any],
    *,
    anticopy_index: AntiCopyIndex | None = None,
    forbidden_terms: list[str] | None = None,
) -> dict[str, Any]:
    """Privacy & Anti-Copy Sanitizer Gate: ensures distilled specs contain ZERO >=12-char verbatim prose or PII."""
    verbatim_hits: list[str] = []
    pii_hits: list[str] = []

    def _walk(obj: Any, path: str) -> None:
        if isinstance(obj, str):
            if anticopy_index is not None:
                ovs = anticopy_index.find_overlaps(obj, max_hits=3)
                for ov in ovs:
                    verbatim_hits.append(f"{path}: {ov}")
            for label, rx in (("email", _EMAIL_RE), ("url", _URL_RE), ("phone", _PHONE_RE)):
                m = rx.search(obj)
                if m:
                    pii_hits.append(f"{path} ({label}): {m.group(0)[:40]}")
            for term in forbidden_terms or []:
                t = str(term or "").strip()
                if t and t in obj:
                    pii_hits.append(f"{path} (forbidden_term): {t}")
        elif isinstance(obj, list):
            for idx, it in enumerate(obj):
                _walk(it, f"{path}[{idx}]")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                _walk(v, f"{path}.{k}" if path else str(k))

    for fname, data in pack_blobs.items():
        if fname == "manifest.json":
            continue
        _walk(data, fname)

    return {
        "passed": (len(verbatim_hits) == 0 and len(pii_hits) == 0),
        "verbatim_hits": verbatim_hits,
        "pii_hits": pii_hits,
    }


def audit_content_free_decoupling(
    archetypes: list[dict[str, Any]],
    micro_moves: list[dict[str, Any]],
    *,
    llm_json_call: Callable[[str], dict[str, Any]],
    stress_topics: list[str] | None = None,
) -> dict[str, Any]:
    """Cross-Topic Content-Free Gate (v1.1): verify archetypes & micro-moves carry ZERO source-topic propositions.

    Even with 0 verbatim 12-gram copies, a distiller can leak source-passage theology or plot motifs
    (e.g. John 15 vine/fruitfulness, James 4:17 known-good-undone, Luke 5 empty-net stall) into
    slot descriptions or micro-moves. This gate stress-tests every item against unrelated topics.
    """
    topics = stress_topics or [
        "Tabernacle curtain measurements & gold clasps (Exodus 36:8-13)",
        "Strict Sabbath rest command & death penalty (Exodus 35:1-3)",
        "Jonah's unresolved anger over a withered plant & Nineveh (Jonah 4:4-11)",
        "Paul's inner conflict between delighting in the law and indwelling sin (Romans 7:13-25)",
    ]
    prompt = (
        "You are an adversarial Content-Free Structural Auditor for `lamellar-pack-tacit`.\n"
        "A tacit pack MUST govern ONLY rhetorical structure, pacing, literary craft, and closing cadence — "
        "NEVER bake source-passage theology, specific biblical motifs, unstated human motives, invented plot failures, "
        "or cross-book slogans into archetypes or micro-moves!\n\n"
        "STRESS-TEST every archetype and every micro-move below against these 4 unrelated target passages:\n"
        + "\n".join(f"- {t}" for t in topics)
        + "\n\nFlag ANY item as `contaminated: true` if following its instructions on an unrelated passage would force "
        "the writer to:\n"
        "1. Import a foreign biblical doctrine/motif (e.g. abiding/fruitfulness/uselessness, known-good-left-undone, "
        "'we did not love first', vine/branch, empty-net failure, people-pleasing, smooth-season disloyalty).\n"
        "2. Fabricate a failure, stall, villain, motive, or happy resolution that the target passage does not contain.\n"
        "3. Emit a bare meta/discourse label (e.g. 'Pivot.' / '轉折。') into prose.\n\n"
        "## Archetypes\n" + json.dumps(archetypes, ensure_ascii=False) + "\n\n"
        "## Micro-Moves\n" + json.dumps(micro_moves, ensure_ascii=False) + "\n\n"
        'Output ONLY JSON: {"passed": true/false, '
        '"flagged_archetypes": [{"id": "...", "reason": "..."}], '
        '"flagged_moves": [{"id": "...", "reason": "..."}], '
        '"summary": "1 concise sentence"}'
    )
    res = llm_json_call(prompt)
    fa = [x for x in (res.get("flagged_archetypes") or []) if isinstance(x, dict)]
    fm = [x for x in (res.get("flagged_moves") or []) if isinstance(x, dict)]
    return {
        "passed": (len(fa) == 0 and len(fm) == 0),
        "flagged_archetypes": fa,
        "flagged_moves": fm,
        "summary": str(res.get("summary") or ""),
    }


def distill_devotional_sample_pack(
    sample_articles: list[dict[str, Any]],
    *,
    clusters: list[list[int]],
    out_dir: str | Path,
    anticopy_index: AntiCopyIndex,
    llm_json_call: Callable[[str], dict[str, Any]],
    corpus_ref: str = "custom_corpus",
    domain: str = "general",
    cleaned_total: int = 0,
    pack_id: str = "devotional-nlang-sample",
    source_lang: str = "zh-HK",
    forbidden_pii_terms: list[str] | None = None,
) -> dict[str, Any]:
    """Two-stage Native N-Language 3-tier offline distillation (0% local GPU).

    Regardless of source corpus language, distills:
      - Language-agnostic English core: `archetypes.yaml` (using `base_words`), `micro_moves.yaml`,
        `routing_rules.yaml`, `rubric.yaml`.
      - Pluggable locale guardrails: `locales/en.json` and `locales/{source_lang}.json`.
    """
    cards: list[dict[str, Any]] = []
    BATCH = 6
    for start in range(0, len(sample_articles), BATCH):
        chunk = sample_articles[start : start + BATCH]
        items_txt = "\n\n".join(
            f"### Sample {a['id']} (Cluster C{a.get('cluster_id', 0)}, {a['chars']} chars)\n"
            f"Structure: {compute_structural_fingerprint(a['text'])}\n"
            f"Text:\n{a['text'][:1400]}"
            for a in chunk
        )
        p1 = (
            "You are a Tacit Knowledge Reverse-Engineer. Below are real devotional samples.\n"
            "IRON LAW: NEVER quote >=8 consecutive characters from the source, NEVER retain author/ministry names or specific story details!\n"
            "De-lexicalize each sample into a pure abstract structural & craft card in CLEAN ENGLISH:\n"
            "- `id`, `cluster_id`, `arc` (3-5 discourse steps), `hook_style`, `micro_moves` (2-3 abstract craft tactics: {name, how}), "
            "`tone_fingerprint`, `constitutional_risks` (preachiness or allegorical overreach to exclude).\n\n"
            f"{items_txt}\n\n"
            'Output ONLY valid JSON: {"cards": [{"id": "...", "cluster_id": 0, "arc": [...], "hook_style": "...", '
            '"micro_moves": [{"name": "...", "how": "..."}], "tone_fingerprint": "...", "constitutional_risks": [...]}]}'
        )
        res1 = llm_json_call(p1)
        for c in res1.get("cards") or []:
            if isinstance(c, dict):
                cards.append(c)

    p2 = (
        "You are a `lamellar-pack-tacit` Native N-Language 3-Tier Pyramid Architect.\n"
        f"Synthesize {len(cards)} abstract structural cards across {len(clusters)} k-free clusters into a "
        "LANGUAGE-AGNOSTIC ENGLISH 3-tier pack (compatible with ANY target output language via `locales/{lang}.json`):\n\n"
        "1. `archetypes` (4-6 macro skeletons in clean English): `id`, `name`, `description`, `base_words` ([300, 500]), "
        "`slots` (4 required slots with `id`, `label`, `required: true`, `base_words: [min, max]`, `purpose`; last slot id MUST be `reflective_prayer`), `forbidden_moves`.\n"
        "2. `micro_moves` (16-24 cross-passage universal craft tactics in clean English — NEVER single-story fables or meta-instruction labels!): "
        "`id`, `category`, `target_slot` ('' or slot id), `when` (keys: `divine_signal`, `human_signal`, `has_tensions`, `has_historical_or_orig_term`, `has_named_entity_contrast`, `divine_bucket_in`, `human_bucket_in`, or `{}`), `instruction`, `anti_pattern`.\n"
        "3. `routing_rules`: `default_archetype`, `max_micro_moves: 3`, `rules` (5 priority rules covering Gospel Collision, Love-Only, Human-Only, Judgment, Structural/Silent).\n"
        "4. `rubric`: `dimensions` (4 evaluation dimensions in English).\n"
        "5. `locales`: object keyed by `en` and `" + source_lang + "` — each containing `lang`, `display_name`, `length_metric` ('words' or 'cjk_chars'), `length_scale` (1.0 for en, 1.65 for zh-HK), `script_guard`, `ai_cliche_blacklist`, `meta_leak_blacklist`, `constitutional_overrides`, `grounding_guards`.\n\n"
        f"## Abstract Cards ({len(cards)})\n" + json.dumps(cards, ensure_ascii=False) + "\n\n"
        'Output ONLY valid JSON: {"archetypes": [...], "micro_moves": [...], "routing_rules": {...}, "rubric": {...}, "locales": {"en": {...}, "' + source_lang + '": {...}}}'
    )
    spec = llm_json_call(p2)

    valid_arch_ids = {str(a.get("id")) for a in (spec.get("archetypes") or []) if isinstance(a, dict) and a.get("id")}
    valid_move_ids = {str(m.get("id")) for m in (spec.get("micro_moves") or []) if isinstance(m, dict) and m.get("id")}
    rr = spec.get("routing_rules") if isinstance(spec.get("routing_rules"), dict) else {}
    if rr.get("default_archetype") not in valid_arch_ids and valid_arch_ids:
        rr["default_archetype"] = sorted(valid_arch_ids)[0]
    rr["max_micro_moves"] = min(3, max(1, int(rr.get("max_micro_moves") or 3)))
    clean_rules = []
    for r in rr.get("rules") or []:
        if not isinstance(r, dict) or r.get("select") not in valid_arch_ids:
            continue
        r["preferred_moves"] = [pm for pm in (r.get("preferred_moves") or []) if pm in valid_move_ids]
        clean_rules.append(r)
    rr["rules"] = clean_rules
    spec["routing_rules"] = rr

    locales_map = spec.get("locales") if isinstance(spec.get("locales"), dict) else {}
    if "en" not in locales_map:
        locales_map["en"] = {
            "lang": "en",
            "display_name": "English",
            "length_metric": "words",
            "length_scale": 1.0,
            "script_guard": None,
            "ai_cliche_blacklist": ["In today's fast-paced world", "delve into", "tapestry"],
            "meta_leak_blacklist": ["this is only an analogy"],
            "constitutional_overrides": [{"id": "no_preachy_imperative", "patterns": ["we must ", "you must ", "you should "]}],
            "grounding_guards": {},
        }

    pack_blobs: dict[str, Any] = {
        "archetypes.yaml": {"archetypes": spec.get("archetypes") or []},
        "micro_moves.yaml": {"micro_moves": spec.get("micro_moves") or []},
        "routing_rules.yaml": rr,
        "rubric.yaml": spec.get("rubric") or {},
    }
    for lc, ldata in locales_map.items():
        pack_blobs[f"locales/{lc}.json"] = ldata

    san = sanitize_pack_data(
        pack_blobs,
        anticopy_index=anticopy_index,
        forbidden_terms=forbidden_pii_terms or ["XYZ事工", "XYZAmy", "Amy陳", "Calvin", "Ruth"],
    )

    out = Path(out_dir)
    (out / "locales").mkdir(parents=True, exist_ok=True)
    manifest = {
        "pack_id": pack_id,
        "version": "0.3.0-nlang",
        "domain": domain,
        "default_locale": "en",
        "supported_locales": sorted(locales_map.keys()),
        "fuel_adapter": "oia_v10",
        "distilled_at": datetime.date.today().isoformat(),
        "source_stats": {
            "corpus_ref": corpus_ref,
            "source_lang": source_lang,
            "cleaned_articles": cleaned_total,
            "sampled_representatives": len(sample_articles),
            "k_free_clusters": len(clusters),
            "archetypes_count": len(pack_blobs["archetypes.yaml"]["archetypes"]),
            "micro_moves_count": len(pack_blobs["micro_moves.yaml"]["micro_moves"]),
        },
        "sanitization_audit": {
            "passed": san["passed"],
            "verbatim_hits": len(san["verbatim_hits"]),
            "pii_hits": len(san["pii_hits"]),
            "reviewed_by": "pending_human_review",
        },
    }

    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "archetypes.yaml").write_text(yaml.safe_dump(pack_blobs["archetypes.yaml"], allow_unicode=True, sort_keys=False), encoding="utf-8")
    (out / "micro_moves.yaml").write_text(yaml.safe_dump(pack_blobs["micro_moves.yaml"], allow_unicode=True, sort_keys=False), encoding="utf-8")
    (out / "routing_rules.yaml").write_text(yaml.safe_dump(pack_blobs["routing_rules.yaml"], allow_unicode=True, sort_keys=False), encoding="utf-8")
    (out / "rubric.yaml").write_text(yaml.safe_dump(pack_blobs["rubric.yaml"], allow_unicode=True, sort_keys=False), encoding="utf-8")
    for lc, ldata in locales_map.items():
        (out / "locales" / f"{lc}.json").write_text(json.dumps(ldata, ensure_ascii=False, indent=2), encoding="utf-8")

    schema_errs = validate_tacit_pack_dir(out)
    return {
        "out_dir": str(out),
        "cards_count": len(cards),
        "manifest": manifest,
        "sanitization": san,
        "schema_errors": schema_errs,
    }
