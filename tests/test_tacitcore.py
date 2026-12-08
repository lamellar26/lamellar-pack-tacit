"""Comprehensive Native N-Language unit tests for lamellar-pack-tacit."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tacitcore.adapters.oia_adapter import OiaFuelAdapter
from tacitcore.anticopy import AntiCopyIndex
from tacitcore.checker import check_tacit_draft, format_bounce_feedback
from tacitcore.distiller import (
    cluster_k_free_louvain,
    parse_whatsapp_devotionals,
    sanitize_pack_data,
)
from tacitcore.router import render_tacit_prompt_block, route_fuel
from tacitcore.schema import load_tacit_pack, validate_tacit_pack_dir
import pack as tacit_pack_entry

DEMO_PACK_DIR = Path(__file__).resolve().parent.parent / "examples" / "minimal-demo-pack"


class _DummyApi:
    def __init__(self):
        self.tools = []
        self.hooks = {}
        self.commands = []

    def add_tool(self, spec, fn):
        self.tools.append((spec["function"]["name"], fn))

    def on(self, event, fn):
        self.hooks[event] = fn

    def add_command(self, name, fn, desc):
        self.commands.append((name, fn, desc))


class TestTacitCoreNLanguage(unittest.TestCase):
    def test_schema_n_language_locales_and_graceful_fallback(self):
        self.assertEqual(validate_tacit_pack_dir(DEMO_PACK_DIR), [])
        pack = load_tacit_pack(DEMO_PACK_DIR)
        self.assertEqual(pack.supported_locales, ["en", "ja", "zh-HK"])
        self.assertEqual(pack.get_locale("en")["length_metric"], "words")
        self.assertEqual(pack.get_locale("zh-HK")["length_metric"], "cjk_chars")
        self.assertEqual(pack.get_locale("zh-TW")["lang"], "zh-HK")  # prefix fallback
        self.assertEqual(pack.get_locale("ja")["length_scale"], 1.85)
        # Brand-new N-th language (Spanish) falls back gracefully without crashing
        es_loc = pack.get_locale("es")
        self.assertEqual(es_loc["lang"], "es")
        self.assertEqual(es_loc["length_metric"], "words")
        self.assertIsNone(es_loc["script_guard"])

    def test_anticopy_zero_plaintext_and_scripture_exemption(self):
        source = "當我們在人生最黑的夜裡以為自己孤立無援，卻發現神早就在暗中預備出路與保護。"
        with tempfile.TemporaryDirectory() as td:
            dbp = Path(td) / "anti_copy_index.sqlite"
            idx = AntiCopyIndex(dbp, gram_size=12)
            st = idx.build_from_texts([source], corpus_ref="unit_test")
            self.assertGreater(st["unique_shingles"], 10)
            self.assertNotIn("人生最黑的夜裡".encode("utf-8"), dbp.read_bytes())

            copied = "今天讀經時，我們在人生最黑的夜裡以為自己孤立無援，感到十分軟弱。"
            self.assertTrue(len(idx.find_overlaps(copied)) >= 1)

            verse_txt = "耶和華，耶和華，是有憐憫有恩典的神，不輕易發怒，並有豐盛的慈愛和誠實。"
            idx2 = AntiCopyIndex(Path(td) / "ac2.sqlite", gram_size=12)
            idx2.build_from_texts([verse_txt + "這是舊靈修作者自己的原創評語句子，不准被抄錄使用。"])
            self.assertEqual(idx2.find_overlaps(f"經文宣告：{verse_txt}", exempt_texts=[verse_txt]), [])
            self.assertTrue(
                len(idx2.find_overlaps(f"經文宣告：{verse_txt}這是舊靈修作者自己的原創評語句子，不准被抄錄使用。", exempt_texts=[verse_txt])) >= 1
            )

    def test_router_renders_english_core_with_locale_scaling(self):
        pack = load_tacit_pack(DEMO_PACK_DIR)
        adapter = OiaFuelAdapter()
        fuel = {
            "ref": "Exodus 34:4-7",
            "chapter": 34,
            "verses": [{"v": 6, "text": "Yahweh, Yahweh, a merciful and gracious God, slow to anger."}],
            "divine_audit": {"bucket": "explicit_love_mercy", "has_love_signal": True, "heart_summary": "Costly mercy"},
            "human_audit": {"bucket": "courageous_trust_or_worship", "has_human_signal": True, "inner_struggle_summary": "Awe"},
            "oia": {"meta": {"genre": "narrative"}, "tensions": [{"issue": "t", "positions": [{"reading": "a"}, {"reading": "b"}]}], "glossary": [{"orig": "x", "zh": "y"}], "observations": [{"point": "1"}, {"point": "2"}, {"point": "3"}], "insight": {"body": "b"}, "applications": [{"for_whom": "f", "principle": "p", "question": "q?"}]},
        }
        rt = route_fuel(pack, adapter.extract_features(fuel))
        self.assertEqual(rt["archetype_id"], "grace_meets_fragility")

        en_blk = render_tacit_prompt_block(pack, rt, lang="en")
        zh_blk = render_tacit_prompt_block(pack, rt, lang="zh-HK")
        ja_blk = render_tacit_prompt_block(pack, rt, lang="ja")
        self.assertIn("220–480 words", en_blk)
        self.assertIn("363–792 characters", zh_blk)
        self.assertIn("407–888 characters", ja_blk)
        self.assertIn("In today's fast-paced world", en_blk)
        self.assertIn("在繁忙的現代社會中", zh_blk)
        self.assertIn("現代社会において", ja_blk)
        self.assertNotIn("Sovereign Order & Rhythm", en_blk)

    def test_four_gates_english_and_chinese_and_japanese(self):
        pack = load_tacit_pack(DEMO_PACK_DIR)
        adapter = OiaFuelAdapter()
        fuel_en = {
            "ref": "Exodus 35:1-3",
            "chapter": 35,
            "verses": [{"v": 2, "text": "Six days shall work be done, but on the seventh day there shall be a holy day for you."}],
            "divine_audit": {"bucket": "sovereign_wisdom", "has_love_signal": False},
            "human_audit": {"bucket": "structural_or_non_emotional", "has_human_signal": False},
            "oia": {"meta": {"genre": "law"}, "tensions": [], "glossary": [], "observations": [], "insight": {"body": "x"}, "applications": []},
        }
        rt = route_fuel(pack, adapter.extract_features(fuel_en))

        # English bad draft triggers T1 + T2 (forced love + fake ref John 3:16) + T3 (AI cliché + preachy + meta leak)
        bad_en = {
            "hook_scene": "In today's fast-paced world, this is only an analogy about busy schedules.",
            "scripture_turn": "God loves you unconditionally no matter what, as John 3:16 teaches, so we must obey every rule.",
        }
        rep_bad = check_tacit_draft(bad_en, pack=pack, route=rt, fuel=fuel_en, lang="en", adapter=adapter)
        self.assertFalse(rep_bad["passed"])
        self.assertTrue(rep_bad["gates"]["T1_skeleton"])
        self.assertTrue(rep_bad["gates"]["T2_grounding"])
        self.assertTrue(rep_bad["gates"]["T3_style_constitution"])

        # Clean English draft passes all 4 gates!
        good_en = {
            "hook_scene": "Ordinary workdays quietly train us to measure our worth by constant output. Even when a week winds down, stopping feels risky, as though laying down our tools might cause everything we hold together to unravel before morning arrives.",
            "scripture_turn": "Six days shall work be done, but on the seventh day there shall be a holy day for you. Moses gathers the entire assembly not to suggest a wellness tip, but to deliver a clear covenant boundary that reaches straight into every household hearth. By prohibiting even kindling a fire on the Sabbath, the command turns loyalty into a concrete, verifiable rhythm: six days belong to honest labor, while the seventh hands time and daily provision back to the Sovereign Creator who sustains His people.",
            "reflective_prayer": "Where in your weekly routine does a quiet fear of losing control keep you lighting small fires on the day meant for sacred rest? Lord, teach us to work faithfully in the six days you give and to lay down our labor calmly on the seventh, trusting that our lives rest in your steady sovereignty. Amen.",
        }
        rep_ok = check_tacit_draft(good_en, pack=pack, route=rt, fuel=fuel_en, lang="en", adapter=adapter)
        self.assertTrue(rep_ok["passed"], f"Expected EN pass, got: {rep_ok['errors']}")

        # Japanese locale catches Japanese preachy/cliché phrases!
        bad_ja = {
            "hook_scene": "現代社会において、私たちは毎日忙しく働いています。",
            "scripture_turn": "これは単なる例えにすぎません。私たちは必ず従ってください。安息を守らなければなりません。",
            "reflective_prayer": "今日どの習慣を手放しますか？主よ、静かな安息を教えてください。アーメン。",
        }
        rep_ja = check_tacit_draft(bad_ja, pack=pack, route=rt, fuel=fuel_en, lang="ja", adapter=adapter)
        self.assertFalse(rep_ja["passed"])
        self.assertTrue(any("現代社会において" in e for e in rep_ja["gates"]["T3_style_constitution"]))
        self.assertTrue(any("必ず従ってください" in e for e in rep_ja["gates"]["T3_style_constitution"]))

    def test_whatsapp_parser_kfree_louvain_and_sanitizer(self):
        wa_sample = (
            "4/8/2020 09:37 - XYZAmy陳: 早晨，請問收到問卷調查嗎？https://forms.gle/abc\n"
            "4/8/2020 09:51 - XYZAmy陳: 2020年08月03日\n早晨☁早餐🍜\n"
            + "這是一篇第一段獨立靈修內容，講述在日常生活的試煉與等待裡，如何看見經文細微的轉折與恩典，而不是急於用表面標準論斷處境。" * 4
            + "\n🛐~~~🛐\n"
            + "這是同一天第二段獨立默想文章，聚焦於詩篇作者在人際失落之中，如何從倚靠有限的人轉向仰望永恆信實的創造主，並以誠實祈禱作結。" * 4
            + "\n5/8/2020 08:17 - XYZAmy陳: <媒體已略去>\n"
        )
        arts, stats = parse_whatsapp_devotionals(wa_sample, min_chars=120)
        self.assertEqual(len(arts), 2)
        self.assertEqual(stats["skipped"]["media"], 1)

        rng = np.random.default_rng(7)
        c1 = np.tile([1.0, 0.0, 0.0, 0.0], (8, 1)) + rng.normal(0, 0.05, (8, 4))
        c2 = np.tile([0.0, 1.0, 0.0, 0.0], (8, 1)) + rng.normal(0, 0.05, (8, 4))
        emb = np.vstack([c1, c2])
        emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        self.assertEqual(len(cluster_k_free_louvain(emb, k_neighbors=5, min_sim=0.5)), 2)

        with tempfile.TemporaryDirectory() as td:
            idx = AntiCopyIndex(Path(td) / "ac.sqlite")
            idx.build_from_texts([arts[0]["text"]])
            bad_spec = {"archetypes.yaml": {"note": "contact test@example.com or XYZ事工 講述在日常生活的試煉與等待裡如何看見經文細微的轉折"}}
            san = sanitize_pack_data(bad_spec, anticopy_index=idx, forbidden_terms=["XYZ事工"])
            self.assertFalse(san["passed"])
            self.assertTrue(len(san["verbatim_hits"]) >= 1)
            self.assertTrue(len(san["pii_hits"]) >= 2)

    def test_lamellar_pack_registration_contract(self):
        api = _DummyApi()
        tacit_pack_entry.register(api)
        self.assertEqual({t[0] for t in api.tools}, {"tacit_inspect_pack", "tacit_route", "tacit_check"})
        self.assertEqual(set(api.hooks.keys()), {"before_task", "before_delivery", "after_delivery"})
        self.assertEqual(api.commands[0][0], "tacit")


if __name__ == "__main__":
    unittest.main()
