"""CPU unit tests for speculative token map building, validation, and loading."""

from __future__ import annotations

import base64
import io
import json
import os
import tempfile
import unittest
import warnings
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_utils import load_token_map
from sglang.srt.speculative.token_map import (
    _TOKENIZER_ALLOW_PATTERNS,
    _iter_corpus_texts,
    _resolve_model_dir,
    build_token_map,
    classify_token_script,
    count_corpus_tokens,
    load_vocab_entries,
)
from sglang.srt.speculative.token_map import main as token_map_main
from sglang.srt.speculative.token_map import (
    parse_script_min_ratios,
    save_token_map,
    select_token_map,
    summarize_token_map,
    validate_token_map,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# Independent hardcoded GPT-2 ByteLevel reference encodings (NOT derived from
# the implementation under test).
_HARDCODED_GPT2_BYTE_LEVEL_TOKENS = {
    "的": "çļĦ",  # UTF-8 E7 9A 84
    "一": "ä¸Ģ",  # UTF-8 E4 B8 80
    "不": "ä¸į",  # UTF-8 E4 B8 8D
    "是": "æĺ¯",  # UTF-8 E6 98 AF
    "人": "äºº",  # UTF-8 E4 BA BA
    "中": "ä¸Ń",  # UTF-8 E4 B8 AD
    "文": "æĸĩ",  # UTF-8 E6 96 87
    "大": "å¤§",  # UTF-8 E5 A4 A7
    " hello": "Ġhello",
    " world": "Ġworld",
    "\n": "Ċ",
    " ": "Ġ",
}


def _make_epoch_split_tiktoken_dir(
    root: str, *, include_pretokenize_regex: bool = True
) -> str:
    """Create a synthetic epoch-split tiktoken model directory.

    Layout mirrors real multi-epoch multilingual BPE tokenizers:
      0..255      : 256 single-byte tokens
      256..261    : 6 fullwidth CJK punctuation tokens (must NOT count as Han)
      262..999    : ASCII tokens
      1000..1003  : 4 invalid 2-byte UTF-8 prefixes (incl. 0xE4 0xB8)
      1004..1499  : 496 Han ideograph tokens (ID-ordered)
      1500..1519  : 20 Kana tokens
      1520..1539  : 20 Hangul tokens
      1540..1559  : 20 Cyrillic tokens
      1560..1579  : 20 Arabic tokens
      1580..1599  : 20 Latin-Ext tokens
      1600..1605  : 6 defined special/control tokens (incl. special=False FIM)
      1606..1625  : 20 reserved/unused special tokens
      1626..1659  : 34 padded vocab_size rows
    """
    lines = []
    for byte_val in range(256):
        b64 = base64.b64encode(bytes([byte_val])).decode("ascii")
        lines.append(f"{b64} {byte_val}")

    punct_tokens = ["，", "。", "）", "（", "！", "？"]
    for offset, punct in enumerate(punct_tokens):
        tid = 256 + offset
        lines.append(f"{base64.b64encode(punct.encode('utf-8')).decode('ascii')} {tid}")

    for tid in range(256 + len(punct_tokens), 1000):
        raw = f"tok_{tid}".encode("ascii")
        lines.append(f"{base64.b64encode(raw).decode('ascii')} {tid}")

    for offset in range(4):
        raw = bytes([0xE4, 0xB8 + offset])
        lines.append(f"{base64.b64encode(raw).decode('ascii')} {1000 + offset}")

    for offset in range(496):
        ch = chr(0x4E00 + offset)
        raw = ch.encode("utf-8")
        lines.append(f"{base64.b64encode(raw).decode('ascii')} {1004 + offset}")

    for offset in range(20):
        lines.append(
            f"{base64.b64encode(chr(0x3042 + offset).encode('utf-8')).decode('ascii')} {1500 + offset}"
        )
    for offset in range(20):
        lines.append(
            f"{base64.b64encode(chr(0xAC00 + offset).encode('utf-8')).decode('ascii')} {1520 + offset}"
        )
    for offset in range(20):
        lines.append(
            f"{base64.b64encode(chr(0x0410 + offset).encode('utf-8')).decode('ascii')} {1540 + offset}"
        )
    for offset in range(20):
        lines.append(
            f"{base64.b64encode(chr(0x0627 + offset).encode('utf-8')).decode('ascii')} {1560 + offset}"
        )
    for offset in range(20):
        lines.append(
            f"{base64.b64encode(chr(0x00C0 + offset).encode('utf-8')).decode('ascii')} {1580 + offset}"
        )

    with open(os.path.join(root, "tiktoken.model"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    with open(os.path.join(root, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(
            {
                "text_config": {
                    "vocab_size": 1660,
                    "bos_token_id": 1600,
                }
            },
            fh,
        )

    # generation_config.json with list-valued eos_token_id including a gen-only ID (1605).
    with open(
        os.path.join(root, "generation_config.json"), "w", encoding="utf-8"
    ) as fh:
        json.dump({"eos_token_id": [1600, 1602, 1605]}, fh)

    added_decoder = {
        "1600": {"content": "<|endoftext|>", "special": True},
        "1601": {"content": "<|im_start|>", "special": True},
        "1602": {"content": "<|im_end|>", "special": True},
        "1603": {"content": "<think>", "special": False},
        "1604": {"content": "<|fim_prefix|>", "special": False},
    }
    for offset in range(20):
        added_decoder[str(1606 + offset)] = {
            "content": f"<|reserved_token_{offset}|>",
            "special": True,
        }
    tok_cfg = {"added_tokens_decoder": added_decoder}
    if include_pretokenize_regex:
        tok_cfg["pretokenize_regex"] = r"\S+|\s+"
    with open(os.path.join(root, "tokenizer_config.json"), "w", encoding="utf-8") as fh:
        json.dump(tok_cfg, fh)

    return root


class TestScriptClassifier(CustomTestCase):
    def test_unicode_script_buckets_and_exact_boundaries(self):
        self.assertEqual(classify_token_script(b"hello_123"), "ascii")
        # Assigned Han: Unified, U+3007 (〇), Ext-A, Compat, Ext-B, Ext-C (U+2B73A),
        # Ext-E (U+2CEAD), Ext-G, Ext-I, Ext-J (U+323B0).
        for ch in (
            "的",
            "\u3007",
            "㐀",
            "豈",
            "𠀀",
            "\U0002b73a",
            "\U0002cead",
            "\U00030000",
            "\U0002ebf0",
            "\U000323b0",
        ):
            self.assertEqual(
                classify_token_script(ch.encode("utf-8")), "cjk", msg=repr(ch)
            )
        # Unassigned gaps (U+FA6E, U+2A6E0, U+2FA1E, U+1B123, U+1DF1F) must be "other".
        for ch in ("\ufa6e", "\U0002a6e0", "\U0002fa1e", "\U0001b123", "\U0001df1f"):
            self.assertEqual(
                classify_token_script(ch.encode("utf-8")), "other", msg=repr(ch)
            )
        # Fullwidth CJK punctuation and Katakana middle dot (U+30FB) are "other".
        for ch in (")，", "。", "\u30fb"):
            self.assertEqual(
                classify_token_script(ch.encode("utf-8")), "other", msg=repr(ch)
            )
        # Kana includes Hiragana, Katakana, halfwidth Katakana (ｶ U+FF76), and Kana Ext (U+1B132).
        for ch in ("あいう", "アイウ", "\uff76", "\U0001b132"):
            self.assertEqual(
                classify_token_script(ch.encode("utf-8")), "kana", msg=repr(ch)
            )
        # Latin-Ext includes Latin Extended-G (U+1DF00, U+1DF2A) and excludes math ×, ÷.
        self.assertEqual(classify_token_script("café".encode("utf-8")), "latin_ext")
        self.assertEqual(
            classify_token_script("\U0001df00".encode("utf-8")), "latin_ext"
        )
        self.assertEqual(
            classify_token_script("\U0001df2a".encode("utf-8")), "latin_ext"
        )
        self.assertEqual(classify_token_script("\u00d7".encode("utf-8")), "other")
        self.assertEqual(classify_token_script("\u00f7".encode("utf-8")), "other")
        # Other non-Han scripts.
        self.assertEqual(classify_token_script("한국어".encode("utf-8")), "hangul")
        self.assertEqual(classify_token_script("Привет".encode("utf-8")), "cyrillic")
        self.assertEqual(classify_token_script("العربية".encode("utf-8")), "arabic")
        self.assertEqual(classify_token_script("ภาษาไทย".encode("utf-8")), "thai")
        self.assertEqual(classify_token_script("हिन्दी".encode("utf-8")), "devanagari")
        # Strict UTF-8 rejects partial/invalid bytes even when mixed with valid Han.
        self.assertEqual(classify_token_script(b"\xe4\xb8"), "partial_utf8")
        self.assertEqual(classify_token_script(b"\xff"), "partial_utf8")
        self.assertEqual(
            classify_token_script("的".encode("utf-8") + b"\xff"), "partial_utf8"
        )
        self.assertEqual(classify_token_script(b""), "other")


class TestBuildTokenMapFormats(CustomTestCase):
    def test_epoch_split_tiktoken_presets_and_specials(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _make_epoch_split_tiktoken_dir(tmpdir)
            vocab = load_vocab_entries(tmpdir)
            self.assertEqual(vocab.vocab_size, 1660)
            self.assertEqual(vocab.source_format, "tiktoken.model")
            self.assertEqual(len(vocab.single_byte_ids), 256)
            # Includes generation_config-only EOS (1605) and bracketed special=False FIM (1604).
            self.assertEqual(
                set(vocab.special_ids), {1600, 1601, 1602, 1603, 1604, 1605}
            )
            self.assertEqual(vocab.placeholder_ids, frozenset(range(1606, 1626)))

            # Preset "none": pure ID-order prefix + defined specials + single bytes; 0 Han.
            map_none = select_token_map(vocab, 600)
            self.assertEqual(map_none.shape, (600,))
            self.assertEqual(map_none.dtype, torch.int64)
            ids_none = set(map_none.tolist())
            self.assertTrue(set(range(1600, 1606)).issubset(ids_none))
            self.assertTrue(ids_none.isdisjoint(range(1606, 1660)))
            self.assertEqual(sum(1 for tid in ids_none if 1004 <= tid < 1500), 0)

            # Preset "bilingual-zh": best-effort 25% Han floor over remaining slots.
            map_bi = build_token_map(tmpdir, 600, preset="bilingual-zh")
            self.assertEqual(map_bi.shape, (600,))
            self.assertEqual(map_bi.tolist(), sorted(map_bi.tolist()))
            ids_bi = set(map_bi.tolist())
            self.assertTrue(set(range(256)).issubset(ids_bi))
            self.assertTrue({1600, 1601, 1602, 1603, 1604, 1605}.issubset(ids_bi))
            self.assertTrue(ids_bi.isdisjoint(range(1606, 1660)))
            rem = 600 - 256 - 6
            expected_cjk_floor = int(rem * 0.25)
            selected_cjk = sorted(tid for tid in ids_bi if 1004 <= tid < 1500)
            self.assertEqual(len(selected_cjk), expected_cjk_floor)
            self.assertEqual(selected_cjk, list(range(1004, 1004 + expected_cjk_floor)))
            self.assertTrue(ids_bi.isdisjoint(range(1000, 1004)))

            # Preset "multilingual": guarantees floors across all configured scripts.
            map_ml = build_token_map(tmpdir, 600, preset="multilingual")
            stats_ml = summarize_token_map(
                map_ml,
                vocab,
                script_min_ratios=parse_script_min_ratios("multilingual"),
            )
            self.assertEqual(stats_ml["selected_size"], 600)
            for script, info in stats_ml["script_floors"].items():
                self.assertEqual(info["shortfall"], 0, msg=f"Shortfall on {script}")
                self.assertGreaterEqual(info["achieved"], info["requested"])

            # --include-reserved-specials retains reserved tokens.
            vocab_res = load_vocab_entries(tmpdir, include_reserved_specials=True)
            self.assertIn(1606, vocab_res.special_ids)

            # sort_ids=False keeps priority order (specials first, not sorted ascending).
            map_unsorted = select_token_map(
                vocab, 600, script_min_ratios={"cjk": 0.25}, sort_ids=False
            )
            self.assertEqual(map_unsorted[0].item(), 1600)
            self.assertNotEqual(map_unsorted.tolist(), sorted(map_unsorted.tolist()))

    def test_added_tokens_special_flag_null_entries_and_anchored_placeholders(self):
        """Ordinary special=False words are kept as VocabEntry; null entries ignored."""
        with tempfile.TemporaryDirectory() as tmpdir:
            lines = [
                f"{base64.b64encode(f'w{i}'.encode('ascii')).decode('ascii')} {i}"
                for i in range(40)
            ]
            with open(
                os.path.join(tmpdir, "tiktoken.model"), "w", encoding="utf-8"
            ) as fh:
                fh.write("\n".join(lines) + "\n")
            with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as fh:
                json.dump({"vocab_size": 50, "eos_token_id": 40}, fh)
            with open(
                os.path.join(tmpdir, "tokenizer_config.json"), "w", encoding="utf-8"
            ) as fh:
                json.dump(
                    {
                        "added_tokens_decoder": {
                            "40": {"content": "<|endoftext|>", "special": True},
                            "41": {"content": "<|fim_prefix|>", "special": False},
                            "42": {"content": "unreserved", "special": False},
                            "43": {"content": "unused", "special": False},
                            "44": {"content": "<|reserved_token_0|>", "special": True},
                            "45": None,
                            "46": {"content": None, "special": True},
                            "47": {"content": "[draft]", "special": False},
                            "48": {"content": "", "special": False},
                        }
                    },
                    fh,
                )

            vocab = load_vocab_entries(tmpdir)
            self.assertEqual(set(vocab.special_ids), {40, 41})
            self.assertEqual(vocab.placeholder_ids, frozenset({44}))
            # Ordinary words "unreserved" (42), "unused" (43), and non-special "[draft]" (47)
            # remain normal VocabEntry items (not promoted to mandatory specials).
            self.assertIn(42, vocab.entries)
            self.assertEqual(vocab.entries[42].script, "ascii")
            self.assertIn(43, vocab.entries)
            self.assertEqual(vocab.entries[43].script, "ascii")
            self.assertIn(47, vocab.entries)
            self.assertNotIn(47, vocab.special_ids)
            # Empty string (48) and null/malformed decoder entries (45, 46) are excluded.
            self.assertNotIn(45, vocab.special_ids)
            self.assertNotIn(46, vocab.special_ids)
            self.assertNotIn(48, vocab.special_ids)
            self.assertNotIn(48, vocab.entries)

    def test_no_backfill_of_excluded_placeholders_or_empty_holes(self):
        """Oversized target_size must fail instead of pulling in placeholders/holes."""
        with tempfile.TemporaryDirectory() as tmpdir:
            lines = [
                f"{base64.b64encode(b'a').decode('ascii')} 0",
                f"{base64.b64encode(b'b').decode('ascii')} 3",
            ]
            with open(
                os.path.join(tmpdir, "tiktoken.model"), "w", encoding="utf-8"
            ) as fh:
                fh.write("\n".join(lines) + "\n")
            with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as fh:
                json.dump({"vocab_size": 10}, fh)
            with open(
                os.path.join(tmpdir, "tokenizer_config.json"), "w", encoding="utf-8"
            ) as fh:
                json.dump(
                    {
                        "added_tokens_decoder": {
                            "1": {"content": "<|reserved_token_0|>", "special": True},
                            "4": {"content": "<|im_end|>", "special": True},
                        }
                    },
                    fh,
                )

            vocab = load_vocab_entries(tmpdir)
            # Only IDs {0, 3, 4} are eligible (1 is excluded placeholder; 2, 5..9 are holes).
            ok_map = select_token_map(vocab, 3)
            self.assertEqual(ok_map.tolist(), [0, 3, 4])

            with self.assertRaisesRegex(ValueError, "eligible"):
                select_token_map(vocab, 4)

    def test_jointly_trained_byte_level_tokenizer_json_zero_overallocation(self):
        """Hardcoded ByteLevel literals; jointly-trained vocab gets zero distortion."""
        with tempfile.TemporaryDirectory() as tmpdir:
            han_encoded = [
                _HARDCODED_GPT2_BYTE_LEVEL_TOKENS[ch]
                for ch in ("的", "一", "不", "是", "人", "中", "文", "大")
            ]
            vocab_dict = {
                "<｜begin▁of▁sentence｜>": 0,
                "<｜end▁of▁sentence｜>": 1,
                _HARDCODED_GPT2_BYTE_LEVEL_TOKENS[" hello"]: 2,
                _HARDCODED_GPT2_BYTE_LEVEL_TOKENS[" world"]: 3,
                _HARDCODED_GPT2_BYTE_LEVEL_TOKENS["\n"]: 4,
            }
            # Interleave 30% hardcoded ByteLevel Han + 70% ByteLevel ASCII across IDs 5..104.
            han_i = 0
            for tid in range(5, 105):
                if tid % 10 < 3:
                    piece = han_encoded[han_i % len(han_encoded)] + f"t{tid}"
                    han_i += 1
                else:
                    piece = f"Ġw{tid}"
                vocab_dict[piece] = tid

            added_tokens = [
                {"id": 0, "content": "<｜begin▁of▁sentence｜>", "special": True},
                {"id": 1, "content": "<｜end▁of▁sentence｜>", "special": True},
                {"id": 160, "content": "<｜Assistant｜>", "special": True},
            ]
            for offset in range(50):
                added_tokens.append(
                    {
                        "id": 105 + offset,
                        "content": f"<｜place▁holder▁no▁{offset}｜>",
                        "special": True,
                    }
                )

            with open(
                os.path.join(tmpdir, "tokenizer.json"), "w", encoding="utf-8"
            ) as fh:
                json.dump(
                    {
                        "version": "1.0",
                        "decoder": {"type": "ByteLevel"},
                        "added_tokens": added_tokens,
                        "model": {"type": "BPE", "vocab": vocab_dict, "merges": []},
                    },
                    fh,
                )
            with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as fh:
                json.dump({"vocab_size": 170, "bos_token_id": 0, "eos_token_id": 1}, fh)

            vocab = load_vocab_entries(tmpdir)
            self.assertEqual(vocab.source_format, "tokenizer.json(BPE)")
            self.assertEqual(vocab.entries[2].raw_bytes, b" hello")
            self.assertEqual(vocab.entries[2].script, "ascii")
            self.assertEqual(vocab.entries[4].raw_bytes, b"\n")
            self.assertIn(4, vocab.single_byte_ids)
            self.assertEqual(vocab.entries[10].script, "cjk")
            self.assertEqual(set(vocab.special_ids), {0, 1, 160})
            self.assertEqual(len(vocab.placeholder_ids), 50)

            map_none = select_token_map(vocab, 60, include_bytes=False)
            map_bi = select_token_map(
                vocab, 60, script_min_ratios={"cjk": 0.25}, include_bytes=False
            )
            # Top-60 already exceeds 25% Han -> minimum floor causes zero distortion.
            torch.testing.assert_close(map_bi, map_none)
            self.assertTrue(set(map_bi.tolist()).isdisjoint(range(105, 155)))
            self.assertIn(160, set(map_bi.tolist()))

    def test_gpt2_byte_level_vocab_json_hardcoded_literals(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            vocab_dict = {
                _HARDCODED_GPT2_BYTE_LEVEL_TOKENS[" "]: 0,
                _HARDCODED_GPT2_BYTE_LEVEL_TOKENS["\n"]: 1,
                _HARDCODED_GPT2_BYTE_LEVEL_TOKENS[" hello"]: 2,
                _HARDCODED_GPT2_BYTE_LEVEL_TOKENS[" world"]: 3,
            }
            for tid in range(4, 40):
                vocab_dict[f"Ġen{tid}"] = tid
            for offset, ch in enumerate(
                ("的", "一", "不", "是", "人", "中", "文", "大")
            ):
                vocab_dict[_HARDCODED_GPT2_BYTE_LEVEL_TOKENS[ch]] = 40 + offset

            with open(os.path.join(tmpdir, "vocab.json"), "w", encoding="utf-8") as fh:
                json.dump(vocab_dict, fh)
            with open(os.path.join(tmpdir, "config.json"), "w", encoding="utf-8") as fh:
                json.dump({"vocab_size": 55, "eos_token_id": 50}, fh)
            with open(
                os.path.join(tmpdir, "tokenizer_config.json"), "w", encoding="utf-8"
            ) as fh:
                json.dump(
                    {
                        "added_tokens_decoder": {
                            "50": {"content": "<|im_end|>", "special": True}
                        }
                    },
                    fh,
                )

            vocab = load_vocab_entries(tmpdir)
            self.assertEqual(vocab.source_format, "vocab.json")
            self.assertEqual(vocab.entries[40].raw_bytes, "的".encode("utf-8"))
            self.assertEqual(vocab.entries[40].script, "cjk")

            token_map = select_token_map(vocab, 25, script_min_ratios={"cjk": 0.25})
            ids = set(token_map.tolist())
            self.assertTrue({0, 1, 50}.issubset(ids))
            rem = 25 - 3
            cjk_count = sum(1 for tid in ids if 40 <= tid < 48)
            self.assertEqual(cjk_count, int(rem * 0.25))

    def test_sentencepiece_bpe_replace_byte_fallback_and_non_fallback_gating(self):
        """Sequence(Replace('▁',' '), ByteFallback) decodes '▁hello' as ascii; non-ByteFallback keeps '<0x41>' literal."""
        with tempfile.TemporaryDirectory() as tmpdir:
            sp_dir = os.path.join(tmpdir, "sp_bpe")
            os.makedirs(sp_dir)
            with open(
                os.path.join(sp_dir, "tokenizer.json"), "w", encoding="utf-8"
            ) as fh:
                json.dump(
                    {
                        "version": "1.0",
                        "decoder": {
                            "type": "Sequence",
                            "decoders": [
                                {
                                    "type": "Replace",
                                    "pattern": {"String": "\u2581"},
                                    "content": " ",
                                },
                                {"type": "ByteFallback"},
                                {"type": "Fuse"},
                            ],
                        },
                        "model": {
                            "type": "BPE",
                            "byte_fallback": True,
                            "vocab": {
                                "<0x41>": 0,
                                "\u2581hello": 1,
                                "\u2581的": 2,
                            },
                            "merges": [],
                        },
                    },
                    fh,
                )
            sp_vocab = load_vocab_entries(sp_dir)
            self.assertEqual(sp_vocab.entries[0].raw_bytes, b"A")
            self.assertIn(0, sp_vocab.single_byte_ids)
            self.assertEqual(sp_vocab.entries[1].raw_bytes, b" hello")
            self.assertEqual(sp_vocab.entries[1].script, "ascii")
            self.assertEqual(sp_vocab.entries[2].script, "cjk")

            # Without ByteFallback, literal "<0x41>" must NOT become a 1-byte token.
            plain_dir = os.path.join(tmpdir, "plain_bpe")
            os.makedirs(plain_dir)
            with open(
                os.path.join(plain_dir, "tokenizer.json"), "w", encoding="utf-8"
            ) as fh:
                json.dump(
                    {
                        "version": "1.0",
                        "decoder": None,
                        "model": {
                            "type": "BPE",
                            "byte_fallback": False,
                            "vocab": {"<0x41>": 0, "hello": 1},
                            "merges": [],
                        },
                    },
                    fh,
                )
            plain_vocab = load_vocab_entries(plain_dir)
            self.assertEqual(plain_vocab.entries[0].raw_bytes, b"<0x41>")
            self.assertNotIn(0, plain_vocab.single_byte_ids)

    def test_sentencepiece_unigram_ranking_by_log_prob(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            unigram_vocab = [
                ["<unk>", 0.0],
                ["<s>", 0.0],
                ["</s>", 0.0],
                ["<0x00>", 0.0],
                ["<0x01>", 0.0],
                ["<extra_id_0>", 0.0],
            ]
            for i in range(50):
                unigram_vocab.append([f"\u2581rare{i}", -20.0 + i * 0.1])
            for i in range(50):
                unigram_vocab.append([f"\u2581common{i}", -2.0 - i * 0.1])
            for i in range(20):
                unigram_vocab.append([chr(0x4E00 + i), -3.0 - i * 1.0])

            with open(
                os.path.join(tmpdir, "tokenizer.json"), "w", encoding="utf-8"
            ) as fh:
                json.dump(
                    {
                        "version": "1.0",
                        "decoder": {"type": "Metaspace"},
                        "added_tokens": [
                            {"id": 1, "content": "<s>", "special": True},
                            {"id": 2, "content": "</s>", "special": True},
                        ],
                        "model": {"type": "Unigram", "vocab": unigram_vocab},
                    },
                    fh,
                )

            vocab = load_vocab_entries(tmpdir)
            self.assertEqual(vocab.source_format, "tokenizer.json(Unigram)")
            self.assertIn(3, vocab.single_byte_ids)
            self.assertIn(4, vocab.single_byte_ids)
            self.assertIn(5, vocab.placeholder_ids)
            self.assertEqual(vocab.entries[56].script, "ascii")
            self.assertEqual(vocab.entries[106].script, "cjk")

            token_map = select_token_map(vocab, 30, include_bytes=True)
            ids = set(token_map.tolist())
            self.assertTrue({1, 2, 3, 4}.issubset(ids))
            self.assertNotIn(5, ids)
            self.assertTrue(set(range(56, 70)).issubset(ids))
            self.assertNotIn(6, ids)

    def test_cold_hub_allowlist_includes_bert_tekken_and_sentencepiece_files(self):
        for expected in (
            "tekken.json",
            "vocab.txt",
            "spiece.model",
            "sentencepiece.bpe.model",
            "*.spm",
        ):
            self.assertIn(expected, _TOKENIZER_ALLOW_PATTERNS)

        # _resolve_model_dir accepts explicit hf://<repo> for unnamespaced models too.
        with mock.patch(
            "huggingface_hub.snapshot_download", return_value="/tmp/mock_dir"
        ) as mock_snap:
            self.assertEqual(_resolve_model_dir("hf://example-model"), "/tmp/mock_dir")
            mock_snap.assert_called_once()
            self.assertEqual(mock_snap.call_args.args[0], "example-model")


class TestCorpusAndHybridModes(CustomTestCase):
    def test_corpus_parsing_hybrid_backfill_and_strict_sample_cap(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _make_epoch_split_tiktoken_dir(tmpdir)
            txt_path = os.path.join(tmpdir, "sample.txt")
            with open(txt_path, "w", encoding="utf-8") as fh:
                fh.write("alpha beta\ngamma delta\n")

            jsonl_path = os.path.join(tmpdir, "chat.jsonl")
            with open(jsonl_path, "w", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "messages": [
                                {"role": "user", "content": "alpha"},
                                {"role": "assistant", "content": "epsilon"},
                            ]
                        }
                    )
                    + "\n"
                )
                fh.write(
                    json.dumps(
                        {
                            "conversations": [
                                {"from": "human", "value": "zeta"},
                            ]
                        }
                    )
                    + "\n"
                )

            word_to_id = {
                "alpha": 900,
                "beta": 901,
                "gamma": 902,
                "delta": 903,
                "epsilon": 904,
                "zeta": 905,
            }

            def fake_encode(text: str):
                return [word_to_id[w] for w in text.split() if w in word_to_id]

            counts = count_corpus_tokens(
                tmpdir,
                corpus_paths=[txt_path, jsonl_path],
                encode_fn=fake_encode,
            )
            self.assertEqual(counts[900], 2)
            self.assertEqual(set(counts.keys()), {900, 901, 902, 903, 904, 905})

            # Strict max_samples stops BEFORE touching subsequent missing file or HF dataset.
            one_line = os.path.join(tmpdir, "one.txt")
            with open(one_line, "w", encoding="utf-8") as fh:
                fh.write("alpha beta\n")
            counts_capped = count_corpus_tokens(
                tmpdir,
                corpus_paths=[one_line, os.path.join(tmpdir, "must_not_open.txt")],
                hf_dataset="example/must-not-load",
                max_samples=1,
                encode_fn=fake_encode,
            )
            self.assertEqual(set(counts_capped.keys()), {900, 901})

            # Hybrid mode preserves observed tokens, guarantees 25% Han floor, backfills to 600.
            vocab = load_vocab_entries(tmpdir)
            token_map = build_token_map(
                tmpdir,
                600,
                preset="bilingual-zh",
                corpus_paths=[txt_path, jsonl_path],
                encode_fn=fake_encode,
            )
            ids = set(token_map.tolist())
            self.assertEqual(len(ids), 600)
            self.assertTrue({900, 901, 902, 903, 904, 905}.issubset(ids))
            rem = 600 - 256 - 6
            self.assertEqual(
                sum(1 for tid in ids if 1004 <= tid < 1500), int(rem * 0.25)
            )
            stats = summarize_token_map(token_map, vocab, token_counts=counts)
            self.assertAlmostEqual(stats["corpus_token_coverage"], 1.0)

            # Explicit --text-field extraction + authoritative tiktoken encoder (pretokenize_regex).
            custom_jsonl = os.path.join(tmpdir, "custom.jsonl")
            with open(custom_jsonl, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"custom_body": "\u4e00 ab"}) + "\n")
            auto_counts = count_corpus_tokens(
                tmpdir,
                corpus_paths=[custom_jsonl],
                text_field="custom_body",
            )
            self.assertEqual(auto_counts[1004], 1)
            self.assertEqual(auto_counts[ord("a")], 1)
            self.assertEqual(auto_counts[ord("b")], 1)

            # Misspelled --text-field yielding 0 tokens must raise ValueError.
            with self.assertRaisesRegex(ValueError, "0 tokens"):
                count_corpus_tokens(
                    tmpdir,
                    corpus_paths=[custom_jsonl],
                    text_field="nonexistent_field",
                )

    def test_dual_file_id_space_alignment_and_single_hub_resolution(self):
        """Dual tiktoken.model + tokenizer.json rejects conflicts and matches serving ID space when agreeing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # 1) Conflicting tokenizer.json + tiktoken.model MUST raise ValueError.
            conflict_dir = os.path.join(tmpdir, "conflict")
            os.makedirs(conflict_dir)
            _make_epoch_split_tiktoken_dir(conflict_dir, include_pretokenize_regex=True)
            with open(
                os.path.join(conflict_dir, "tokenizer.json"), "w", encoding="utf-8"
            ) as fh:
                json.dump(
                    {
                        "version": "1.0",
                        "model": {
                            "type": "WordLevel",
                            "vocab": {"[UNK]": 0, "\u4e00": 1},
                            "unk_token": "[UNK]",
                        },
                    },
                    fh,
                )
            with self.assertRaisesRegex(ValueError, "Conflicting tokenizer.json"):
                load_vocab_entries(conflict_dir)

            # 2) Agreeing tokenizer.json + tiktoken.model succeeds using tokenizer.json
            #    (matching serving AutoTokenizer), and _resolve_model_dir runs once.
            agree_dir = os.path.join(tmpdir, "agree")
            os.makedirs(agree_dir)
            with open(
                os.path.join(agree_dir, "tiktoken.model"), "w", encoding="utf-8"
            ) as fh:
                fh.write(f"{base64.b64encode(b'hello').decode()} 0\n")
                fh.write(f"{base64.b64encode(b'world').decode()} 1\n")
                fh.write(f"{base64.b64encode(b'other').decode()} 2\n")
            with open(
                os.path.join(agree_dir, "tokenizer.json"), "w", encoding="utf-8"
            ) as fh:
                json.dump(
                    {
                        "version": "1.0",
                        "pre_tokenizer": {"type": "Whitespace"},
                        "model": {
                            "type": "WordLevel",
                            "vocab": {"hello": 0, "world": 1, "other": 2},
                            "unk_token": "other",
                        },
                    },
                    fh,
                )
            corpus_txt = os.path.join(tmpdir, "c.txt")
            with open(corpus_txt, "w", encoding="utf-8") as fh:
                fh.write("hello world\n")

            with mock.patch(
                "sglang.srt.speculative.token_map._resolve_model_dir",
                return_value=agree_dir,
            ) as mock_resolve:
                token_map = build_token_map(
                    agree_dir,
                    2,
                    corpus_paths=[corpus_txt],
                )
                mock_resolve.assert_called_once()
            self.assertEqual(token_map.tolist(), [0, 1])

            # 3) Standalone tiktoken corpus encoder uses FULL unfiltered ranks
            #    so excluded placeholder pieces (e.g. <unused0>) do NOT fragment into bytes.
            tk_only_dir = os.path.join(tmpdir, "tk_only")
            os.makedirs(tk_only_dir)
            tk_lines = [
                f"{base64.b64encode(bytes([b])).decode()} {b}" for b in range(256)
            ]
            # Add chain of merges for "<unused0>" and final placeholder token at ID 300.
            piece = b"<unused0>"
            for k in range(2, len(piece)):
                tk_lines.append(f"{base64.b64encode(piece[:k]).decode()} {256 + k - 2}")
            tk_lines.append(f"{base64.b64encode(piece).decode()} 300")
            with open(
                os.path.join(tk_only_dir, "tiktoken.model"), "w", encoding="utf-8"
            ) as fh:
                fh.write("\n".join(tk_lines) + "\n")
            with open(
                os.path.join(tk_only_dir, "tokenizer_config.json"),
                "w",
                encoding="utf-8",
            ) as fh:
                json.dump(
                    {
                        "pretokenize_regex": r"\S+|\s+",
                        "added_tokens_decoder": {
                            "300": {"content": "<unused0>", "special": True}
                        },
                    },
                    fh,
                )
            u_txt = os.path.join(tmpdir, "unused.txt")
            with open(u_txt, "w", encoding="utf-8") as fh:
                fh.write("<unused0>\n")
            tk_counts = count_corpus_tokens(tk_only_dir, corpus_paths=[u_txt])
            # Encoded as single token 300, NOT split into 9 separate ASCII byte tokens!
            self.assertEqual(tk_counts[300], 1)
            self.assertNotIn(ord("<"), tk_counts)

    def test_fast_tokenizer_disables_special_tokens_padding_truncation_and_max_samples(
        self,
    ):
        """tokenizers.Tokenizer corpus path disables special tokens, padding, and truncation; max_samples never over-fetches."""
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from tokenizers.processors import TemplateProcessing

        with tempfile.TemporaryDirectory() as tmpdir:
            tok = Tokenizer(
                WordLevel(
                    vocab={
                        "[UNK]": 0,
                        "[CLS]": 1,
                        "[SEP]": 2,
                        "[PAD]": 3,
                        "hello": 4,
                        "world": 5,
                        "extra": 6,
                    },
                    unk_token="[UNK]",
                )
            )
            tok.pre_tokenizer = Whitespace()
            tok.post_processor = TemplateProcessing(
                single="[CLS] $A [SEP]",
                special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
            )
            tok.enable_padding(pad_id=3, pad_token="[PAD]", length=16)
            tok.enable_truncation(max_length=1)
            tok.save(os.path.join(tmpdir, "tokenizer.json"))

            corpus_txt = os.path.join(tmpdir, "c.txt")
            with open(corpus_txt, "w", encoding="utf-8") as fh:
                fh.write("hello world extra\n")

            counts = count_corpus_tokens(tmpdir, corpus_paths=[corpus_txt])
            # All 3 real tokens counted; zero [CLS]/[SEP]/[PAD]; no truncation at length=1!
            self.assertEqual(dict(counts), {4: 1, 5: 1, 6: 1})

            # max_samples=1 MUST NOT fetch row 2 from a streaming dataset iterator.
            def _boom_on_second():
                yield {"text": "first"}
                raise AssertionError("Iterator advanced past max_samples=1!")

            with mock.patch("datasets.load_dataset", return_value=_boom_on_second()):
                items = list(
                    _iter_corpus_texts(hf_dataset="example/stream", max_samples=1)
                )
            self.assertEqual(items, ["first"])


class TestLoadAndValidateTokenMap(CustomTestCase):
    def test_load_token_map_tensor_and_unsorted_legacy_list_zero_warnings(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tensor_path = os.path.join(tmpdir, "tensor_map.pt")
            list_path = os.path.join(tmpdir, "legacy_unsorted_list_map.pt")
            int32_path = os.path.join(tmpdir, "int32_map.pt")

            # Unsorted order pins that load_token_map preserves exact slot ordering.
            unsorted_ids = [42, 0, 19, 2, 5]
            expected = torch.tensor(unsorted_ids, dtype=torch.int64)
            torch.save(expected, tensor_path)
            torch.save(unsorted_ids, list_path)
            torch.save(expected.to(torch.int32), int32_path)

            for path in (tensor_path, list_path, int32_path):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    loaded = load_token_map(path, vocab_size=100, min_size=5)
                user_warnings = [
                    w for w in caught if issubclass(w.category, UserWarning)
                ]
                self.assertEqual(
                    user_warnings, [], msg=f"Unexpected UserWarning for {path}"
                )
                self.assertIsInstance(loaded, torch.Tensor)
                self.assertEqual(loaded.dtype, torch.int64)
                self.assertEqual(loaded.device.type, "cpu")
                self.assertEqual(loaded.tolist(), unsorted_ids)

    def test_load_token_map_local_paths_windows_unc_and_existing_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            local_dir_name = os.path.basename(tmpdir)
            orig_cwd = os.getcwd()
            try:
                os.chdir(os.path.dirname(tmpdir))
                with mock.patch(
                    "sglang.srt.speculative.spec_utils.hf_hub_download"
                ) as mock_dl:
                    for missing in (
                        "/nonexistent_dir_xyz/token_map.pt",
                        "./missing_local_map.pt",
                        "../missing_parent_map.pt",
                        "~/missing_home_map.pt",
                        "missing_bare_map.pt",
                        "C:\\models\\token_map.pt",
                        "C:/models/token_map.pt",
                        "\\\\server\\share\\token_map.pt",
                        f"{local_dir_name}/missing_map.pt",
                        f"{local_dir_name}/nested/missing_map.pt",
                    ):
                        with self.assertRaises(
                            FileNotFoundError,
                            msg=f"Expected FileNotFoundError for {missing!r}",
                        ):
                            load_token_map(missing)
                    mock_dl.assert_not_called()
            finally:
                os.chdir(orig_cwd)

            with self.assertRaises(IsADirectoryError):
                load_token_map(tmpdir)

    def test_load_token_map_hub_explicit_hf_and_modelscope_single_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cached_pt = os.path.join(tmpdir, "freq.pt")
            torch.save(torch.tensor([1, 3, 7], dtype=torch.int64), cached_pt)

            with (
                envs.SGLANG_USE_MODELSCOPE.override(False),
                mock.patch(
                    "sglang.srt.speculative.spec_utils.hf_hub_download",
                    return_value=cached_pt,
                ) as mock_dl,
            ):
                # Implicit nested <namespace>/<repo>/<sub/file.pt>
                loaded = load_token_map("example/mock-token-map/sub/freq.pt")
                mock_dl.assert_called_once_with(
                    repo_id="example/mock-token-map",
                    filename="sub/freq.pt",
                )
                self.assertEqual(loaded.tolist(), [1, 3, 7])

                # Legacy unnamespaced 2-part <repo>/<file> (when no local dir exists)
                mock_dl.reset_mock()
                loaded_legacy = load_token_map("example-legacy-repo/freq.pt")
                mock_dl.assert_called_once_with(
                    repo_id="example-legacy-repo",
                    filename="freq.pt",
                )
                self.assertEqual(loaded_legacy.tolist(), [1, 3, 7])

                # Explicit hf:// unnamespaced 2-part repo + filename
                mock_dl.reset_mock()
                loaded_unnamespaced = load_token_map("hf://example-model/freq.pt")
                mock_dl.assert_called_once_with(
                    repo_id="example-model",
                    filename="freq.pt",
                )
                self.assertEqual(loaded_unnamespaced.tolist(), [1, 3, 7])

                # Explicit hf:// namespaced nested path
                mock_dl.reset_mock()
                load_token_map("hf://example/mock-token-map/nested/freq.pt")
                mock_dl.assert_called_once_with(
                    repo_id="example/mock-token-map",
                    filename="nested/freq.pt",
                )

                # Malformed hf:// reference raises ValueError
                with self.assertRaises(ValueError):
                    load_token_map("hf://onlyone")

            # ModelScope path: cache hit, single-file model_file_download, and snapshot fallback.
            ms_cache_root = os.path.join(tmpdir, "ms_cache")
            ms_file = os.path.join(
                ms_cache_root, "example", "mock-token-map", "sub", "freq.pt"
            )
            os.makedirs(os.path.dirname(ms_file), exist_ok=True)
            torch.save(torch.tensor([2, 4, 8], dtype=torch.int64), ms_file)

            fake_file_utils = mock.MagicMock(
                get_model_cache_root=mock.MagicMock(return_value=ms_cache_root)
            )
            fake_file_dl = mock.MagicMock(
                model_file_download=mock.MagicMock(return_value=ms_file)
            )
            fake_ms_snap = mock.MagicMock(
                snapshot_download=mock.MagicMock(
                    return_value=os.path.join(
                        ms_cache_root, "example", "mock-token-map"
                    )
                )
            )
            with (
                envs.SGLANG_USE_MODELSCOPE.override(True),
                mock.patch.dict(
                    "sys.modules",
                    {
                        "modelscope": mock.MagicMock(),
                        "modelscope.utils": mock.MagicMock(),
                        "modelscope.utils.file_utils": fake_file_utils,
                        "modelscope.hub": mock.MagicMock(),
                        "modelscope.hub.file_download": fake_file_dl,
                        "modelscope.hub.snapshot_download": fake_ms_snap,
                    },
                ),
            ):
                # Cache hit skips both single-file and snapshot downloads.
                loaded_hit = load_token_map("example/mock-token-map/sub/freq.pt")
                self.assertEqual(loaded_hit.tolist(), [2, 4, 8])
                fake_file_dl.model_file_download.assert_not_called()
                fake_ms_snap.snapshot_download.assert_not_called()

                # Cache miss uses single-file model_file_download first.
                fake_file_utils.get_model_cache_root.return_value = os.path.join(
                    tmpdir, "empty_ms_cache"
                )
                loaded_miss = load_token_map("example/mock-token-map/sub/freq.pt")
                self.assertEqual(loaded_miss.tolist(), [2, 4, 8])
                fake_file_dl.model_file_download.assert_called_once_with(
                    model_id="example/mock-token-map",
                    file_path="sub/freq.pt",
                )
                fake_ms_snap.snapshot_download.assert_not_called()

    def test_eagle_worker_init_token_map_enforces_vocab_size_and_topk(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            oob_pt = os.path.join(tmpdir, "oob.pt")
            small_pt = os.path.join(tmpdir, "small.pt")
            good_pt = os.path.join(tmpdir, "good.pt")
            torch.save(torch.tensor([0, 1, 2, 100], dtype=torch.int64), oob_pt)
            torch.save(torch.tensor([0, 1], dtype=torch.int64), small_pt)
            torch.save(torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int64), good_pt)

            def _make_worker(topk: int, vocab_size: int):
                worker = object.__new__(EagleDraftWorker)
                worker.speculative_algorithm = SpeculativeAlgorithm.EAGLE
                worker.topk = topk
                worker.target_worker = SimpleNamespace(
                    model_config=SimpleNamespace(vocab_size=vocab_size)
                )
                return worker

            worker = _make_worker(topk=4, vocab_size=100)
            with mock.patch(
                "sglang.srt.speculative.eagle_worker_v2.get_spec",
                return_value=SimpleNamespace(speculative_token_map=oob_pt),
            ):
                with self.assertRaisesRegex(ValueError, "out-of-range"):
                    worker.init_token_map()

            with mock.patch(
                "sglang.srt.speculative.eagle_worker_v2.get_spec",
                return_value=SimpleNamespace(speculative_token_map=small_pt),
            ):
                with self.assertRaisesRegex(ValueError, "at least 4"):
                    worker.init_token_map()

            with mock.patch(
                "sglang.srt.speculative.eagle_worker_v2.get_spec",
                return_value=SimpleNamespace(speculative_token_map=good_pt),
            ):
                worker.init_token_map()
                self.assertEqual(worker.hot_token_id.tolist(), [0, 1, 2, 3, 4, 5])

            # Tied-head / ignored-head draft model (e.g. Qwen3.5-2B MTP) MUST be rejected
            # at init_lm_head instead of crashing OOB during drafting.
            class _TiedDraftModel:
                def __init__(self, vocab_size: int):
                    self.embed = torch.zeros(vocab_size, 8)
                    self.head = torch.zeros(vocab_size, 8)

                def get_embed_and_head(self):
                    return self.embed, self.head

                def set_embed_and_head(self, embed, head):
                    del head  # Tied head keeps full vocab_size rows!
                    self.embed = embed

            class _SliceableDraftModel(_TiedDraftModel):
                def set_embed_and_head(self, embed, head):
                    self.embed = embed
                    self.head = head

            def _bind_worker(draft_model, head_rows: int):
                w = _make_worker(topk=4, vocab_size=100)
                w.hot_token_id = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int64)
                w.target_worker.model_runner = SimpleNamespace(
                    model=SimpleNamespace(lm_head=None)
                )
                w.draft_runner = SimpleNamespace(model=draft_model)
                embed = torch.zeros(100, 8)
                head = torch.zeros(head_rows, 8)
                with mock.patch.object(
                    w, "_resolve_shared_embed_and_head", return_value=(embed, head)
                ):
                    w.init_lm_head()
                return w

            with self.assertRaisesRegex(ValueError, "did not bind the sliced lm_head"):
                _bind_worker(_TiedDraftModel(100), head_rows=100)

            # Even when an ignored draft head happens to have the EXACT SAME width (6)
            # as hot_token_id, init_lm_head MUST reject it because data_ptr disagrees!
            with self.assertRaisesRegex(ValueError, "did not bind the sliced lm_head"):
                _bind_worker(_TiedDraftModel(6), head_rows=100)

            with self.assertRaisesRegex(ValueError, "unsharded full-vocabulary"):
                _bind_worker(_SliceableDraftModel(100), head_rows=50)

            bound_ok = _bind_worker(_SliceableDraftModel(100), head_rows=100)
            self.assertEqual(bound_ok.draft_runner.model.head.shape[0], 6)

    def test_validate_token_map_rejects_invalid_inputs(self):
        for bad in (
            torch.tensor([0.0, 1.5], dtype=torch.float32),
            torch.tensor([1.0, 2.0], dtype=torch.float64),
            torch.tensor([1 + 0j, 2 + 0j], dtype=torch.complex64),
            torch.tensor([True, False], dtype=torch.bool),
            torch.tensor([[0, 1], [2, 3]], dtype=torch.int64),
            torch.tensor(5, dtype=torch.int64),
            torch.tensor([], dtype=torch.int64),
            torch.tensor([-1, 0, 1], dtype=torch.int64),
            torch.tensor([0, 1, 1, 2], dtype=torch.int64),
            [True, False],
            [0.0, 1.0],
            [[0, 1], [2, 3]],
            [],
            [-2, 3],
            [4, 4, 5],
        ):
            with self.assertRaises(ValueError, msg=f"Should reject {bad!r}"):
                validate_token_map(bad)

        with self.assertRaises(TypeError):
            validate_token_map({"ids": [0, 1]})  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            validate_token_map(torch.tensor([0, 5, 10]), vocab_size=10)

        with self.assertRaises(ValueError):
            validate_token_map(torch.tensor([0, 1]), min_size=4)

        with tempfile.TemporaryDirectory() as tmpdir:
            for name, payload in (
                ("float.pt", torch.tensor([0.5, 1.5])),
                ("dup.pt", [0, 2, 2]),
                ("neg.pt", torch.tensor([-1, 2], dtype=torch.int64)),
                ("2d.pt", torch.tensor([[0, 1]], dtype=torch.int64)),
                ("bool.pt", torch.tensor([True, False])),
            ):
                p = os.path.join(tmpdir, name)
                torch.save(payload, p)
                with self.assertRaises(
                    ValueError, msg=f"load_token_map should reject {name}"
                ):
                    load_token_map(p)


class TestCLIAndErrorPaths(CustomTestCase):
    def test_cli_round_trip_shortfall_and_atomic_save_failure_cleanup(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_dir = os.path.join(tmpdir, "model")
            os.makedirs(model_dir)
            _make_epoch_split_tiktoken_dir(model_dir)
            out_path = os.path.join(tmpdir, "nested", "hot_600.pt")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = token_map_main(
                    [
                        "--model-path",
                        model_dir,
                        "--output",
                        out_path,
                        "--vocab-size",
                        "600",
                        "--preset",
                        "bilingual-zh",
                        "--script-min-ratio",
                        "kana=0.20",  # Only 20 Kana exist -> shortfall must be reported!
                        "--report-stats",
                    ]
                )
            self.assertEqual(rc, 0)
            stdout = buf.getvalue()
            self.assertIn("Saved token map (600 / 1660 tokens", stdout)
            self.assertIn("script_floors:", stdout)
            self.assertIn("shortfall=", stdout)

            entries = os.listdir(os.path.dirname(out_path))
            self.assertEqual(entries, ["hot_600.pt"])

            loaded = load_token_map(out_path)
            self.assertEqual(loaded.shape, (600,))
            self.assertEqual(loaded.dtype, torch.int64)

            # Inject BaseException (KeyboardInterrupt) at os.close(fd) AND at os.replace:
            # existing destination MUST survive intact and temp file MUST be deleted.
            real_close = os.close
            closed_once = {"hit": False}

            def _interrupt_first_close(fd):
                if not closed_once["hit"]:
                    closed_once["hit"] = True
                    raise KeyboardInterrupt("simulated interrupt at os.close")
                return real_close(fd)

            with mock.patch(
                "sglang.srt.speculative.token_map.os.close",
                side_effect=_interrupt_first_close,
            ):
                with self.assertRaises(KeyboardInterrupt):
                    save_token_map(loaded[:500], out_path, vocab_size=1660)
            self.assertEqual(os.listdir(os.path.dirname(out_path)), ["hot_600.pt"])
            self.assertEqual(load_token_map(out_path).shape, (600,))

            with mock.patch(
                "sglang.srt.speculative.token_map.os.replace",
                side_effect=KeyboardInterrupt("simulated interrupt"),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    save_token_map(loaded[:500], out_path, vocab_size=1660)

            self.assertEqual(os.listdir(os.path.dirname(out_path)), ["hot_600.pt"])
            self.assertEqual(load_token_map(out_path).shape, (600,))

            # Successful atomic overwrite replaces file cleanly.
            save_token_map(loaded[:500], out_path, vocab_size=1660)
            self.assertEqual(load_token_map(out_path).shape, (500,))

    def test_strict_tiktoken_parsing_and_error_paths(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _make_epoch_split_tiktoken_dir(tmpdir)
            vocab = load_vocab_entries(tmpdir)

            # Fail fast on oversized target_size BEFORE touching missing corpus file.
            with self.assertRaises(ValueError):
                build_token_map(
                    tmpdir,
                    vocab.vocab_size,
                    corpus_paths=[os.path.join(tmpdir, "does_not_exist.txt")],
                )

            with self.assertRaises(ValueError):
                select_token_map(vocab, 0)
            with self.assertRaises(ValueError):
                select_token_map(vocab, -10)
            with self.assertRaises(ValueError):
                select_token_map(vocab, vocab.vocab_size)
            with self.assertRaises(ValueError):
                select_token_map(vocab, vocab.vocab_size + 100)
            with self.assertRaises(ValueError):
                select_token_map(
                    vocab, 600, script_min_ratios={"cjk": 0.6, "kana": 0.5}
                )
            with self.assertRaises(ValueError):
                select_token_map(vocab, 600, script_min_ratios={"unknown_script": 0.1})
            with self.assertRaises(ValueError):
                select_token_map(vocab, 600, script_min_ratios={"cjk": -0.1})
            with self.assertRaises(ValueError):
                select_token_map(vocab, 600, script_min_ratios={"cjk": float("nan")})
            with self.assertRaises(ValueError):
                parse_script_min_ratios(preset="invalid_preset")
            with self.assertRaises(ValueError):
                parse_script_min_ratios(overrides=["missing_equals"])
            with self.assertRaises(ValueError):
                parse_script_min_ratios(overrides=["cjk=not_a_float"])
            with self.assertRaises(FileNotFoundError):
                count_corpus_tokens(
                    tmpdir, corpus_paths=[os.path.join(tmpdir, "nope.txt")]
                )

            # Strict tiktoken validation: bad base64, duplicate ID, duplicate bytes, multiple *.tiktoken.
            for case_name, content in (
                ("bad_b64", "!!!! 0\n"),
                (
                    "dup_id",
                    f"{base64.b64encode(b'a').decode()} 0\n{base64.b64encode(b'b').decode()} 0\n",
                ),
                (
                    "dup_bytes",
                    f"{base64.b64encode(b'a').decode()} 0\n{base64.b64encode(b'a').decode()} 1\n",
                ),
                ("malformed", "not_two_fields\n"),
            ):
                bad_dir = os.path.join(tmpdir, case_name)
                os.makedirs(bad_dir)
                with open(
                    os.path.join(bad_dir, "tiktoken.model"), "w", encoding="utf-8"
                ) as fh:
                    fh.write(content)
                with self.assertRaises(ValueError, msg=f"Should reject {case_name}"):
                    load_vocab_entries(bad_dir)

            ambig_dir = os.path.join(tmpdir, "ambig_tiktoken")
            os.makedirs(ambig_dir)
            for fn in ("a.tiktoken", "b.tiktoken"):
                with open(os.path.join(ambig_dir, fn), "w", encoding="utf-8") as fh:
                    fh.write(f"{base64.b64encode(b'a').decode()} 0\n")
            with self.assertRaisesRegex(ValueError, "Multiple"):
                load_vocab_entries(ambig_dir)

            # Tiny target_size smaller than must_include truncates gracefully while keeping explicit eos/bos.
            tiny_map = select_token_map(vocab, 4)
            self.assertEqual(tiny_map.shape, (4,))
            self.assertTrue({1600, 1602, 1605}.issubset(set(tiny_map.tolist())))


if __name__ == "__main__":
    unittest.main()
