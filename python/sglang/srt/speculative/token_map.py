"""Script-aware speculative decoding token map builder and validator.

Builds reduced draft-model vocabularies (``--speculative-token-map``) for
frequency-ranked speculative sampling (FR-Spec, arXiv:2502.14856) and other
speculative algorithms that restrict the draft ``lm_head`` while verifying
losslessly against the full target vocabulary.

Supports three modes via a unified priority-queue + minimum-script-floor
selector:

1. **Zero-corpus (tokenizer prior)**: ranks tokens by ID order (a BPE
   merge-rank heuristic for BPE/tiktoken tokenizers) or SentencePiece Unigram
   log-probability while guaranteeing optional best-effort per-script floors
   (e.g. ``--preset bilingual-zh`` or ``multilingual``) over the remaining
   budget after specials and single-byte tokens.
2. **Corpus frequency**: counts token occurrences over local ``.txt``/``.jsonl``
   files or a streamed Hugging Face dataset.
3. **Hybrid**: prioritizes corpus-observed tokens, enforces best-effort
   minimum script floors over the remaining non-special/non-byte budget, and
   backfills remaining slots from the tokenizer prior.

Usage:
    python3 -m sglang.srt.speculative.token_map \\
        --model-path /path/to/target-model \\
        --output token_map_65536.pt \\
        --vocab-size 65536 \\
        --preset bilingual-zh \\
        --report-stats
"""

from __future__ import annotations

import argparse
import base64
import binascii
import collections
import glob
import json
import logging
import math
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import torch

logger = logging.getLogger(__name__)

# Valid script bucket names returned by classify_token_script (excluding raw
# invalid UTF-8 fragments, which are categorized as "partial_utf8").
KNOWN_SCRIPTS: frozenset[str] = frozenset(
    {
        "cjk",
        "kana",
        "hangul",
        "cyrillic",
        "arabic",
        "thai",
        "devanagari",
        "latin_ext",
        "ascii",
        "other",
    }
)

SCRIPT_PRESETS: Dict[str, Dict[str, float]] = {
    "none": {},
    "bilingual-zh": {"cjk": 0.25},
    "multilingual": {
        "cjk": 0.24,
        "kana": 0.02,
        "hangul": 0.015,
        "cyrillic": 0.02,
        "latin_ext": 0.015,
        "arabic": 0.01,
    },
}

# Strictly anchored to delimited placeholder spellings so ordinary words like
# "unreserved" or "unused" are never misclassified as dummy slots.
_PLACEHOLDER_TOKEN_RE = re.compile(
    r"^(?:"
    r"<[|｜]?(?:reserved(?:[_\-\u2581]+(?:special|token))*|unused"
    r"|place.?holder(?:[_\-\u2581]+no)?|extra[_\-\u2581]*id)[_\-\u2581]*\d*[|｜]?>"
    r"|\[(?:reserved(?:[_\-\u2581]+(?:special|token))*|unused"
    r"|place.?holder(?:[_\-\u2581]+no)?|extra[_\-\u2581]*id)[_\-\u2581]*\d*\]"
    r")$",
    re.IGNORECASE,
)
_BYTE_FALLBACK_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")

_KNOWN_CONTROL_TAGS: frozenset[str] = frozenset(
    {
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
    }
)

_TOKENIZER_ALLOW_PATTERNS: Tuple[str, ...] = (
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "tekken.json",
    "tiktoken.model",
    "*.tiktoken",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "tokenizer.model",
    "spiece.model",
    "sentencepiece.bpe.model",
    "*.spm",
    "special_tokens_map.json",
    "added_tokens.json",
)


def _build_gpt2_unicode_to_byte() -> Tuple[Dict[str, int], frozenset[str]]:
    """Build inverse of OpenAI GPT-2 ``bytes_to_unicode()`` mapping."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    shifted: List[str] = []
    offset = 0
    for byte_val in range(256):
        if byte_val not in bs:
            bs.append(byte_val)
            cp = 256 + offset
            cs.append(cp)
            shifted.append(chr(cp))
            offset += 1
    return {chr(c): b for b, c in zip(bs, cs)}, frozenset(shifted)


_GPT2_UNICODE_TO_BYTE, _GPT2_SHIFTED_CHARS = _build_gpt2_unicode_to_byte()


def _decode_byte_level_token(piece: str) -> bytes:
    """Decode a GPT-2 ByteLevel-encoded token piece back to raw bytes."""
    if piece and all(ch in _GPT2_UNICODE_TO_BYTE for ch in piece):
        return bytes(_GPT2_UNICODE_TO_BYTE[ch] for ch in piece)
    return piece.encode("utf-8")


def _is_bracketed_control_token(content: str) -> bool:
    return len(content) >= 3 and (
        (content.startswith("<") and content.endswith(">"))
        or (content.startswith("[") and content.endswith("]"))
    )


def _is_known_control_token(content: str) -> bool:
    """Return True for pipe-delimited control tags (e.g. <|fim_prefix|>) or known chat/tool tags."""
    if content in _KNOWN_CONTROL_TAGS:
        return True
    return len(content) >= 5 and (
        (content.startswith("<|") and content.endswith("|>"))
        or (content.startswith("<｜") and content.endswith("｜>"))
    )


def _is_han_codepoint(cp: int) -> bool:
    """Return True for assigned Unicode Han ideograph code points (Unicode 17.0)."""
    return (
        cp == 0x3007  # IDEOGRAPHIC NUMBER ZERO (Script=Han)
        or 0x3400 <= cp <= 0x4DBF  # CJK Unified Ideographs Extension A
        or 0x4E00 <= cp <= 0x9FFF  # CJK Unified Ideographs
        or 0xF900
        <= cp
        <= 0xFA6D  # CJK Compatibility Ideographs (excludes unassigned FA6E..FA6F)
        or 0xFA70
        <= cp
        <= 0xFAD9  # CJK Compatibility Ideographs (excludes unassigned FADA..FAFF)
        or 0x20000 <= cp <= 0x2A6DF  # CJK Unified Ideographs Extension B
        or 0x2A700 <= cp <= 0x2B73F  # CJK Unified Ideographs Extension C (Unicode 17.0)
        or 0x2B740 <= cp <= 0x2B81D  # CJK Unified Ideographs Extension D
        or 0x2B820 <= cp <= 0x2CEAD  # CJK Unified Ideographs Extension E (Unicode 17.0)
        or 0x2CEB0 <= cp <= 0x2EBE0  # CJK Unified Ideographs Extension F
        or 0x2EBF0 <= cp <= 0x2EE5D  # CJK Unified Ideographs Extension I
        or 0x2F800
        <= cp
        <= 0x2FA1D  # CJK Compatibility Ideographs Supplement (excludes 2FA1E..2FA1F)
        or 0x30000 <= cp <= 0x3134A  # CJK Unified Ideographs Extension G
        or 0x31350 <= cp <= 0x323AF  # CJK Unified Ideographs Extension H
        or 0x323B0 <= cp <= 0x33479  # CJK Unified Ideographs Extension J (Unicode 17.0)
    )


@dataclass(frozen=True)
class VocabEntry:
    """Metadata for a single base vocabulary token."""

    id: int
    raw_bytes: bytes
    script: str
    rank_key: float


@dataclass(frozen=True)
class VocabData:
    """Normalized vocabulary structure extracted from a model tokenizer."""

    vocab_size: int
    entries: Dict[int, VocabEntry]
    special_ids: Tuple[int, ...]
    single_byte_ids: Tuple[int, ...]
    placeholder_ids: frozenset[int]
    source_format: str
    local_dir: str = ""
    source_file: Optional[str] = None


def validate_token_map(
    token_map: Union[torch.Tensor, Sequence[int]],
    *,
    vocab_size: Optional[int] = None,
    min_size: int = 1,
) -> torch.Tensor:
    """Validate and normalize a token map into a contiguous 1-D CPU int64 tensor.

    Accepts either a 1-D integer ``torch.Tensor`` or a Python sequence of ints
    (such as legacy FR-Spec ``list[int]`` checkpoints) without emitting PyTorch
    copy-construct warnings. Rejects floating-point, complex, and boolean
    inputs before casting, as well as non-1-D, empty, negative, out-of-range,
    or duplicate token IDs.
    """
    if isinstance(min_size, bool) or not isinstance(min_size, int) or min_size < 1:
        raise ValueError(f"min_size must be an integer >= 1, got {min_size!r}")
    if vocab_size is not None and (
        isinstance(vocab_size, bool)
        or not isinstance(vocab_size, int)
        or vocab_size <= 0
    ):
        raise ValueError(f"vocab_size must be a positive integer, got {vocab_size!r}")

    if isinstance(token_map, torch.Tensor):
        if (
            token_map.is_floating_point()
            or token_map.is_complex()
            or token_map.dtype == torch.bool
        ):
            raise ValueError(
                f"Token map must have an integer dtype, got {token_map.dtype}"
            )
        if token_map.ndim != 1:
            raise ValueError(
                f"Token map must be 1-D, got shape {tuple(token_map.shape)}"
            )
        tensor = (
            token_map.detach().clone().to(device="cpu", dtype=torch.int64).contiguous()
        )
    elif isinstance(token_map, (list, tuple)):
        for item in token_map:
            if isinstance(item, (list, tuple)):
                raise ValueError("Token map must be 1-D, got nested sequence")
            if isinstance(item, bool) or not isinstance(item, int):
                raise ValueError(
                    f"Token map entries must be integers, got {type(item).__name__}"
                )
        tensor = torch.tensor(token_map, dtype=torch.int64, device="cpu")
    else:
        raise TypeError(
            "Token map must be a 1-D integer torch.Tensor or sequence of ints, "
            f"got {type(token_map).__name__}"
        )

    if tensor.numel() < min_size:
        raise ValueError(
            f"Token map must contain at least {min_size} entries, got {tensor.numel()}"
        )

    min_id = int(tensor.min().item())
    if min_id < 0:
        raise ValueError(f"Token map contains negative token ID: {min_id}")

    if vocab_size is not None:
        max_id = int(tensor.max().item())
        if max_id >= vocab_size:
            raise ValueError(
                f"Token map contains out-of-range token ID {max_id} >= vocab_size ({vocab_size})"
            )

    num_unique = int(torch.unique(tensor).numel())
    if num_unique != tensor.numel():
        raise ValueError(
            f"Token map contains duplicate token IDs ({tensor.numel()} entries, {num_unique} unique)"
        )

    return tensor


def classify_token_script(raw: bytes) -> str:
    """Classify a token's raw UTF-8 bytes into a Unicode script bucket.

    Uses strict UTF-8 decoding (never ``errors="ignore"``) so invalid or
    partial byte sequences are classified as ``"partial_utf8"``. CJK
    punctuation (U+3000..U+303F except U+3007, U+FF00..U+FFEF) is excluded
    from ``"cjk"`` so only assigned Han ideographs count toward Han quotas.
    """
    if not raw:
        return "other"
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return "partial_utf8"

    if all(ord(ch) < 128 for ch in text):
        return "ascii"

    # Prioritize assigned Han ideographs before non-Han scripts.
    for ch in text:
        if _is_han_codepoint(ord(ch)):
            return "cjk"

    for ch in text:
        cp = ord(ch)
        if (
            0x3041 <= cp <= 0x3096
            or 0x30A1 <= cp <= 0x30FA
            or 0x31F0 <= cp <= 0x31FF
            or 0xFF66 <= cp <= 0xFF9F
            or 0x1B000 <= cp <= 0x1B122
            or cp == 0x1B132
            or 0x1B150 <= cp <= 0x1B152
            or cp == 0x1B155
            or 0x1B164 <= cp <= 0x1B167
        ):
            return "kana"
        if 0xAC00 <= cp <= 0xD7AF or 0x1100 <= cp <= 0x11FF or 0x3130 <= cp <= 0x318F:
            return "hangul"
        if 0x0400 <= cp <= 0x052F:
            return "cyrillic"
        if 0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F or 0x08A0 <= cp <= 0x08FF:
            return "arabic"
        if 0x0E00 <= cp <= 0x0E7F:
            return "thai"
        if 0x0900 <= cp <= 0x097F:
            return "devanagari"
        if (
            (0x00C0 <= cp <= 0x024F and cp not in (0x00D7, 0x00F7))
            or 0x1E00 <= cp <= 0x1EFF
            or 0x1DF00 <= cp <= 0x1DF1E
            or 0x1DF25 <= cp <= 0x1DF2A
        ):
            return "latin_ext"

    return "other"


def _parse_hub_model_id(path: str) -> Optional[str]:
    """Parse a Hub repo ID (``<namespace>/<repo>`` or ``hf://<repo_id>``); return None for local paths."""
    if not path:
        return None
    if path.startswith("hf://"):
        repo_id = path[len("hf://") :]
        if "\\" in repo_id:
            raise ValueError(f"Invalid Hugging Face model reference: {path!r}")
        parts = repo_id.split("/")
        if len(parts) not in (1, 2) or any(
            not part or part in (".", "..") for part in parts
        ):
            raise ValueError(f"Invalid Hugging Face model reference: {path!r}")
        return repo_id
    if os.path.isabs(path) or "\\" in path:
        return None
    if path.startswith((".", "~")):
        return None
    parts = path.split("/")
    if len(parts) != 2 or ":" in parts[0]:
        return None
    if os.path.exists(parts[0]):
        return None
    if not all(part and part not in (".", "..") for part in parts):
        return None
    return path


def _resolve_model_dir(model_path: str, *, trust_remote_code: bool = False) -> str:
    """Resolve a local model directory or download tokenizer files from Hub."""
    if model_path.startswith("hf://"):
        repo_id = _parse_hub_model_id(model_path)
        assert repo_id is not None
        allow_patterns = list(_TOKENIZER_ALLOW_PATTERNS)
        if trust_remote_code:
            allow_patterns.append("*.py")
        from huggingface_hub import snapshot_download

        return snapshot_download(repo_id, allow_patterns=allow_patterns)

    expanded = os.path.expanduser(model_path)
    if os.path.isdir(expanded):
        return expanded
    if os.path.isfile(expanded):
        raise ValueError(
            f"model_path must be a directory or Hugging Face repo ID, got file: {model_path}"
        )
    repo_id = _parse_hub_model_id(model_path)
    if repo_id is None:
        raise FileNotFoundError(f"Model directory not found: {model_path}")

    allow_patterns = list(_TOKENIZER_ALLOW_PATTERNS)
    if trust_remote_code:
        allow_patterns.append("*.py")

    from sglang.srt.environ import envs

    if envs.SGLANG_USE_MODELSCOPE.get():
        from modelscope.hub.snapshot_download import (
            snapshot_download as ms_snapshot_download,
        )

        return ms_snapshot_download(repo_id, allow_patterns=allow_patterns)

    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id, allow_patterns=allow_patterns)


def _read_json_if_exists(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, dict) else None


def _extract_int_ids(value: Any) -> List[int]:
    if isinstance(value, bool):
        return []
    if isinstance(value, int):
        return [value]
    if isinstance(value, (list, tuple)):
        out: List[int] = []
        for item in value:
            if not isinstance(item, bool) and isinstance(item, int):
                out.append(item)
        return out
    return []


def _extract_positive_int(value: Any) -> Optional[int]:
    if not isinstance(value, bool) and isinstance(value, int) and value > 0:
        return value
    return None


def _extract_config_metadata(local_dir: str) -> Tuple[Optional[int], List[int]]:
    """Extract ``vocab_size`` and explicit bos/eos/pad IDs from config files."""
    vocab_size: Optional[int] = None
    explicit_ids: List[int] = []

    cfg = _read_json_if_exists(os.path.join(local_dir, "config.json"))
    if cfg is not None:
        text_cfg = cfg.get("text_config")
        if isinstance(text_cfg, dict):
            vocab_size = _extract_positive_int(text_cfg.get("vocab_size"))
            for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
                explicit_ids.extend(_extract_int_ids(text_cfg.get(key)))
        if vocab_size is None:
            vocab_size = _extract_positive_int(cfg.get("vocab_size"))
        for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
            explicit_ids.extend(_extract_int_ids(cfg.get(key)))

    gen_cfg = _read_json_if_exists(os.path.join(local_dir, "generation_config.json"))
    if gen_cfg is not None:
        for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
            explicit_ids.extend(_extract_int_ids(gen_cfg.get(key)))

    return vocab_size, explicit_ids


def _has_component_type(node: Any, target_type: str) -> bool:
    """Recursively check tokenizer.json decoder/pre_tokenizer component types."""
    if not isinstance(node, dict):
        return False
    if node.get("type") == target_type:
        return True
    for list_key in ("decoders", "pretokenizers", "normalizers"):
        children = node.get(list_key)
        if isinstance(children, list):
            if any(_has_component_type(child, target_type) for child in children):
                return True
    return False


def _extract_metaspace_markers(node: Any) -> set[str]:
    """Extract space-replacement markers from Metaspace or Replace(->' ') nodes."""
    markers: set[str] = set()
    if not isinstance(node, dict):
        return markers

    node_type = node.get("type")
    if node_type == "Metaspace":
        replacement = node.get("replacement")
        markers.add(
            replacement if isinstance(replacement, str) and replacement else "\u2581"
        )
    elif node_type == "Replace" and node.get("content") == " ":
        pattern = node.get("pattern")
        if isinstance(pattern, dict):
            target = pattern.get("String")
            if isinstance(target, str) and target:
                markers.add(target)

    for list_key in ("decoders", "pretokenizers", "normalizers"):
        children = node.get(list_key)
        if isinstance(children, list):
            for child in children:
                markers.update(_extract_metaspace_markers(child))
    return markers


def _decode_piece_bytes(
    piece: str,
    *,
    is_byte_level: bool,
    metaspace_markers: Iterable[str],
    allow_byte_fallback: bool,
) -> bytes:
    """Decode a tokenizer vocabulary piece into its underlying UTF-8 bytes."""
    if allow_byte_fallback:
        byte_match = _BYTE_FALLBACK_RE.match(piece)
        if byte_match is not None:
            return bytes([int(byte_match.group(1), 16)])
    if is_byte_level:
        return _decode_byte_level_token(piece)
    decoded = piece
    for marker in metaspace_markers:
        decoded = decoded.replace(marker, " ")
    return decoded.encode("utf-8")


def _find_tiktoken_file(local_dir: str) -> Optional[str]:
    tiktoken_path = os.path.join(local_dir, "tiktoken.model")
    if os.path.isfile(tiktoken_path):
        return tiktoken_path
    alt_tiktoken = sorted(glob.glob(os.path.join(local_dir, "*.tiktoken")))
    if len(alt_tiktoken) > 1:
        names = ", ".join(os.path.basename(p) for p in alt_tiktoken)
        raise ValueError(
            f"Multiple *.tiktoken files found in {local_dir} ({names}); "
            "provide a single *.tiktoken file or tiktoken.model"
        )
    return alt_tiktoken[0] if alt_tiktoken else None


def _load_tiktoken_raw(path: str) -> Dict[int, Tuple[bytes, float]]:
    """Strictly parse a tiktoken rank file, rejecting malformed or duplicate rows."""
    entries: Dict[int, Tuple[bytes, float]] = {}
    seen_bytes: Dict[bytes, int] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            if len(parts) != 2 or not parts[1].isdigit():
                raise ValueError(f"{path}:{lineno}: malformed tiktoken line")
            tid = int(parts[1])
            try:
                raw = base64.b64decode(parts[0], validate=True)
            except (binascii.Error, ValueError) as exc:
                raise ValueError(
                    f"{path}:{lineno}: invalid base64 token payload"
                ) from exc
            if not raw:
                raise ValueError(f"{path}:{lineno}: empty token byte payload")
            if tid in entries:
                raise ValueError(f"{path}:{lineno}: duplicate token ID {tid}")
            if raw in seen_bytes:
                raise ValueError(
                    f"{path}:{lineno}: duplicate token bytes (already at ID {seen_bytes[raw]})"
                )
            entries[tid] = (raw, float(tid))
            seen_bytes[raw] = tid
    if not entries:
        raise ValueError(f"{path}: tiktoken rank file contains no entries")
    return entries


def _load_tokenizer_json_raw(
    data: Dict[str, Any],
) -> Tuple[Dict[int, Tuple[bytes, float]], str, Dict[int, Tuple[str, bool]]]:
    model = data.get("model")
    if not isinstance(model, dict):
        raise ValueError("tokenizer.json is missing a valid 'model' object")

    model_type = str(model.get("type") or "")
    vocab = model.get("vocab")
    decoder = data.get("decoder")
    pre_tokenizer = data.get("pre_tokenizer")

    is_byte_level = _has_component_type(decoder, "ByteLevel") or _has_component_type(
        pre_tokenizer, "ByteLevel"
    )
    metaspace_markers = _extract_metaspace_markers(
        decoder
    ) | _extract_metaspace_markers(pre_tokenizer)
    if model_type == "Unigram" and not metaspace_markers:
        metaspace_markers.add("\u2581")
    allow_byte_fallback = (
        _has_component_type(decoder, "ByteFallback")
        or bool(model.get("byte_fallback"))
        or model_type == "Unigram"
    )

    entries: Dict[int, Tuple[bytes, float]] = {}
    if model_type == "Unigram" or isinstance(vocab, list):
        if not isinstance(vocab, list):
            raise ValueError("Unigram tokenizer.json 'model.vocab' must be a list")
        for tid, item in enumerate(vocab):
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            piece = str(item[0])
            try:
                score = float(item[1])
            except (TypeError, ValueError):
                score = float("-inf")
            rank_key = -score if math.isfinite(score) else float("inf")
            raw = _decode_piece_bytes(
                piece,
                is_byte_level=is_byte_level,
                metaspace_markers=metaspace_markers,
                allow_byte_fallback=allow_byte_fallback,
            )
            entries[tid] = (raw, rank_key)
        fmt = "tokenizer.json(Unigram)"
    elif isinstance(vocab, dict):
        for piece, tid_val in vocab.items():
            if isinstance(tid_val, bool) or not isinstance(tid_val, int):
                continue
            raw = _decode_piece_bytes(
                str(piece),
                is_byte_level=is_byte_level,
                metaspace_markers=metaspace_markers,
                allow_byte_fallback=allow_byte_fallback,
            )
            entries[tid_val] = (raw, float(tid_val))
        fmt = f"tokenizer.json({model_type or 'dict'})"
    else:
        raise ValueError("Unsupported tokenizer.json 'model.vocab' structure")

    added_map: Dict[int, Tuple[str, bool]] = {}
    added_tokens = data.get("added_tokens")
    if isinstance(added_tokens, list):
        for item in added_tokens:
            if not isinstance(item, dict):
                continue
            tid_val = item.get("id")
            content = item.get("content")
            if (
                not isinstance(tid_val, bool)
                and isinstance(tid_val, int)
                and isinstance(content, str)
            ):
                is_special = bool(item.get("special", False))
                added_map[tid_val] = (content, is_special)

    return entries, fmt, added_map


def _load_vocab_json_raw(path: str) -> Dict[int, Tuple[bytes, float]]:
    with open(path, "r", encoding="utf-8") as fh:
        vocab = json.load(fh)
    if not isinstance(vocab, dict):
        raise ValueError(f"Expected JSON object in {path}")

    is_byte_level = any(
        ch in _GPT2_SHIFTED_CHARS
        for piece in vocab.keys()
        if isinstance(piece, str)
        for ch in piece
    )
    entries: Dict[int, Tuple[bytes, float]] = {}
    for piece, tid_val in vocab.items():
        if isinstance(tid_val, bool) or not isinstance(tid_val, int):
            continue
        raw = _decode_piece_bytes(
            str(piece),
            is_byte_level=is_byte_level,
            metaspace_markers=(),
            allow_byte_fallback=False,
        )
        entries[tid_val] = (raw, float(tid_val))
    return entries


def _load_auto_tokenizer_raw(
    local_dir: str, *, trust_remote_code: bool
) -> Tuple[Dict[int, Tuple[bytes, float]], Dict[int, Tuple[str, bool]], List[int]]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        local_dir, trust_remote_code=trust_remote_code
    )
    vocab = tokenizer.get_vocab()
    is_byte_level = any(
        ch in _GPT2_SHIFTED_CHARS for piece in vocab.keys() for ch in piece
    )
    metaspace_markers = (
        {"\u2581"}
        if (not is_byte_level and any("\u2581" in piece for piece in vocab.keys()))
        else set()
    )
    allow_byte_fallback = bool(getattr(tokenizer, "byte_fallback", False)) or (
        "<0x00>" in vocab and ("<0xFF>" in vocab or "<0xff>" in vocab)
    )

    entries: Dict[int, Tuple[bytes, float]] = {}
    for piece, tid in vocab.items():
        if isinstance(tid, bool) or not isinstance(tid, int):
            continue
        raw = _decode_piece_bytes(
            str(piece),
            is_byte_level=is_byte_level,
            metaspace_markers=metaspace_markers,
            allow_byte_fallback=allow_byte_fallback,
        )
        entries[tid] = (raw, float(tid))

    added_map: Dict[int, Tuple[str, bool]] = {}
    for tid in getattr(tokenizer, "all_special_ids", []) or []:
        if not isinstance(tid, bool) and isinstance(tid, int):
            tok_str = tokenizer.convert_ids_to_tokens(tid)
            if isinstance(tok_str, str):
                added_map[tid] = (tok_str, True)

    explicit_ids: List[int] = []
    for attr in ("bos_token_id", "eos_token_id", "pad_token_id"):
        explicit_ids.extend(_extract_int_ids(getattr(tokenizer, attr, None)))

    return entries, added_map, explicit_ids


def _load_vocab_entries_from_dir(
    local_dir: str,
    model_label: str,
    *,
    trust_remote_code: bool = False,
    include_reserved_specials: bool = False,
) -> VocabData:
    cfg_vocab_size, explicit_ids = _extract_config_metadata(local_dir)

    raw_entries: Dict[int, Tuple[bytes, float]]
    added_map: Dict[int, Tuple[str, bool]] = {}
    source_format: str
    source_file: Optional[str] = None

    tiktoken_path = os.path.join(local_dir, "tiktoken.model")
    tokenizer_json_path = os.path.join(local_dir, "tokenizer.json")
    vocab_json_path = os.path.join(local_dir, "vocab.json")
    has_tiktoken = os.path.isfile(tiktoken_path)
    has_tokenizer_json = os.path.isfile(tokenizer_json_path)

    if has_tokenizer_json:
        with open(tokenizer_json_path, "r", encoding="utf-8") as fh:
            tok_json_data = json.load(fh)
        raw_entries, source_format, tok_added = _load_tokenizer_json_raw(tok_json_data)
        if has_tiktoken:
            # Verify dual-file checkpoints agree on token ID -> byte mappings
            # so builder output can never silently diverge from serving AutoTokenizer.
            tiktoken_entries = _load_tiktoken_raw(tiktoken_path)
            for tid, (tk_raw, _) in tiktoken_entries.items():
                json_entry = raw_entries.get(tid)
                if json_entry is not None:
                    if json_entry[0] != tk_raw:
                        raise ValueError(
                            f"Conflicting tokenizer.json and tiktoken.model in {local_dir}: "
                            f"token ID {tid} maps to {json_entry[0]!r} in tokenizer.json vs "
                            f"{tk_raw!r} in tiktoken.model"
                        )
                elif tid in tok_added:
                    if tok_added[tid][0].encode("utf-8") != tk_raw:
                        raise ValueError(
                            f"Conflicting tokenizer.json and tiktoken.model in {local_dir}: "
                            f"token ID {tid} disagrees with added_tokens entry"
                        )
                else:
                    raise ValueError(
                        f"Conflicting tokenizer.json and tiktoken.model in {local_dir}: "
                        f"token ID {tid} exists in tiktoken.model but not tokenizer.json"
                    )
        added_map.update(tok_added)
        source_file = tokenizer_json_path
    elif has_tiktoken:
        raw_entries = _load_tiktoken_raw(tiktoken_path)
        source_format = "tiktoken.model"
        source_file = tiktoken_path
    elif os.path.isfile(vocab_json_path):
        raw_entries = _load_vocab_json_raw(vocab_json_path)
        source_format = "vocab.json"
        source_file = vocab_json_path
    else:
        alt_tiktoken = _find_tiktoken_file(local_dir)
        if alt_tiktoken is not None:
            raw_entries = _load_tiktoken_raw(alt_tiktoken)
            source_format = os.path.basename(alt_tiktoken)
            source_file = alt_tiktoken
        else:
            raw_entries, auto_added, auto_explicit = _load_auto_tokenizer_raw(
                local_dir, trust_remote_code=trust_remote_code
            )
            added_map.update(auto_added)
            explicit_ids.extend(auto_explicit)
            source_format = "AutoTokenizer"
            source_file = None

    # Merge added/special token tables from tokenizer_config.json and added_tokens.json.
    tok_cfg = _read_json_if_exists(os.path.join(local_dir, "tokenizer_config.json"))
    if tok_cfg is not None:
        atd = tok_cfg.get("added_tokens_decoder")
        if isinstance(atd, dict):
            for tid_str, info in atd.items():
                if not str(tid_str).isdigit():
                    continue
                if not isinstance(info, dict):
                    logger.warning(
                        "Ignoring non-dict added_tokens_decoder entry for ID %s",
                        tid_str,
                    )
                    continue
                content = info.get("content")
                if not isinstance(content, str):
                    logger.warning(
                        "Ignoring added_tokens_decoder entry without string content for ID %s",
                        tid_str,
                    )
                    continue
                tid = int(tid_str)
                is_special = bool(info.get("special", False))
                prev = added_map.get(tid)
                added_map[tid] = (
                    content,
                    is_special or (prev[1] if prev is not None else False),
                )

    added_json = _read_json_if_exists(os.path.join(local_dir, "added_tokens.json"))
    if added_json is not None:
        for content, tid_val in added_json.items():
            if (
                not isinstance(tid_val, bool)
                and isinstance(tid_val, int)
                and isinstance(content, str)
            ):
                added_map.setdefault(tid_val, (content, False))

    all_seen_ids = (
        list(raw_entries.keys()) + list(added_map.keys()) + list(explicit_ids)
    )
    if not all_seen_ids:
        raise ValueError(f"No vocabulary tokens found in {model_label}")

    vocab_size = cfg_vocab_size if cfg_vocab_size is not None else max(all_seen_ids) + 1

    explicit_set = {tid for tid in explicit_ids if 0 <= tid < vocab_size}
    placeholder_ids: set[int] = set()
    defined_specials: set[int] = set()

    for tid, (content, is_special) in added_map.items():
        if not (0 <= tid < vocab_size):
            continue
        if tid in explicit_set:
            defined_specials.add(tid)
            continue
        if not content:
            continue
        if is_special or _is_known_control_token(content):
            if not include_reserved_specials and _PLACEHOLDER_TOKEN_RE.match(content):
                placeholder_ids.add(tid)
            else:
                defined_specials.add(tid)
        elif not include_reserved_specials and _PLACEHOLDER_TOKEN_RE.match(content):
            placeholder_ids.add(tid)
        else:
            # Ordinary non-special, non-control added word: keep as a normal VocabEntry.
            raw_entries.setdefault(tid, (content.encode("utf-8"), float(tid)))

    # Order explicit bos/eos/pad IDs first, then remaining defined specials by ID.
    ordered_specials: List[int] = sorted(explicit_set)
    for tid in sorted(defined_specials):
        if tid not in explicit_set:
            ordered_specials.append(tid)

    entries: Dict[int, VocabEntry] = {}
    single_bytes: List[int] = []

    for tid, (raw_bytes, rank_key) in raw_entries.items():
        if not (0 <= tid < vocab_size):
            continue
        if tid in placeholder_ids:
            continue
        if not raw_bytes and tid not in explicit_set:
            continue
        if (
            not include_reserved_specials
            and tid not in explicit_set
            and tid not in defined_specials
        ):
            try:
                decoded = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                decoded = ""
            if _is_bracketed_control_token(decoded) and _PLACEHOLDER_TOKEN_RE.match(
                decoded
            ):
                placeholder_ids.add(tid)
                continue

        script = classify_token_script(raw_bytes)
        entries[tid] = VocabEntry(
            id=tid,
            raw_bytes=raw_bytes,
            script=script,
            rank_key=rank_key,
        )
        if len(raw_bytes) == 1:
            single_bytes.append(tid)

    single_bytes.sort(key=lambda tid: (entries[tid].rank_key, tid))

    return VocabData(
        vocab_size=vocab_size,
        entries=entries,
        special_ids=tuple(ordered_specials),
        single_byte_ids=tuple(single_bytes),
        placeholder_ids=frozenset(placeholder_ids),
        source_format=source_format,
        local_dir=local_dir,
        source_file=source_file,
    )


def load_vocab_entries(
    model_path: str,
    *,
    trust_remote_code: bool = False,
    include_reserved_specials: bool = False,
) -> VocabData:
    """Load vocabulary tokens, scripts, specials, and byte tokens from a model.

    Supports ``tiktoken.model`` / ``*.tiktoken``, Hugging Face
    ``tokenizer.json`` (BPE, Unigram, WordPiece), GPT-2 ByteLevel
    ``vocab.json``, and ``AutoTokenizer`` fallback.
    """
    local_dir = _resolve_model_dir(model_path, trust_remote_code=trust_remote_code)
    return _load_vocab_entries_from_dir(
        local_dir,
        model_path,
        trust_remote_code=trust_remote_code,
        include_reserved_specials=include_reserved_specials,
    )


def _extract_content_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: List[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                for key in ("text", "content", "value", "reasoning_content"):
                    sub = item.get(key)
                    if isinstance(sub, str):
                        parts.append(sub)
                    elif isinstance(sub, list):
                        nested = _extract_content_text(sub)
                        if nested:
                            parts.append(nested)
        return "\n".join(p for p in parts if p)
    return ""


def _extract_record_text(record: Any, text_field: Optional[str] = None) -> str:
    """Extract text from a JSONL or dataset record (supports chat messages)."""
    if isinstance(record, str):
        return record
    if not isinstance(record, dict):
        return ""
    if text_field is not None:
        return _extract_content_text(record.get(text_field))

    for list_key in ("messages", "conversations"):
        if isinstance(record.get(list_key), list):
            return _extract_content_text(record[list_key])

    parts: List[str] = []
    for key in ("text", "content"):
        val = record.get(key)
        if isinstance(val, str) and val:
            return val
    for key in ("instruction", "input", "prompt", "output", "response", "completion"):
        val = record.get(key)
        if isinstance(val, str) and val:
            parts.append(val)
    return "\n".join(parts)


def _iter_corpus_texts(
    *,
    corpus_paths: Optional[Sequence[str]] = None,
    text_field: Optional[str] = None,
    hf_dataset: Optional[str] = None,
    hf_dataset_config: Optional[str] = None,
    hf_split: str = "train",
    max_samples: Optional[int] = None,
) -> Iterable[str]:
    emitted = 0

    for path in corpus_paths or ():
        if max_samples is not None and emitted >= max_samples:
            return
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Corpus file not found: {path}")
        is_jsonl = path.lower().endswith(".jsonl")
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                if max_samples is not None and emitted >= max_samples:
                    return
                if is_jsonl:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    record = json.loads(stripped)
                    text = _extract_record_text(record, text_field=text_field)
                else:
                    text = line
                if text:
                    yield text
                    emitted += 1
                    if max_samples is not None and emitted >= max_samples:
                        return

    if hf_dataset is not None:
        if max_samples is not None and emitted >= max_samples:
            return
        from datasets import load_dataset

        ds = load_dataset(
            hf_dataset,
            hf_dataset_config,
            split=hf_split,
            streaming=True,
        )
        for record in ds:
            if max_samples is not None and emitted >= max_samples:
                return
            text = _extract_record_text(record, text_field=text_field)
            if text:
                yield text
                emitted += 1
                if max_samples is not None and emitted >= max_samples:
                    return


def _build_batch_encoder_for_vocab(
    vocab: VocabData, *, trust_remote_code: bool = False
) -> Callable[[List[str]], List[List[int]]]:
    """Build a corpus batch encoder strictly aligned with ``vocab``'s ID space."""
    local_dir = vocab.local_dir
    source_file = vocab.source_file

    # 1. tokenizer.json authoritative source: encode directly with that file
    # (disabling serialized padding/truncation so frequencies reflect full text).
    if vocab.source_format.startswith("tokenizer.json") and source_file is not None:
        from tokenizers import Tokenizer

        fast_tok = Tokenizer.from_file(source_file)
        fast_tok.no_padding()
        fast_tok.no_truncation()

        def _encode_fast(batch: List[str]) -> List[List[int]]:
            return [
                enc.ids
                for enc in fast_tok.encode_batch(batch, add_special_tokens=False)
            ]

        return _encode_fast

    # 2. tiktoken authoritative source: use the FULL unfiltered rank table so
    # BPE merge decisions match the real tokenizer identically.
    if source_file is not None and (
        vocab.source_format == "tiktoken.model"
        or vocab.source_format.endswith(".tiktoken")
    ):
        tok_cfg = _read_json_if_exists(os.path.join(local_dir, "tokenizer_config.json"))
        pat_str = None
        if tok_cfg is not None:
            for key in ("pretokenize_regex", "pat_str"):
                val = tok_cfg.get(key)
                if isinstance(val, str) and val:
                    pat_str = val
                    break

        if pat_str is not None:
            import tiktoken

            full_ranks = _load_tiktoken_raw(source_file)
            mergeable_ranks = {raw: tid for tid, (raw, _) in full_ranks.items()}
            enc = tiktoken.Encoding(
                name="sglang_token_map",
                pat_str=pat_str,
                mergeable_ranks=mergeable_ranks,
                special_tokens={},
            )

            def _encode_tiktoken(batch: List[str]) -> List[List[int]]:
                return enc.encode_ordinary_batch(batch)

            return _encode_tiktoken

        if os.path.isfile(os.path.join(local_dir, "tokenizer.json")):
            raise RuntimeError(
                f"Model directory {local_dir} contains both {vocab.source_format} and "
                "tokenizer.json without a pretokenize_regex in tokenizer_config.json; "
                "refusing to mix potentially incompatible token ID spaces for corpus counting."
            )

        try:
            from transformers import AutoTokenizer

            hf_tok = AutoTokenizer.from_pretrained(
                local_dir, trust_remote_code=trust_remote_code
            )

            def _encode_hf_tiktoken(batch: List[str]) -> List[List[int]]:
                out = hf_tok(batch, add_special_tokens=False, truncation=False)
                return out["input_ids"]

            return _encode_hf_tiktoken
        except Exception as exc:
            raise RuntimeError(
                f"Cannot tokenize corpus for raw tiktoken file {source_file}: "
                "neither a Hugging Face AutoTokenizer (try --trust-remote-code) nor "
                "pretokenize_regex in tokenizer_config.json is available."
            ) from exc

    # 3. vocab.json or AutoTokenizer authoritative source.
    from transformers import AutoTokenizer

    hf_tok = AutoTokenizer.from_pretrained(
        local_dir, trust_remote_code=trust_remote_code
    )

    def _encode_hf(batch: List[str]) -> List[List[int]]:
        out = hf_tok(batch, add_special_tokens=False, truncation=False)
        return out["input_ids"]

    return _encode_hf


def count_corpus_tokens(
    model_path: str,
    *,
    corpus_paths: Optional[Sequence[str]] = None,
    text_field: Optional[str] = None,
    hf_dataset: Optional[str] = None,
    hf_dataset_config: Optional[str] = None,
    hf_split: str = "train",
    max_samples: Optional[int] = None,
    batch_size: int = 256,
    trust_remote_code: bool = False,
    encode_fn: Optional[Callable[[str], Sequence[int]]] = None,
    vocab: Optional[VocabData] = None,
) -> collections.Counter[int]:
    """Tokenize local or Hugging Face corpora and count token frequencies."""
    if max_samples is not None and (
        isinstance(max_samples, bool)
        or not isinstance(max_samples, int)
        or max_samples <= 0
    ):
        raise ValueError(f"max_samples must be a positive integer, got {max_samples!r}")
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size <= 0
    ):
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")

    has_corpus_source = bool(corpus_paths) or hf_dataset is not None
    counts: collections.Counter[int] = collections.Counter()
    text_iter = _iter_corpus_texts(
        corpus_paths=corpus_paths,
        text_field=text_field,
        hf_dataset=hf_dataset,
        hf_dataset_config=hf_dataset_config,
        hf_split=hf_split,
        max_samples=max_samples,
    )

    if encode_fn is not None:
        for text in text_iter:
            counts.update(encode_fn(text))
    else:
        resolved_vocab = (
            vocab
            if vocab is not None
            else load_vocab_entries(model_path, trust_remote_code=trust_remote_code)
        )
        batch_encoder = _build_batch_encoder_for_vocab(
            resolved_vocab, trust_remote_code=trust_remote_code
        )
        batch: List[str] = []
        for text in text_iter:
            batch.append(text)
            if len(batch) >= batch_size:
                for ids in batch_encoder(batch):
                    counts.update(ids)
                batch.clear()
        if batch:
            for ids in batch_encoder(batch):
                counts.update(ids)

    if has_corpus_source and sum(c for c in counts.values() if c > 0) == 0:
        raise ValueError(
            "Corpus yielded 0 tokens; check corpus file contents, --text-field, "
            "or dataset split."
        )
    return counts


def parse_script_min_ratios(
    preset: str = "none",
    overrides: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    """Merge a named preset with repeatable ``SCRIPT=RATIO`` overrides."""
    if preset not in SCRIPT_PRESETS:
        raise ValueError(
            f"Unknown preset {preset!r}; expected one of {sorted(SCRIPT_PRESETS)}"
        )
    ratios = dict(SCRIPT_PRESETS[preset])
    for spec in overrides or ():
        if "=" not in spec:
            raise ValueError(
                f"Invalid --script-min-ratio {spec!r}; expected SCRIPT=FLOAT"
            )
        script, ratio_str = spec.split("=", 1)
        script = script.strip()
        if script not in KNOWN_SCRIPTS:
            raise ValueError(
                f"Unknown script {script!r}; supported scripts: {sorted(KNOWN_SCRIPTS)}"
            )
        try:
            ratio = float(ratio_str.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid ratio in --script-min-ratio {spec!r}") from exc
        if not math.isfinite(ratio) or ratio < 0.0 or ratio > 1.0:
            raise ValueError(
                f"Script ratio for {script!r} must be within [0.0, 1.0], got {ratio}"
            )
        if ratio == 0.0:
            ratios.pop(script, None)
        else:
            ratios[script] = ratio

    total = sum(ratios.values())
    if total > 1.0:
        raise ValueError(
            f"Sum of script minimum ratios must be <= 1.0, got {total:.4f} ({ratios})"
        )
    return ratios


def _validate_script_ratios(
    script_min_ratios: Optional[Mapping[str, float]],
) -> Dict[str, float]:
    if not script_min_ratios:
        return {}
    validated: Dict[str, float] = {}
    for script, ratio in script_min_ratios.items():
        if script not in KNOWN_SCRIPTS:
            raise ValueError(
                f"Unknown script {script!r}; supported scripts: {sorted(KNOWN_SCRIPTS)}"
            )
        val = float(ratio)
        if not math.isfinite(val) or val < 0.0 or val > 1.0:
            raise ValueError(
                f"Script ratio for {script!r} must be within [0.0, 1.0], got {val}"
            )
        if val > 0.0:
            validated[script] = val
    total = sum(validated.values())
    if total > 1.0:
        raise ValueError(
            f"Sum of script minimum ratios must be <= 1.0, got {total:.4f} ({validated})"
        )
    return validated


def _eligible_vocab_size(vocab: VocabData) -> int:
    return len(set(vocab.special_ids) | set(vocab.entries.keys()))


def _validate_target_size(vocab: VocabData, target_size: int) -> None:
    if isinstance(target_size, bool) or not isinstance(target_size, int):
        raise TypeError(f"target_size must be an int, got {type(target_size).__name__}")
    if target_size <= 0:
        raise ValueError(f"target_size must be positive, got {target_size}")
    if target_size >= vocab.vocab_size:
        raise ValueError(
            f"target_size ({target_size}) must be strictly smaller than vocab_size ({vocab.vocab_size})"
        )
    max_eligible = _eligible_vocab_size(vocab)
    if target_size > max_eligible:
        raise ValueError(
            f"target_size ({target_size}) exceeds eligible non-placeholder tokenizer IDs "
            f"({max_eligible}); choose a smaller --vocab-size or pass --include-reserved-specials"
        )


def select_token_map(
    vocab: VocabData,
    target_size: int,
    *,
    script_min_ratios: Optional[Mapping[str, float]] = None,
    token_counts: Optional[Mapping[int, int]] = None,
    include_bytes: bool = True,
    sort_ids: bool = True,
) -> torch.Tensor:
    """Select ``target_size`` hot token IDs via unified priority + script floors.

    Algorithm:
    1. Reserve ``must_include`` IDs (non-placeholder specials + optional
       single-byte tokens) and compute remaining budget ``rem``.
    2. Build a single priority order over eligible tokenizer tokens: observed
       corpus tokens sorted by ``(-count, id)``, followed by unobserved base
       tokens sorted by ``(rank_key, id)``.
    3. For each requested script floor ``int(rem * ratio)`` (best-effort,
       rounded down over remaining slots), admit the highest-priority tokens of
       that script. Because script buckets are disjoint, models whose natural
       top-``rem`` prefix already satisfies the floor suffer zero
       over-allocation. Shortfalls are logged as warnings.
    4. Fill remaining slots up to ``target_size`` strictly from eligible
       tokenizer IDs (never reintroducing excluded placeholders or empty holes).
    """
    _validate_target_size(vocab, target_size)
    ratios = _validate_script_ratios(script_min_ratios)

    selected: List[int] = []
    selected_set: set[int] = set()

    def _add(tid: int) -> None:
        if tid not in selected_set:
            selected.append(tid)
            selected_set.add(tid)

    for tid in vocab.special_ids:
        _add(tid)
    if include_bytes:
        for tid in vocab.single_byte_ids:
            _add(tid)

    if len(selected) > target_size:
        logger.warning(
            "must_include tokens (%d) exceed target_size (%d); truncating in priority order",
            len(selected),
            target_size,
        )
        selected = selected[:target_size]
        selected_set = set(selected)

    rem = target_size - len(selected)
    if rem > 0:
        observed_pairs: List[Tuple[int, int]] = []
        observed_set: set[int] = set()
        if token_counts:
            for tid, count in token_counts.items():
                if (
                    count > 0
                    and tid in vocab.entries
                    and tid not in selected_set
                    and tid not in vocab.placeholder_ids
                ):
                    observed_pairs.append((-int(count), int(tid)))
                    observed_set.add(int(tid))
        observed_pairs.sort()

        unobserved = [
            entry.id
            for entry in sorted(
                vocab.entries.values(), key=lambda e: (e.rank_key, e.id)
            )
            if entry.id not in selected_set and entry.id not in observed_set
        ]
        priority_ids = [tid for _, tid in observed_pairs] + unobserved

        if ratios:
            script_buckets: Dict[str, List[int]] = {s: [] for s in ratios}
            for tid in priority_ids:
                entry = vocab.entries.get(tid)
                if entry is not None and entry.script in script_buckets:
                    script_buckets[entry.script].append(tid)

            for script, ratio in ratios.items():
                floor = int(rem * ratio)
                admitted = 0
                for tid in script_buckets[script]:
                    if len(selected) >= target_size or admitted >= floor:
                        break
                    if tid not in selected_set:
                        _add(tid)
                        admitted += 1
                if admitted < floor:
                    logger.warning(
                        "Script floor shortfall for %r: requested %d (ratio=%.4f of %d remaining slots), "
                        "but only %d eligible candidates were available",
                        script,
                        floor,
                        ratio,
                        rem,
                        admitted,
                    )

        for tid in priority_ids:
            if len(selected) >= target_size:
                break
            _add(tid)

    if len(selected) != target_size:
        raise ValueError(
            f"Unable to fill target_size ({target_size}) from eligible tokenizer IDs "
            f"(filled {len(selected)})"
        )

    if sort_ids:
        selected.sort()

    return validate_token_map(
        selected, vocab_size=vocab.vocab_size, min_size=target_size
    )


def summarize_token_map(
    token_map: torch.Tensor,
    vocab: VocabData,
    *,
    token_counts: Optional[Mapping[int, int]] = None,
    script_min_ratios: Optional[Mapping[str, float]] = None,
    include_bytes: bool = True,
) -> Dict[str, Any]:
    """Compute script distribution, floor attainment, and corpus coverage stats."""
    ids = token_map.tolist()
    id_set = set(ids)
    special_set = set(vocab.special_ids)
    byte_set = set(vocab.single_byte_ids)
    must_include_set = special_set | byte_set if include_bytes else set(special_set)

    script_counts: collections.Counter[str] = collections.Counter()
    non_mandatory_script_counts: collections.Counter[str] = collections.Counter()
    num_specials = 0
    num_bytes = 0
    num_must_include = 0
    for tid in ids:
        if tid in special_set:
            num_specials += 1
        if tid in byte_set:
            num_bytes += 1
        if tid in must_include_set:
            num_must_include += 1
        if tid in special_set:
            script_counts["special"] += 1
        elif (entry := vocab.entries.get(tid)) is not None:
            script_counts[entry.script] += 1
            if tid not in must_include_set:
                non_mandatory_script_counts[entry.script] += 1
        else:
            script_counts["other"] += 1

    stats: Dict[str, Any] = {
        "source_format": vocab.source_format,
        "vocab_size": vocab.vocab_size,
        "selected_size": len(ids),
        "num_specials": num_specials,
        "num_single_bytes": num_bytes,
        "num_excluded_placeholders": len(vocab.placeholder_ids),
        "scripts": dict(script_counts.most_common()),
    }
    if script_min_ratios:
        rem = max(0, len(ids) - num_must_include)
        floors: Dict[str, Dict[str, int]] = {}
        for script, ratio in script_min_ratios.items():
            if ratio <= 0.0:
                continue
            requested = int(rem * ratio)
            achieved = non_mandatory_script_counts.get(script, 0)
            floors[script] = {
                "requested": requested,
                "achieved": achieved,
                "shortfall": max(0, requested - achieved),
            }
        stats["script_floors"] = floors
    if token_counts:
        total_occ = sum(c for c in token_counts.values() if c > 0)
        covered_occ = sum(
            c for tid, c in token_counts.items() if c > 0 and tid in id_set
        )
        stats["corpus_total_tokens"] = total_occ
        stats["corpus_unique_tokens"] = sum(1 for c in token_counts.values() if c > 0)
        stats["corpus_token_coverage"] = (
            covered_occ / total_occ if total_occ > 0 else 0.0
        )
    return stats


def save_token_map(
    token_map: Union[torch.Tensor, Sequence[int]],
    output_path: str,
    *,
    vocab_size: Optional[int] = None,
) -> torch.Tensor:
    """Validate and atomically save a token map tensor to ``output_path``."""
    validated = validate_token_map(token_map, vocab_size=vocab_size)
    abs_output = os.path.abspath(output_path)
    parent = os.path.dirname(abs_output)
    os.makedirs(parent, exist_ok=True)

    fd, tmp_path = tempfile.mkstemp(
        dir=parent,
        prefix=f".{os.path.basename(abs_output)}.",
        suffix=".tmp",
    )
    committed = False
    closed = False
    try:
        os.close(fd)
        closed = True
        torch.save(validated, tmp_path)
        os.replace(tmp_path, abs_output)
        committed = True
    finally:
        if not closed:
            try:
                os.close(fd)
            except OSError:
                pass
        if not committed and os.path.exists(tmp_path):
            os.unlink(tmp_path)
    return validated


def _build_token_map_internal(
    model_path: str,
    target_size: int,
    *,
    script_min_ratios: Optional[Mapping[str, float]] = None,
    corpus_paths: Optional[Sequence[str]] = None,
    text_field: Optional[str] = None,
    hf_dataset: Optional[str] = None,
    hf_dataset_config: Optional[str] = None,
    hf_split: str = "train",
    max_samples: Optional[int] = None,
    include_bytes: bool = True,
    include_reserved_specials: bool = False,
    sort_ids: bool = True,
    trust_remote_code: bool = False,
    encode_fn: Optional[Callable[[str], Sequence[int]]] = None,
) -> Tuple[
    torch.Tensor, VocabData, Optional[collections.Counter[int]], Dict[str, float]
]:
    ratios = _validate_script_ratios(script_min_ratios)
    local_dir = _resolve_model_dir(model_path, trust_remote_code=trust_remote_code)
    vocab = _load_vocab_entries_from_dir(
        local_dir,
        model_path,
        trust_remote_code=trust_remote_code,
        include_reserved_specials=include_reserved_specials,
    )
    # Fail fast before spending time scanning corpora.
    _validate_target_size(vocab, target_size)

    token_counts: Optional[collections.Counter[int]] = None
    if corpus_paths or hf_dataset is not None:
        token_counts = count_corpus_tokens(
            local_dir,
            corpus_paths=corpus_paths,
            text_field=text_field,
            hf_dataset=hf_dataset,
            hf_dataset_config=hf_dataset_config,
            hf_split=hf_split,
            max_samples=max_samples,
            trust_remote_code=trust_remote_code,
            encode_fn=encode_fn,
            vocab=vocab,
        )

    token_map = select_token_map(
        vocab,
        target_size,
        script_min_ratios=ratios,
        token_counts=token_counts,
        include_bytes=include_bytes,
        sort_ids=sort_ids,
    )
    return token_map, vocab, token_counts, ratios


def build_token_map(
    model_path: str,
    target_size: int,
    *,
    preset: str = "none",
    script_min_ratios: Optional[Mapping[str, float]] = None,
    corpus_paths: Optional[Sequence[str]] = None,
    text_field: Optional[str] = None,
    hf_dataset: Optional[str] = None,
    hf_dataset_config: Optional[str] = None,
    hf_split: str = "train",
    max_samples: Optional[int] = None,
    include_bytes: bool = True,
    include_reserved_specials: bool = False,
    sort_ids: bool = True,
    trust_remote_code: bool = False,
    encode_fn: Optional[Callable[[str], Sequence[int]]] = None,
) -> torch.Tensor:
    """End-to-end builder: load tokenizer, count optional corpus, select map."""
    if preset not in SCRIPT_PRESETS:
        raise ValueError(
            f"Unknown preset {preset!r}; expected one of {sorted(SCRIPT_PRESETS)}"
        )
    merged_ratios = dict(SCRIPT_PRESETS[preset])
    if script_min_ratios:
        merged_ratios.update(script_min_ratios)

    token_map, _, _, _ = _build_token_map_internal(
        model_path,
        target_size,
        script_min_ratios=merged_ratios,
        corpus_paths=corpus_paths,
        text_field=text_field,
        hf_dataset=hf_dataset,
        hf_dataset_config=hf_dataset_config,
        hf_split=hf_split,
        max_samples=max_samples,
        include_bytes=include_bytes,
        include_reserved_specials=include_reserved_specials,
        sort_ids=sort_ids,
        trust_remote_code=trust_remote_code,
        encode_fn=encode_fn,
    )
    return token_map


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m sglang.srt.speculative.token_map",
        description=(
            "Build a reduced speculative-decoding token map (.pt) from a "
            "target model's tokenizer for --speculative-token-map using "
            "tokenizer priors, corpus frequencies, or a hybrid of both."
        ),
    )
    parser.add_argument(
        "--model-path",
        required=True,
        help=(
            "Local target model/tokenizer directory or Hugging Face repo ID "
            "(<namespace>/<repo> or hf://<repo_id>)."
        ),
    )
    parser.add_argument(
        "--output",
        "-o",
        required=True,
        help="Destination path for the saved 1-D int64 .pt token map.",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=65536,
        help="Target reduced vocabulary size (default: 65536).",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(SCRIPT_PRESETS.keys()),
        default="none",
        help=(
            "Best-effort minimum script floor preset over remaining slots after "
            "specials and single bytes (default: none). Use 'bilingual-zh' or "
            "'multilingual' so epoch-split multilingual tokenizers retain "
            "non-English scripts."
        ),
    )
    parser.add_argument(
        "--script-min-ratio",
        action="append",
        default=None,
        metavar="SCRIPT=RATIO",
        help=(
            "Repeatable minimum fraction of remaining non-special/non-byte slots "
            f"reserved for a Unicode script ({', '.join(sorted(KNOWN_SCRIPTS))}), "
            "e.g. --script-min-ratio cjk=0.25. Overrides --preset entries."
        ),
    )
    parser.add_argument(
        "--corpus",
        action="append",
        default=None,
        help="Repeatable local .txt or .jsonl corpus path for frequency counting.",
    )
    parser.add_argument(
        "--text-field",
        default=None,
        help="JSONL/dataset field containing text (auto-detects messages/conversations/text/content).",
    )
    parser.add_argument(
        "--hf-dataset",
        default=None,
        help="Optional Hugging Face dataset ID (streamed) for frequency counting.",
    )
    parser.add_argument(
        "--hf-dataset-config",
        default=None,
        help="Optional Hugging Face dataset config/subset name.",
    )
    parser.add_argument(
        "--hf-split",
        default="train",
        help="Hugging Face dataset split (default: train).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum number of corpus lines/records to tokenize.",
    )
    parser.add_argument(
        "--no-include-bytes",
        action="store_true",
        help="Do not force-include all single-byte fallback tokens.",
    )
    parser.add_argument(
        "--include-reserved-specials",
        action="store_true",
        help="Include reserved/unused/placeholder special tokens.",
    )
    parser.add_argument(
        "--no-sort",
        action="store_true",
        help="Keep priority/frequency order instead of sorting ascending by token ID.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow custom tokenizer code when loading remote models.",
    )
    parser.add_argument(
        "--report-stats",
        action="store_true",
        help="Print per-script breakdown, floor attainment, and corpus coverage.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    ratios = parse_script_min_ratios(args.preset, args.script_min_ratio)
    include_bytes = not args.no_include_bytes
    token_map, vocab, token_counts, validated_ratios = _build_token_map_internal(
        args.model_path,
        args.vocab_size,
        script_min_ratios=ratios,
        corpus_paths=args.corpus,
        text_field=args.text_field,
        hf_dataset=args.hf_dataset,
        hf_dataset_config=args.hf_dataset_config,
        hf_split=args.hf_split,
        max_samples=args.max_samples,
        include_bytes=include_bytes,
        include_reserved_specials=args.include_reserved_specials,
        sort_ids=not args.no_sort,
        trust_remote_code=args.trust_remote_code,
    )
    save_token_map(token_map, args.output, vocab_size=vocab.vocab_size)

    print(
        f"Saved token map ({token_map.numel()} / {vocab.vocab_size} tokens, "
        f"format={vocab.source_format}) to {args.output}"
    )
    if args.report_stats:
        stats = summarize_token_map(
            token_map,
            vocab,
            token_counts=token_counts,
            script_min_ratios=validated_ratios,
            include_bytes=include_bytes,
        )
        print(
            f"  specials={stats['num_specials']} single_bytes={stats['num_single_bytes']} "
            f"excluded_placeholders={stats['num_excluded_placeholders']}"
        )
        script_parts = [
            f"{name}={count} ({100.0 * count / stats['selected_size']:.1f}%)"
            for name, count in stats["scripts"].items()
        ]
        print("  scripts: " + ", ".join(script_parts))
        if "script_floors" in stats:
            floor_parts = []
            for script, info in stats["script_floors"].items():
                part = f"{script}={info['achieved']}/{info['requested']}"
                if info["shortfall"] > 0:
                    part += f" (shortfall={info['shortfall']})"
                floor_parts.append(part)
            print("  script_floors: " + ", ".join(floor_parts))
        if "corpus_token_coverage" in stats:
            print(
                f"  corpus_coverage={100.0 * stats['corpus_token_coverage']:.2f}% "
                f"({stats['corpus_total_tokens']} tokens, "
                f"{stats['corpus_unique_tokens']} unique)"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
