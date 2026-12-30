#!/usr/bin/env python3
"""OpenAI-compatible HTTP server for glimmer-engine (Muse Glimmer 1.5 30B).

Uses Python stdlib ThreadingHTTPServer (zero external HTTP dependencies).
Loads glimmer_engine.dll via ctypes and formats Muse Glimmer ATEM chat prompts
using chat_template.jinja + tokenizer.json.
"""

from __future__ import annotations

import argparse
import base64
import ctypes
import datetime
import html
import http.server
import io
import json
import math
import os
import re
import select
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import unicodedata
import urllib.request
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

try:
    from cvec_loader import resolve_cvec_path
except ImportError:
    resolve_cvec_path = None  # type: ignore


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VOCAB_SIZE = 202048
DF_BLOCK_SIZE = 16

BOS_TOKEN_ID = 200000
EOS_TOKEN_ID = 200001
EOM_TOKEN_ID = 200007
EOT_TOKEN_ID = 200008
IMAGE_START_TOKEN_ID = 200080
IMAGE_END_TOKEN_ID = 200081
PATCH_TOKEN_ID = 200092
STOP_TOKEN_IDS = frozenset((EOS_TOKEN_ID, EOT_TOKEN_ID))

BOS_TOKEN_STR = "<|begin_of_text|>"
EOS_TOKEN_STR = "<|end_of_text|>"
EOM_TOKEN_STR = "<|eom|>"
EOT_TOKEN_STR = "<|eot|>"

REASONING_EFFORT_MAP = {
    "low": 8,
    "medium": 32,
    "high": 256,
    "xhigh": 512,
}

DEFAULT_MODEL_ID = "muse-glimmer-1.5-30b"
DEFAULT_DLL_PATH = str(Path(__file__).resolve().parent / "build" / ("poodle_engine.dll" if sys.platform == "win32" else "libpoodle_engine.so"))
DEFAULT_MODEL_PATH = ""
DEFAULT_DFLASH_PATH = ""
DEFAULT_TOKENIZER_DIR = ""


# ---------------------------------------------------------------------------
# Tokenizer (Rust `tokenizers` primary, pure-Python ByteLevel BPE fallback)
# ---------------------------------------------------------------------------

def _bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


class PurePythonGlimmerTokenizer:
    """Zero-dependency fallback tokenizer reading HuggingFace tokenizer.json or in-memory dict."""

    def __init__(self, tokenizer_json_or_dict: Any) -> None:
        if isinstance(tokenizer_json_or_dict, dict):
            data = tokenizer_json_or_dict
        else:
            with open(tokenizer_json_or_dict, "r", encoding="utf-8") as f:
                data = json.load(f)

        self.vocab: Dict[str, int] = data["model"]["vocab"]
        self.id_to_token: Dict[int, str] = {idx: tok for tok, idx in self.vocab.items()}

        self.added_tokens: Dict[str, int] = {}
        self.special_token_ids: set[int] = set()
        for entry in data.get("added_tokens", []):
            content = entry["content"]
            tid = int(entry["id"])
            self.added_tokens[content] = tid
            self.id_to_token[tid] = content
            if entry.get("special", False):
                self.special_token_ids.add(tid)

        # Build regex matching added/special tokens (longest first)
        if self.added_tokens:
            escaped = [re.escape(k) for k in sorted(self.added_tokens.keys(), key=len, reverse=True)]
            self._special_re: Optional[re.Pattern[str]] = re.compile("(" + "|".join(escaped) + ")")
        else:
            self._special_re = None

        self.bpe_ranks: Dict[Tuple[str, str], int] = {}
        for rank, pair in enumerate(data["model"].get("merges", [])):
            if isinstance(pair, list):
                a, b = pair[0], pair[1]
            else:
                a, b = pair.split(" ", 1)
            self.bpe_ranks[(a, b)] = rank

        self._byte_encoder = _bytes_to_unicode()
        self._byte_decoder = {v: k for k, v in self._byte_encoder.items()}
        self._bpe_cache: Dict[str, Tuple[str, ...]] = {}

    @staticmethod
    def _pretokenize_text(text: str) -> List[str]:
        """Approximate Llama-3/Glimmer Unicode pre-tokenizer without third-party `regex`."""
        pieces: List[str] = []
        n = len(text)
        i = 0

        def is_letter(ch: str) -> bool:
            return unicodedata.category(ch).startswith(("L", "M"))

        def is_digit(ch: str) -> bool:
            return unicodedata.category(ch).startswith("N")

        while i < n:
            ch = text[i]
            if ch in "\r\n":
                j = i + 1
                while j < n and text[j] in "\r\n":
                    j += 1
                pieces.append(text[i:j])
                i = j
            elif is_letter(ch):
                j = i + 1
                while j < n and is_letter(text[j]):
                    j += 1
                # Optional English contraction suffix
                for suf in ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d"):
                    if text[j : j + len(suf)].lower() == suf:
                        j += len(suf)
                        break
                pieces.append(text[i:j])
                i = j
            elif is_digit(ch):
                j = min(i + 3, n)
                k = i + 1
                while k < j and is_digit(text[k]):
                    k += 1
                pieces.append(text[i:k])
                i = k
            elif ch == " " and i + 1 < n and is_letter(text[i + 1]):
                j = i + 2
                while j < n and is_letter(text[j]):
                    j += 1
                for suf in ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d"):
                    if text[j : j + len(suf)].lower() == suf:
                        j += len(suf)
                        break
                pieces.append(text[i:j])
                i = j
            elif ch.isspace():
                j = i + 1
                while j < n and text[j].isspace() and text[j] not in "\r\n":
                    j += 1
                if j < n and text[j] not in "\r\n" and j - i > 1:
                    pieces.append(text[i : j - 1])
                    i = j - 1
                else:
                    pieces.append(text[i:j])
                    i = j
            else:
                j = i + 1
                while j < n and not text[j].isspace() and not is_letter(text[j]) and not is_digit(text[j]):
                    j += 1
                while j < n and text[j] in "\r\n/":
                    j += 1
                pieces.append(text[i:j])
                i = j
        return pieces

    def _bpe(self, token: str) -> Tuple[str, ...]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached

        word = list(token)
        if len(word) <= 1:
            res = tuple(word)
            self._bpe_cache[token] = res
            return res

        while len(word) > 1:
            best_rank = None
            best_pair = None
            for idx in range(len(word) - 1):
                pair = (word[idx], word[idx + 1])
                rank = self.bpe_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            first, second = best_pair
            new_word: List[str] = []
            idx = 0
            while idx < len(word):
                if idx < len(word) - 1 and word[idx] == first and word[idx + 1] == second:
                    new_word.append(first + second)
                    idx += 2
                else:
                    new_word.append(word[idx])
                    idx += 1
            word = new_word

        res = tuple(word)
        if len(self._bpe_cache) < 50000:
            self._bpe_cache[token] = res
        return res

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        ids: List[int] = [BOS_TOKEN_ID] if add_special_tokens else []
        segments = self._special_re.split(text) if self._special_re else [text]
        for seg in segments:
            if not seg:
                continue
            special_id = self.added_tokens.get(seg)
            if special_id is not None:
                ids.append(special_id)
                continue
            for piece in self._pretokenize_text(seg):
                encoded_piece = "".join(self._byte_encoder[b] for b in piece.encode("utf-8"))
                for bpe_tok in self._bpe(encoded_piece):
                    tid = self.vocab.get(bpe_tok)
                    if tid is not None:
                        ids.append(tid)
        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        out_parts: List[str] = []
        byte_buf = bytearray()

        def flush_bytes() -> None:
            if byte_buf:
                out_parts.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in ids:
            if skip_special_tokens and tid in self.special_token_ids:
                continue
            tok = self.id_to_token.get(tid, "")
            if tid in self.special_token_ids:
                flush_bytes()
                out_parts.append(tok)
            else:
                for ch in tok:
                    b = self._byte_decoder.get(ch)
                    if b is not None:
                        byte_buf.append(b)
                    else:
                        flush_bytes()
                        out_parts.append(ch)
        flush_bytes()
        return "".join(out_parts)


_LLAMA4_PRETOKENIZER_REGEX = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _extract_gguf_tokenizer_and_template(gguf_path: str) -> Tuple[Dict[str, Any], Optional[str]]:
    """Read tokenizer.ggml.* & tokenizer.chat_template directly from a GGUF file header."""
    wanted = {
        "tokenizer.ggml.tokens",
        "tokenizer.ggml.token_type",
        "tokenizer.ggml.merges",
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.add_bos_token",
        "tokenizer.chat_template",
    }

    def read_str(f: Any) -> str:
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", errors="replace")

    def skip_val(f: Any, vt: int) -> None:
        if vt in (0, 1, 7):
            f.seek(1, 1)
        elif vt in (2, 3):
            f.seek(2, 1)
        elif vt in (4, 5, 6):
            f.seek(4, 1)
        elif vt in (10, 11, 12):
            f.seek(8, 1)
        elif vt == 8:
            n = struct.unpack("<Q", f.read(8))[0]
            f.seek(n, 1)
        elif vt == 9:
            et, cnt = struct.unpack("<IQ", f.read(12))
            if et in (0, 1, 7):
                f.seek(cnt, 1)
            elif et in (2, 3):
                f.seek(cnt * 2, 1)
            elif et in (4, 5, 6):
                f.seek(cnt * 4, 1)
            elif et in (10, 11, 12):
                f.seek(cnt * 8, 1)
            else:
                for _ in range(cnt):
                    skip_val(f, et)

    def read_val(f: Any, vt: int) -> Any:
        if vt == 0: return struct.unpack("<B", f.read(1))[0]
        if vt == 1: return struct.unpack("<b", f.read(1))[0]
        if vt == 2: return struct.unpack("<H", f.read(2))[0]
        if vt == 3: return struct.unpack("<h", f.read(2))[0]
        if vt == 4: return struct.unpack("<I", f.read(4))[0]
        if vt == 5: return struct.unpack("<i", f.read(4))[0]
        if vt == 6: return struct.unpack("<f", f.read(4))[0]
        if vt == 7: return bool(struct.unpack("<B", f.read(1))[0])
        if vt == 8: return read_str(f)
        if vt == 10: return struct.unpack("<Q", f.read(8))[0]
        if vt == 11: return struct.unpack("<q", f.read(8))[0]
        if vt == 12: return struct.unpack("<d", f.read(8))[0]
        if vt == 9:
            et, cnt = struct.unpack("<IQ", f.read(12))
            if et == 8:
                return [read_str(f) for _ in range(cnt)]
            if et == 5:
                return list(struct.unpack(f"<{cnt}i", f.read(cnt * 4)))
            if et == 4:
                return list(struct.unpack(f"<{cnt}I", f.read(cnt * 4)))
            return [read_val(f, et) for _ in range(cnt)]
        raise ValueError(f"Unsupported GGUF metadata type: {vt}")

    meta: Dict[str, Any] = {}
    with open(gguf_path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a valid GGUF file: {gguf_path}")
        _ver, _n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        for _ in range(n_kv):
            key = read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            if key in wanted:
                meta[key] = read_val(f, vt)
                if len(meta) == len(wanted):
                    break
            else:
                skip_val(f, vt)

    tokens = meta.get("tokenizer.ggml.tokens")
    if not tokens:
        raise ValueError(f"GGUF file does not contain tokenizer.ggml.tokens: {gguf_path}")
    token_types = meta.get("tokenizer.ggml.token_type") or [1] * len(tokens)
    merges = meta.get("tokenizer.ggml.merges") or []
    bos_id = int(meta.get("tokenizer.ggml.bos_token_id", BOS_TOKEN_ID))
    add_bos = bool(meta.get("tokenizer.ggml.add_bos_token", True))
    bos_str = tokens[bos_id] if 0 <= bos_id < len(tokens) else BOS_TOKEN_STR

    vocab: Dict[str, int] = {}
    added_tokens: List[Dict[str, Any]] = []
    for idx, (tok, tt) in enumerate(zip(tokens, token_types)):
        if tt == 3:  # GGML_TOKEN_TYPE_CONTROL -> special added token
            added_tokens.append({
                "id": idx,
                "content": tok,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            })
        else:
            vocab[tok] = idx

    post_processor: Any = None
    if add_bos:
        post_processor = {
            "type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": bos_str, "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}],
            "pair": [
                {"SpecialToken": {"id": bos_str, "type_id": 0}},
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": bos_str, "type_id": 1}},
                {"Sequence": {"id": "B", "type_id": 1}},
            ],
            "special_tokens": {bos_str: {"id": bos_str, "ids": [bos_id], "tokens": [bos_str]}},
        }

    tok_dict: Dict[str, Any] = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": _LLAMA4_PRETOKENIZER_REGEX},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": True,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": post_processor,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": True,
            "use_regex": True,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": True,
            "vocab": vocab,
            "merges": merges,
        },
    }
    return tok_dict, meta.get("tokenizer.chat_template")


class GlimmerTokenizer:
    """Unified wrapper using `tokenizers.Tokenizer` when installed, else PurePython fallback.
    Supports loading from a directory with tokenizer.json OR directly from a GGUF file!
    """

    def __init__(self, tokenizer_dir: str = "", gguf_path: str = "") -> None:
        self.backend_name = "pure-python"
        self.gguf_chat_template: Optional[str] = None
        self._rust_tok = None
        self._py_tok = None

        tok_path = os.path.join(tokenizer_dir, "tokenizer.json") if tokenizer_dir else ""
        if tok_path and os.path.isfile(tok_path):
            try:
                from tokenizers import Tokenizer  # type: ignore

                tok = Tokenizer.from_file(tok_path)
                if not hasattr(tok, "encode") and hasattr(tok, "compile"):
                    tok = tok.compile()
                self._rust_tok = tok
                self.backend_name = "tokenizers"
            except ImportError:
                self._py_tok = PurePythonGlimmerTokenizer(tok_path)
            return

        if gguf_path and os.path.isfile(gguf_path):
            tok_dict, chat_tpl = _extract_gguf_tokenizer_and_template(gguf_path)
            self.gguf_chat_template = chat_tpl
            try:
                from tokenizers import Tokenizer  # type: ignore

                tok = Tokenizer.from_str(json.dumps(tok_dict))
                if not hasattr(tok, "encode") and hasattr(tok, "compile"):
                    tok = tok.compile()
                self._rust_tok = tok
                self.backend_name = "tokenizers(gguf)"
            except ImportError:
                self._py_tok = PurePythonGlimmerTokenizer(tok_dict)
                self.backend_name = "pure-python(gguf)"
            return

        raise FileNotFoundError(
            f"Neither tokenizer.json ({tok_path}) nor GGUF model ({gguf_path}) could be loaded."
        )

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        if self._rust_tok is not None:
            return list(self._rust_tok.encode(text, add_special_tokens=add_special_tokens).ids)
        assert self._py_tok is not None
        return self._py_tok.encode(text, add_special_tokens=add_special_tokens)

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        if self._rust_tok is not None:
            return self._rust_tok.decode(ids, skip_special_tokens=skip_special_tokens)
        assert self._py_tok is not None
        return self._py_tok.decode(ids, skip_special_tokens=skip_special_tokens)


# ---------------------------------------------------------------------------
# Chat Template Formatting (chat_template.jinja + ATEM fallback)
# ---------------------------------------------------------------------------

def _esc_text(value: Any) -> str:
    return (
        str(value)
        .replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
    )


def _esc_header(value: Any) -> str:
    return _esc_text(value).replace("\r", " ").replace("\n", " ")


def _esc_attr(value: Any) -> str:
    return (
        _esc_header(value)
        .replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _normalize_messages_for_template(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Ensure tool_call.function.arguments is a dict, as required by chat_template.jinja."""
    normalized: List[Dict[str, Any]] = []
    for msg in messages:
        m = dict(msg)
        if m.get("tool_calls"):
            new_tcs = []
            for tc in m["tool_calls"]:
                tc_copy = dict(tc)
                fn = dict(tc_copy.get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args) if args.strip() else {}
                        fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                    except json.JSONDecodeError:
                        fn["arguments"] = {"raw": args}
                elif args is None:
                    fn["arguments"] = {}
                tc_copy["function"] = fn
                new_tcs.append(tc_copy)
            m["tool_calls"] = new_tcs
        normalized.append(m)
    return normalized


class ChatFormatter:
    """Renders OpenAI chat requests using chat_template.jinja or GGUF chat_template (with pure-Python ATEM fallback)."""

    def __init__(self, tokenizer_dir: str = "", template_str: Optional[str] = None) -> None:
        tpl_path = os.path.join(tokenizer_dir, "chat_template.jinja") if tokenizer_dir else ""
        self._jinja_tpl = None
        self.backend_name = "pure-python-atem"

        src: Optional[str] = None
        src_origin = ""
        if tpl_path and os.path.isfile(tpl_path):
            with open(tpl_path, "r", encoding="utf-8") as f:
                src = f.read()
            src_origin = "jinja2"
        elif template_str:
            src = template_str
            src_origin = "jinja2(gguf)"

        if src:
            try:
                import jinja2  # type: ignore

                # Strip HuggingFace-specific {% generation %} / {% endgeneration %} tags
                src_clean = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", src)
                env = jinja2.Environment(
                    trim_blocks=True,
                    lstrip_blocks=True,
                    extensions=["jinja2.ext.loopcontrols"],
                )
                env.globals["raise_exception"] = self._raise_exception
                env.globals["strftime_now"] = lambda fmt: datetime.datetime.now().strftime(fmt)
                self._jinja_tpl = env.from_string(src_clean)
                self.backend_name = src_origin
            except ImportError:
                self._jinja_tpl = None

    @staticmethod
    def _raise_exception(msg: str) -> None:
        raise ValueError(msg)

    def render(
        self,
        messages: List[Dict[str, Any]],
        reasoning_effort: str = "xhigh",
        tools: Optional[List[Dict[str, Any]]] = None,
        response_format: Optional[Dict[str, Any]] = None,
        add_generation_prompt: bool = True,
    ) -> str:
        if reasoning_effort not in REASONING_EFFORT_MAP:
            raise ValueError(
                f"Unsupported reasoning_effort: {reasoning_effort!r}. "
                "Expected one of: low, medium, high, xhigh."
            )

        norm_messages = _normalize_messages_for_template(messages)

        if self._jinja_tpl is not None:
            return self._jinja_tpl.render(
                messages=norm_messages,
                bos_token=BOS_TOKEN_STR,
                add_generation_prompt=add_generation_prompt,
                reasoning_effort=reasoning_effort,
                tools=tools,
                response_format=response_format,
            )

        return self._render_fallback(
            norm_messages,
            reasoning_effort=reasoning_effort,
            tools=tools,
            response_format=response_format,
            add_generation_prompt=add_generation_prompt,
        )

    @staticmethod
    def _render_content(content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return _esc_text(content)
        parts: List[str] = []
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type", "")
            if ptype in ("image", "input_image", "image_url"):
                parts.append("<|patch|>")
            elif ptype in ("video", "input_video", "video_url"):
                parts.append("<|video|>")
            elif ptype in ("text", "input_text", "output_text"):
                parts.append(_esc_text(part.get("text", "")))
        return "".join(parts)

    @staticmethod
    def _render_atem(tc: Dict[str, Any]) -> str:
        fn = tc.get("function") or {}
        args = fn.get("arguments") or {}
        out = [f'<atem:function_calls>\n<atem:invoke name="{_esc_attr(fn.get("name", ""))}">\n']
        for k, v in args.items():
            out.append(f'<atem:parameter name="{_esc_attr(k)}">')
            if isinstance(v, bool):
                out.append("true" if v else "false")
            elif v is None:
                out.append("null")
            elif isinstance(v, (dict, list)):
                out.append(_esc_text(json.dumps(v)))
            else:
                out.append(_esc_text(v))
            out.append("</atem:parameter>\n")
        out.append("</atem:invoke>\n</atem:function_calls>")
        return "".join(out)

    def _render_fallback(
        self,
        messages: List[Dict[str, Any]],
        reasoning_effort: str,
        tools: Optional[List[Dict[str, Any]]],
        response_format: Optional[Dict[str, Any]],
        add_generation_prompt: bool,
    ) -> str:
        instructions: Optional[str] = None
        rest = messages
        if messages and messages[0].get("role") in ("system", "developer"):
            raw_sys = self._render_content(messages[0].get("content"))
            instructions = (
                raw_sys.replace("Reasoning effort", "Reasoning strength")
                .replace("Reasoning Effort", "Reasoning Strength")
                .replace("reasoning effort", "reasoning strength")
                .replace("REASONING EFFORT", "REASONING STRENGTH")
            )
            rest = messages[1:]

        sys_parts = [
            "You are an open source large language model trained by Meta Superintelligence Labs",
            "Knowledge cutoff: 2026-02-28.",
            f"Current date: {datetime.datetime.now().strftime('%Y-%m-%d')}.",
        ]
        if instructions:
            sys_parts.append(instructions)
        if tools:
            sys_parts.append(self._render_tool_defs_fallback(tools))
        if (
            isinstance(response_format, dict)
            and response_format.get("type") == "json_schema"
            and isinstance(response_format.get("json_schema"), dict)
            and isinstance(response_format["json_schema"].get("schema"), dict)
        ):
            schema_json = _esc_text(json.dumps(response_format["json_schema"]["schema"]))
            sys_parts.append(
                f"In your final response to the user's latest message the output must adhere to the following json schema: {schema_json}"
            )
        if "reasoning strength:" not in (instructions or "").lower():
            sys_parts.append(f"Reasoning strength: {REASONING_EFFORT_MAP[reasoning_effort]}.")
        sys_parts.append(self._render_valid_recipients_fallback(tools))

        chunks = [
            BOS_TOKEN_STR,
            "<|start|>system<|message|>",
            "\n\n".join(sys_parts),
            EOT_TOKEN_STR,
        ]

        for idx, msg in enumerate(rest):
            role = msg.get("role", "user")
            next_same = idx < len(rest) - 1 and rest[idx + 1].get("role") == role
            end_tok = EOM_TOKEN_STR if next_same else EOT_TOKEN_STR

            if role in ("system", "developer"):
                chunks.append(f"<|start|>{role}<|message|>{self._render_content(msg.get('content'))}{EOT_TOKEN_STR}")
            elif role == "user":
                chunks.append(f"<|start|>user<|message|>{self._render_content(msg.get('content'))}{EOT_TOKEN_STR}")
            elif role == "tool":
                tname = msg.get("name") or msg.get("tool_call_id") or "tool"
                chunks.append(
                    f'<|start|>tool {_esc_header(tname)}<|message|><tool_output name="{_esc_attr(tname)}">\n'
                    f'{self._render_content(msg.get("content"))}\n</tool_output>{EOT_TOKEN_STR}'
                )
            elif role == "assistant":
                reasoning = msg.get("reasoning_content") or msg.get("reasoning")
                if reasoning:
                    chunks.append(f"<|start|>assistant to=self<|message|>{_esc_text(reasoning)}{EOM_TOKEN_STR}")
                body = self._render_content(msg.get("content"))
                tcs = msg.get("tool_calls") or []
                if tcs:
                    if body:
                        chunks.append(f"<|start|>assistant to=commentary<|message|>{body}{EOM_TOKEN_STR}")
                    for tc_i, tc in enumerate(tcs):
                        fn_name = (tc.get("function") or {}).get("name", "")
                        tail = end_tok if tc_i == len(tcs) - 1 else EOM_TOKEN_STR
                        chunks.append(
                            f"<|start|>assistant to={_esc_header(fn_name)}<|message|>{self._render_atem(tc)}{tail}"
                        )
                elif body or not reasoning:
                    recipient = msg.get("recipient") or "user"
                    if recipient == "user":
                        end_turn = True
                    elif recipient in ("self", "commentary"):
                        end_turn = False
                    elif msg.get("end_turn") is not None:
                        end_turn = bool(msg["end_turn"])
                    else:
                        end_turn = False
                    chunks.append(
                        f"<|start|>assistant to={_esc_header(recipient)}<|message|>{body}"
                        f"{EOT_TOKEN_STR if end_turn else EOM_TOKEN_STR}"
                    )

        if add_generation_prompt:
            chunks.append("<|start|>assistant")
        return "".join(chunks)

    @staticmethod
    def _render_tool_defs_fallback(tools: List[Dict[str, Any]]) -> str:
        meta_lines = ['\n{"name": "", "description": ""}']
        fn_lines: List[str] = []
        for tool in tools:
            fn = tool.get("function", tool)
            name = fn.get("name", "")
            desc = fn.get("description") or ""
            params = fn.get("parameters") or {}
            if isinstance(params, dict) and len(params) == 0:
                p_str = '{"type": "object", "properties": {}, "additionalProperties": false}'
            elif isinstance(params, dict) and "additionalProperties" not in params:
                p_str = json.dumps(params)[:-1] + ', "additionalProperties": false}'
            else:
                p_str = json.dumps(params)
            fn_lines.append(
                f'\n{{"name": {_esc_text(json.dumps(name))}, '
                f'"description": {_esc_text(json.dumps(desc))}, '
                f'"parameters": {_esc_text(p_str)}}}'
            )
        return (
            "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
            'You can invoke a function by writing a "<atem:function_calls>" block like the following:\n'
            '<atem:function_calls>\n<atem:invoke name="$FUNCTION_NAME">\n'
            '<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>\n'
            "...\n</atem:invoke>\n</atem:function_calls>\n\n"
            "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
            "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
            "Here are the functions available in JSONSchema format:\n"
            "// Tool metadata" + "".join(meta_lines) + "\n// Function schemas" + "".join(fn_lines) + "\n\n"
            "Tool Use Constraints:\n"
            "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message."
        )

    @staticmethod
    def _render_valid_recipients_fallback(tools: Optional[List[Dict[str, Any]]]) -> str:
        recipients = ['"self"', '"commentary"']
        lines = [
            "Use the appropriate recipient for each message:\n",
            '- "self": private reasoning and tool planning.',
            '- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.',
        ]
        if tools:
            first = (tools[0].get("function") or tools[0]).get("name", "func")
            recipients.append(f'"[func_name] (e.g., {_esc_header(first)})"')
            lines.append('- "tool" or "[tool name]": the name of the tool to call.')
        recipients.append('"user"')
        lines.append(
            '- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user\'s reply; do not use for pre-tool updates or partial responses.'
        )
        lines.append(f"\n# Valid recipients: {', '.join(recipients)}.")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# ATEM Output Parser (batch & streaming)
# ---------------------------------------------------------------------------

_ATEM_HEADER_RE = re.compile(r"^\s*(?:<\|start\|>assistant\s*)?(?:to=([^\s<]+))?<\|message\|>")
_ATEM_INVOKE_RE = re.compile(
    r'<(?:atem:)?invoke\b[^>]*?\bname=["\']([^"\']+)["\'][^>]*>(.*?)</(?:atem:)?invoke>',
    re.DOTALL,
)
_ATEM_PARAM_RE = re.compile(
    r'<(?:atem:)?parameter\b[^>]*?\bname=["\']([^"\']+)["\'][^>]*>(.*?)</(?:atem:)?parameter>',
    re.DOTALL,
)
_SPECIAL_CLOSE_TAGS = (EOM_TOKEN_STR, EOT_TOKEN_STR, EOS_TOKEN_STR, "<|start|>")


def _build_tool_param_types(tools: Optional[List[Dict[str, Any]]]) -> Dict[str, Dict[str, set]]:
    """Map function_name -> {param_name: set of JSON schema types} for schema-aware ATEM parsing."""
    result: Dict[str, Dict[str, set]] = {}
    if not tools:
        return result

    def _extract_types(prop: Any) -> set:
        types: set = set()
        if not isinstance(prop, dict):
            return types
        t = prop.get("type")
        if isinstance(t, str):
            types.add(t)
        elif isinstance(t, list):
            for x in t:
                if isinstance(x, str):
                    types.add(x)
        for key in ("anyOf", "oneOf"):
            if isinstance(prop.get(key), list):
                for sub in prop[key]:
                    types.update(_extract_types(sub))
        return types

    def _add_fn(name: str, fn: Dict[str, Any]) -> None:
        if not name:
            return
        params = fn.get("parameters") or {}
        props = params.get("properties") if isinstance(params, dict) else None
        if isinstance(props, dict):
            result[name] = {k: _extract_types(v) for k, v in props.items()}
        else:
            result[name] = {}

    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") == "namespace":
            ns = str(tool.get("name") or "")
            for m in tool.get("tools") or []:
                mfn = m.get("function", m) if isinstance(m, dict) else {}
                mname = str(mfn.get("name") or "")
                if ns and mname:
                    _add_fn(f"{ns}.{mname}", mfn)
                elif mname:
                    _add_fn(mname, mfn)
        else:
            fn = tool.get("function", tool)
            if isinstance(fn, dict):
                _add_fn(str(fn.get("name") or ""), fn)
    return result


def _parse_atem_tool_calls(
    raw_body: str,
    start_index: int = 0,
    tool_param_types: Optional[Dict[str, Dict[str, set]]] = None,
    default_fn_name: str = "",
) -> List[Dict[str, Any]]:
    calls: List[Dict[str, Any]] = []

    def _extract_args(inner_text: str, fn_name: str) -> Dict[str, Any]:
        fn_schema = (tool_param_types or {}).get(fn_name, {})
        args: Dict[str, Any] = {}
        for pm in _ATEM_PARAM_RE.finditer(inner_text):
            k = html.unescape(pm.group(1))
            v_raw = pm.group(2)
            allowed_types = fn_schema.get(k)
            if allowed_types and "string" in allowed_types:
                # Per Muse Glimmer ATEM spec & llama.cpp muse-spark.cpp:
                # string parameters are passed verbatim, never JSON-parsed.
                args[k] = v_raw
            else:
                try:
                    args[k] = json.loads(v_raw)
                except Exception:
                    args[k] = v_raw
        return args

    for match in _ATEM_INVOKE_RE.finditer(raw_body):
        fn_name = html.unescape(match.group(1))
        inner = match.group(2)
        args = _extract_args(inner, fn_name)
        calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "index": start_index + len(calls),
                "type": "function",
                "function": {
                    "name": fn_name,
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
            }
        )

    # Fallback: Muse Glimmer sometimes omits the opening <atem:function_calls><atem:invoke name="...">
    # when the function name was already specified in `to=<fn_name><|message|>`, emitting
    # `<atem:parameter name="...">...</atem:parameter></atem:invoke></atem:function_calls>` directly!
    if not calls and default_fn_name and default_fn_name not in ("self", "user", "commentary", "tool"):
        fn_name = html.unescape(default_fn_name)
        has_param = bool(_ATEM_PARAM_RE.search(raw_body))
        has_close = ("</atem:invoke>" in raw_body) or ("</atem:function_calls>" in raw_body) or ("<atem:function_calls>" in raw_body)
        if has_param or has_close:
            args = _extract_args(raw_body, fn_name)
            calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:24]}",
                    "index": start_index,
                    "type": "function",
                    "function": {
                        "name": fn_name,
                        "arguments": json.dumps(args, ensure_ascii=False),
                    },
                }
            )
    return calls


def parse_atem_assistant_output(
    raw_text: str,
    tool_param_types: Optional[Dict[str, Dict[str, set]]] = None,
) -> Dict[str, Any]:
    """Parse complete assistant output into reasoning_content, content, and tool_calls."""
    text = raw_text
    for end_tok in (EOS_TOKEN_STR, EOT_TOKEN_STR):
        if end_tok in text:
            text = text.split(end_tok, 1)[0]

    # Split on <|eom|> or direct <|start|>assistant boundaries
    segments = re.split(r"<\|eom\|>|(?=<\|start\|>assistant\b)", text)
    reasoning_parts: List[str] = []
    content_parts: List[str] = []
    tool_calls: List[Dict[str, Any]] = []

    matched_any_header = False
    for seg in segments:
        if not seg and matched_any_header:
            continue
        m = _ATEM_HEADER_RE.match(seg)
        if m:
            matched_any_header = True
            recipient = m.group(1) or "user"
            body = seg[m.end():]
            if recipient == "self":
                cleaned = re.sub(r"<\|[^|>]+\|>", "", body)
                if cleaned:
                    reasoning_parts.append(cleaned)
            elif recipient in ("user", "commentary"):
                cleaned = re.sub(r"<\|[^|>]+\|>", "", body)
                if cleaned:
                    content_parts.append(cleaned)
            else:
                parsed = _parse_atem_tool_calls(
                    body,
                    start_index=len(tool_calls),
                    tool_param_types=tool_param_types,
                    default_fn_name=recipient,
                )
                if parsed:
                    tool_calls.extend(parsed)
                elif body.strip():
                    content_parts.append(re.sub(r"<\|[^|>]+\|>", "", body))
        else:
            # Check if ATEM tool call block appears even without header
            parsed = _parse_atem_tool_calls(
                seg, start_index=len(tool_calls), tool_param_types=tool_param_types
            )
            if parsed:
                tool_calls.extend(parsed)
            else:
                cleaned = re.sub(r"<\|[^|>]+\|>", "", seg)
                if cleaned:
                    content_parts.append(cleaned)

    return {
        "reasoning_content": "".join(reasoning_parts) if reasoning_parts else None,
        "content": "".join(content_parts) if content_parts else (None if tool_calls else ""),
        "tool_calls": tool_calls,
    }


def _safe_prefix_holdback(buf: str, tags: Tuple[str, ...] = _SPECIAL_CLOSE_TAGS) -> int:
    """Return length of safe prefix in `buf` that cannot be part of a trailing special tag."""
    last_lt = buf.rfind("<")
    if last_lt == -1:
        return len(buf)
    tail = buf[last_lt:]
    for tag in tags:
        if tag.startswith(tail):
            return last_lt
    return len(buf)


class AtemStreamParser:
    """Incremental state machine extracting reasoning_content, content, and tool_calls from SSE."""

    STATE_HEADER = 0
    STATE_REASONING = 1
    STATE_CONTENT = 2
    STATE_TOOL = 3

    def __init__(self, tool_param_types: Optional[Dict[str, Dict[str, set]]] = None) -> None:
        self.state = self.STATE_HEADER
        self.buf = ""
        self.tool_buf = ""
        self.tool_recipient = ""
        self.tool_index = 0
        self.saw_any_header = False
        self.tool_param_types = tool_param_types

    def feed(self, text: str) -> List[Dict[str, Any]]:
        self.buf += text
        events: List[Dict[str, Any]] = []

        while self.buf:
            if self.state == self.STATE_HEADER:
                m = _ATEM_HEADER_RE.match(self.buf)
                if m:
                    self.saw_any_header = True
                    recipient = m.group(1) or "user"
                    self.buf = self.buf[m.end():]
                    if recipient == "self":
                        self.state = self.STATE_REASONING
                    elif recipient in ("user", "commentary"):
                        self.state = self.STATE_CONTENT
                    else:
                        self.state = self.STATE_TOOL
                        self.tool_recipient = recipient
                        self.tool_buf = ""
                    continue

                # Could still be receiving header prefix
                stripped = self.buf.lstrip()
                if (
                    len(self.buf) < 96
                    and (
                        not stripped
                        or "<|start|>assistant".startswith(stripped)
                        or stripped.startswith("<|start|>assistant")
                        or stripped.startswith("to=")
                        or "to=".startswith(stripped)
                        or "<|message|>".startswith(stripped)
                    )
                    and "<|message|>" not in self.buf
                ):
                    break

                # Did not match ATEM header; treat as direct content
                self.state = self.STATE_CONTENT
                continue

            # In BODY states: look for <|eom|>, <|eot|>, <|end_of_text|>, or <|start|>
            close_idx = -1
            close_len = 0
            close_tag = ""
            for tag in _SPECIAL_CLOSE_TAGS:
                idx = self.buf.find(tag)
                if idx != -1 and (close_idx == -1 or idx < close_idx):
                    close_idx = idx
                    close_len = len(tag)
                    close_tag = tag

            if close_idx != -1:
                piece = self.buf[:close_idx]
                if close_tag == "<|start|>":
                    # Keep <|start|> in buffer so STATE_HEADER matches <|start|>assistant...
                    self.buf = self.buf[close_idx:]
                else:
                    self.buf = self.buf[close_idx + close_len :]
                self._emit_body_piece(piece, events)
                if self.state == self.STATE_TOOL and self.tool_buf:
                    parsed_tcs = _parse_atem_tool_calls(
                        self.tool_buf,
                        start_index=self.tool_index,
                        tool_param_types=self.tool_param_types,
                        default_fn_name=self.tool_recipient,
                    )
                    if parsed_tcs:
                        for tc in parsed_tcs:
                            self.tool_index += 1
                            events.append({"tool_calls": [tc]})
                    else:
                        sys.stderr.write(f"[warn] Unparsed STATE_TOOL buffer ({self.tool_recipient}): {self.tool_buf[:300]!r}\n")
                    self.tool_buf = ""
                    self.tool_recipient = ""
                if close_tag in (EOM_TOKEN_STR, "<|start|>"):
                    self.state = self.STATE_HEADER
                else:
                    self.buf = ""
                    break
            else:
                safe_len = _safe_prefix_holdback(self.buf)
                if safe_len == 0:
                    break
                piece = self.buf[:safe_len]
                self.buf = self.buf[safe_len:]
                self._emit_body_piece(piece, events)

        return events

    def finish(self) -> List[Dict[str, Any]]:
        events: List[Dict[str, Any]] = []
        if self.buf:
            if self.state == self.STATE_HEADER:
                m = _ATEM_HEADER_RE.match(self.buf)
                if m:
                    recipient = m.group(1) or "user"
                    rem = self.buf[m.end():]
                    if recipient == "self":
                        self.state = self.STATE_REASONING
                    elif recipient in ("user", "commentary"):
                        self.state = self.STATE_CONTENT
                    else:
                        self.state = self.STATE_TOOL
                        self.tool_recipient = recipient
                    self.buf = rem
                else:
                    self.state = self.STATE_CONTENT
            if self.buf:
                cleaned = re.sub(r"<\|[^|>]+\|>", "", self.buf)
                self.buf = ""
                self._emit_body_piece(cleaned, events)
        if self.state == self.STATE_TOOL and self.tool_buf:
            parsed_tcs = _parse_atem_tool_calls(
                self.tool_buf,
                start_index=self.tool_index,
                tool_param_types=self.tool_param_types,
                default_fn_name=self.tool_recipient,
            )
            if parsed_tcs:
                for tc in parsed_tcs:
                    self.tool_index += 1
                    events.append({"tool_calls": [tc]})
            else:
                sys.stderr.write(f"[warn] Unparsed STATE_TOOL buffer on finish ({self.tool_recipient}): {self.tool_buf[:300]!r}\n")
            self.tool_buf = ""
            self.tool_recipient = ""
        return events

    def _emit_body_piece(self, piece: str, events: List[Dict[str, Any]]) -> None:
        if not piece:
            return
        if self.state == self.STATE_REASONING:
            events.append({"reasoning_content": piece})
        elif self.state == self.STATE_CONTENT:
            events.append({"content": piece})
        elif self.state == self.STATE_TOOL:
            self.tool_buf += piece


# ---------------------------------------------------------------------------
# Incremental UTF-8 safe token decoder
# ---------------------------------------------------------------------------

class IncrementalTokenDecoder:
    """Decodes streamed token IDs in O(1) amortized time without splitting UTF-8 characters."""

    def __init__(self, tokenizer: GlimmerTokenizer) -> None:
        self.tok = tokenizer
        self.pending: List[int] = []

    def push(self, token_id: int) -> str:
        self.pending.append(token_id)
        decoded = self.tok.decode(self.pending, skip_special_tokens=False)
        if not decoded.endswith("\ufffd"):
            self.pending.clear()
            return decoded
        return ""

    def flush(self) -> str:
        if not self.pending:
            return ""
        decoded = self.tok.decode(self.pending, skip_special_tokens=False)
        self.pending.clear()
        return decoded


# ---------------------------------------------------------------------------
# Ctypes Engine Wrapper
# ---------------------------------------------------------------------------

def _add_windows_dll_dirs(dll_path: str) -> None:
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    dirs = [os.path.dirname(os.path.abspath(dll_path))]
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        dirs.extend([os.path.join(cuda_path, "bin"), os.path.join(cuda_path, "bin", "x64")])
    # Check standard NVIDIA CUDA toolkit installs on Windows
    cuda_root = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
    if os.path.isdir(cuda_root):
        for ver in sorted(os.listdir(cuda_root), reverse=True):
            dirs.append(os.path.join(cuda_root, ver, "bin", "x64"))
            dirs.append(os.path.join(cuda_root, ver, "bin"))
    for d in dirs:
        if os.path.isdir(d):
            try:
                os.add_dll_directory(d)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Muse Glimmer 1.5 Image Preprocessor (for mmproj Vision)
# ---------------------------------------------------------------------------

def _muse_glimmer_grid_size(img_w: int, img_h: int, patch_hw: int = 28, max_tokens: int = 1024) -> Tuple[int, int]:
    """Replicates transformers/llama.cpp get_aspect_ratio_preserving_size (mtmd-image.cpp:2184)."""
    i_nph = img_h / float(patch_hw)
    i_npw = img_w / float(patch_hw)
    ratio = (i_npw / i_nph) if i_nph > 0.0 else 1.0
    if i_nph * i_npw > float(max_tokens):
        i_nph = math.sqrt(float(max_tokens) / ratio)
        i_npw = i_nph * ratio
    hs = (int(math.floor(i_nph)), int(math.ceil(i_nph)))
    ws = (int(math.floor(i_npw)), int(math.ceil(i_npw)))
    target_ar = img_h / float(max(img_w, 1))
    best_nph = -1
    best_npw = -1
    best_d = 0.0
    for nph in hs:
        for npw in ws:
            if nph < 1 or npw < 1 or nph * npw > max_tokens:
                continue
            d = abs(nph / float(npw) - target_ar)
            if best_nph < 0 or d < best_d or (d == best_d and nph * npw > best_nph * best_npw):
                best_nph = nph
                best_npw = npw
                best_d = d
    if best_nph < 0:
        best_nph = max(1, int(round(i_nph)))
        best_npw = max(1, int(round(i_npw)))
    return best_npw * patch_hw, best_nph * patch_hw


def _load_and_preprocess_image(url_or_path: str) -> Tuple[Any, int, int]:
    """Decode base64 data URI / HTTP URL / local path into normalized float32 RGB HWC array."""
    try:
        from PIL import Image  # type: ignore
    except ImportError as exc:
        raise ValueError("Pillow (PIL) is required for vision/mmproj support. Install with: pip install Pillow") from exc

    raw_bytes: bytes
    if url_or_path.startswith("data:"):
        _, b64_part = url_or_path.split(",", 1)
        raw_bytes = base64.b64decode(b64_part)
    elif url_or_path.startswith(("http://", "https://")):
        req = urllib.request.Request(url_or_path, headers={"User-Agent": "glimmer-engine/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw_bytes = resp.read()
    else:
        p = url_or_path[7:] if url_or_path.startswith("file://") else url_or_path
        with open(p, "rb") as f:
            raw_bytes = f.read()

    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    tw, th = _muse_glimmer_grid_size(img.width, img.height, patch_hw=28, max_tokens=1024)
    if (img.width, img.height) != (tw, th):
        img = img.resize((tw, th), Image.Resampling.BICUBIC)
    raw_u8 = img.tobytes()
    # Normalize (pixel / 255.0 - 0.5) / 0.5 = pixel / 127.5 - 1.0
    scale = 1.0 / 127.5
    lut = [b * scale - 1.0 for b in range(256)]
    c_arr = (ctypes.c_float * len(raw_u8))(*(lut[b] for b in raw_u8))
    return c_arr, tw, th


def _extract_image_urls_from_messages(messages: List[Dict[str, Any]]) -> List[str]:
    """Extract ordered image URLs/data-URIs matching every <|patch|> emitted by chat_template.jinja."""
    urls: List[str] = []
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type", "")
            if ptype in ("image", "input_image", "image_url"):
                iu = part.get("image_url")
                if isinstance(iu, dict):
                    url = iu.get("url") or ""
                elif isinstance(iu, str):
                    url = iu
                else:
                    url = part.get("url") or part.get("image") or ""
                if url:
                    urls.append(str(url))
    return urls


class GlimmerNativeEngine:
    """Thread-safe ctypes wrapper around glimmer_engine.dll."""

    def __init__(
        self,
        dll_path: str,
        model_path: str,
        dflash_path: str = "",
        cvec_path: str = "",
        cvec_dose: float = 0.0,
        mmproj_path: str = "",
        max_ctx: int = 32768,
        tp_size: int = 2,
        use_cuda_graph: bool = True,
    ) -> None:
        if not os.path.isfile(dll_path):
            raise FileNotFoundError(f"glimmer_engine.dll not found at {dll_path}")
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"Model GGUF not found at {model_path}")

        _add_windows_dll_dirs(dll_path)
        self.lib = ctypes.CDLL(dll_path)
        self._bind_signatures()

        self.max_ctx = max_ctx
        self.tp_size = 1 if tp_size == 1 else 2
        self.dflash_enabled = bool(dflash_path and os.path.isfile(dflash_path))
        self.mmproj_path = mmproj_path if (mmproj_path and os.path.isfile(mmproj_path)) else ""
        self.lock = threading.Lock()

        self.handle = self.lib.glimmer_create_ex(
            model_path.encode("utf-8"),
            dflash_path.encode("utf-8") if self.dflash_enabled else b"",
            cvec_path.encode("utf-8") if cvec_path else b"",
            ctypes.c_float(cvec_dose),
            self.mmproj_path.encode("utf-8") if self.mmproj_path else b"",
            ctypes.c_int(max_ctx),
            ctypes.c_int(self.tp_size),
            ctypes.c_int(1 if use_cuda_graph else 0),
        )
        if not self.handle:
            raise RuntimeError("glimmer_create_ex() returned NULL (engine initialization failed; check GPU compatibility)")
        self.vision_enabled = bool(self.lib.glimmer_has_vision(self.handle))

    def _bind_signatures(self) -> None:
        lib = self.lib
        lib.glimmer_create_ex.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_float,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.glimmer_create_ex.restype = ctypes.c_void_p

        lib.glimmer_has_vision.argtypes = [ctypes.c_void_p]
        lib.glimmer_has_vision.restype = ctypes.c_int

        if hasattr(lib, "glimmer_get_live_prefill_tps"):
            lib.glimmer_get_live_prefill_tps.argtypes = [ctypes.c_void_p]
            lib.glimmer_get_live_prefill_tps.restype = ctypes.c_float

        lib.glimmer_prefill_tokens_chunk.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.glimmer_prefill_tokens_chunk.restype = ctypes.c_int

        lib.glimmer_prefill_image.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.glimmer_prefill_image.restype = ctypes.c_int

        lib.glimmer_destroy.argtypes = [ctypes.c_void_p]
        lib.glimmer_destroy.restype = None

        lib.glimmer_reset.argtypes = [ctypes.c_void_p]
        lib.glimmer_reset.restype = None

        lib.glimmer_prefill.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        lib.glimmer_prefill.restype = ctypes.c_int

        lib.glimmer_prefill_cached.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.glimmer_prefill_cached.restype = ctypes.c_int

        lib.glimmer_decode_step.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.glimmer_decode_step.restype = ctypes.c_int

        lib.glimmer_decode_dflash_step.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.glimmer_decode_dflash_step.restype = ctypes.c_int

        lib.glimmer_get_last_logits.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
        lib.glimmer_get_last_logits.restype = None

        lib.glimmer_sample_last_logits.argtypes = [
            ctypes.c_void_p,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_uint64,
        ]
        lib.glimmer_sample_last_logits.restype = ctypes.c_int

        lib.glimmer_sample_last_logits_ex.argtypes = [
            ctypes.c_void_p,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_uint64,
        ]
        lib.glimmer_sample_last_logits_ex.restype = ctypes.c_int

        if hasattr(lib, "glimmer_cancel"):
            lib.glimmer_cancel.argtypes = [ctypes.c_void_p]
            lib.glimmer_cancel.restype = None
        if hasattr(lib, "glimmer_clear_cancel"):
            lib.glimmer_clear_cancel.argtypes = [ctypes.c_void_p]
            lib.glimmer_clear_cancel.restype = None

    def request_cancel(self) -> None:
        if getattr(self, "handle", None) and hasattr(self.lib, "glimmer_cancel"):
            self.lib.glimmer_cancel(self.handle)

    def clear_cancel(self) -> None:
        if getattr(self, "handle", None) and hasattr(self.lib, "glimmer_clear_cancel"):
            self.lib.glimmer_clear_cancel(self.handle)

    def get_live_prefill_tps(self) -> float:
        if getattr(self, "handle", None) and hasattr(self.lib, "glimmer_get_live_prefill_tps"):
            return float(self.lib.glimmer_get_live_prefill_tps(self.handle))
        return 0.0

    def close(self) -> None:
        with self.lock:
            if getattr(self, "handle", None):
                self.lib.glimmer_destroy(self.handle)
                self.handle = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _sample_last(
        self,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
        repeat_penalty: float,
        recent_tokens: List[int],
        seed: int,
    ) -> int:
        if repeat_penalty > 1.0 and recent_tokens:
            tail = recent_tokens[-64:]
            c_rec = (ctypes.c_int * len(tail))(*tail)
            n_rec = len(tail)
        else:
            c_rec = None
            n_rec = 0
        return int(
            self.lib.glimmer_sample_last_logits_ex(
                self.handle,
                ctypes.c_float(temperature),
                ctypes.c_float(top_p),
                ctypes.c_int(top_k),
                ctypes.c_float(min_p),
                ctypes.c_float(repeat_penalty),
                c_rec,
                ctypes.c_int(n_rec),
                ctypes.c_uint64(seed),
            )
        )

    def generate_stream(
        self,
        prompt_tokens: List[int],
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float = 0.0,
        repeat_penalty: float = 1.0,
        seed: int = 0,
        use_dflash: bool = True,
        mm_segments: Optional[List[Tuple[str, Any]]] = None,
        on_state: Optional[Callable[[str], None]] = None,
        on_prefill_done: Optional[Callable[[float, float, int], None]] = None,
        on_decode_tokens: Optional[Callable[[int], None]] = None,
        on_done: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Iterable[Dict[str, Any]]:
        """Yield token events and a final summary event with timings under the engine lock."""
        if not prompt_tokens and not mm_segments:
            raise ValueError("Prompt must contain at least 1 token.")
        if len(prompt_tokens) >= self.max_ctx:
            raise ValueError(
                f"Prompt length ({len(prompt_tokens)}) exceeds or equals max_ctx ({self.max_ctx})."
            )

        avail = self.max_ctx - len(prompt_tokens)
        eff_max_tokens = max(1, min(max_tokens, avail))
        greedy = (temperature <= 1e-5 or top_k == 1) and repeat_penalty <= 1.0
        dflash_active = self.dflash_enabled and use_dflash

        with self.lock:
            if cancel_check and cancel_check():
                yield {"type": "done", "finish_reason": "cancelled", "timings": {}}
                return
            self.clear_cancel()
            if on_state:
                on_state("PREFILL")
            prefill_done_evt = threading.Event()
            watcher_thread: Optional[threading.Thread] = None
            if cancel_check:
                def _watch_disconnect() -> None:
                    while not prefill_done_evt.wait(0.08):
                        try:
                            if cancel_check():
                                self.request_cancel()
                                return
                        except Exception:
                            self.request_cancel()
                            return
                watcher_thread = threading.Thread(target=_watch_disconnect, daemon=True)
                watcher_thread.start()
            try:
                t_prefill_wall_0 = time.time()
                t_prefill_0 = time.perf_counter()
                total_prompt_n = len(prompt_tokens)
                cache_n = 0
                eval_n = total_prompt_n

                try:
                    if mm_segments:
                        self.lib.glimmer_reset(self.handle)
                        total_prompt_n = 0
                        first_tok = 0
                        for idx, (kind, payload) in enumerate(mm_segments):
                            is_last_seg = 1 if idx == len(mm_segments) - 1 else 0
                            if kind == "tokens":
                                if not payload:
                                    continue
                                c_tok = (ctypes.c_int * len(payload))(*payload)
                                total_prompt_n += len(payload)
                                first_tok = int(
                                    self.lib.glimmer_prefill_tokens_chunk(
                                        self.handle, c_tok, len(payload), ctypes.c_int(is_last_seg)
                                    )
                                )
                            elif kind == "image":
                                c_rgb, iw, ih = payload
                                n_img_toks = ctypes.c_int(0)
                                first_tok = int(
                                    self.lib.glimmer_prefill_image(
                                        self.handle,
                                        c_rgb,
                                        ctypes.c_int(iw),
                                        ctypes.c_int(ih),
                                        ctypes.c_int(is_last_seg),
                                        ctypes.byref(n_img_toks),
                                    )
                                )
                                total_prompt_n += int(n_img_toks.value)
                            if first_tok == -2:
                                break
                        eval_n = max(1, total_prompt_n)
                        avail = self.max_ctx - total_prompt_n
                        eff_max_tokens = max(1, min(max_tokens, max(avail, 1)))
                    else:
                        c_prompt = (ctypes.c_int * len(prompt_tokens))(*prompt_tokens)
                        cached_c = ctypes.c_int(0)
                        first_tok = int(
                            self.lib.glimmer_prefill_cached(
                                self.handle, c_prompt, len(prompt_tokens), ctypes.byref(cached_c)
                            )
                        )
                        cache_n = int(cached_c.value)
                        eval_n = max(1, len(prompt_tokens) - cache_n)
                finally:
                    prefill_done_evt.set()
                    if watcher_thread is not None:
                        watcher_thread.join(timeout=0.5)

                if first_tok == -2 or (cancel_check and cancel_check()):
                    print("[poodle] Prefill cancelled by client disconnect (partial prefix preserved in cache).", flush=True)
                    yield {"type": "done", "finish_reason": "cancelled", "timings": {}}
                    return

                if not greedy and not dflash_active:
                    first_tok = self._sample_last(
                        temperature, top_p, top_k, min_p, repeat_penalty, prompt_tokens[-64:], seed
                    )
                t_prefill_1 = time.perf_counter()
                t_prefill_wall_1 = time.time()
                if on_prefill_done:
                    on_prefill_done(t_prefill_wall_0, t_prefill_wall_1, eval_n)

                prompt_sec = max(t_prefill_1 - t_prefill_0, 1e-9)
                generated: List[int] = []
                finish_reason = "length"
                draft_n = 0
                draft_n_accepted = 0
                decode_loop_tokens = 0

                if first_tok in STOP_TOKEN_IDS:
                    finish_reason = "stop"
                    tim = self._build_timings(
                        prompt_n=total_prompt_n,
                        cache_n=cache_n,
                        prompt_sec=prompt_sec,
                        predicted_n=0,
                        decode_sec=0.0,
                        decode_loop_tokens=0,
                        draft_n=0,
                        draft_n_accepted=0,
                    )
                    if on_done:
                        on_done(tim)
                    yield {"type": "done", "finish_reason": finish_reason, "timings": tim}
                    return

                generated.append(first_tok)
                yield {"type": "token", "token_id": first_tok}

                if len(generated) >= eff_max_tokens:
                    tim = self._build_timings(
                        prompt_n=total_prompt_n,
                        cache_n=cache_n,
                        prompt_sec=prompt_sec,
                        predicted_n=len(generated),
                        decode_sec=0.0,
                        decode_loop_tokens=0,
                        draft_n=0,
                        draft_n_accepted=0,
                    )
                    if on_done:
                        on_done(tim)
                    yield {"type": "done", "finish_reason": "length", "timings": tim}
                    return

                if on_state:
                    on_state("DECODE")
                t_dec_0 = time.perf_counter()
                out_buf = (ctypes.c_int * DF_BLOCK_SIZE)()
                drafted_c = ctypes.c_int(0)
                step_seed = seed

                while len(generated) < eff_max_tokens:
                    if cancel_check and cancel_check():
                        finish_reason = "cancelled"
                        break
                    anchor = generated[-1]
                    if dflash_active:
                        got = int(
                            self.lib.glimmer_decode_dflash_step(
                                self.handle,
                                ctypes.c_int(anchor),
                                out_buf,
                                ctypes.byref(drafted_c),
                            )
                        )
                        drafted_step = int(drafted_c.value)
                        draft_n += drafted_step
                        if drafted_step > 0:
                            draft_n_accepted += max(0, got - 1)

                        stopped = False
                        emitted_this_step = 0
                        for i in range(got):
                            tok = int(out_buf[i])
                            decode_loop_tokens += 1
                            emitted_this_step += 1
                            if tok in STOP_TOKEN_IDS:
                                finish_reason = "stop"
                                stopped = True
                                break
                            generated.append(tok)
                            yield {"type": "token", "token_id": tok}
                            if len(generated) >= eff_max_tokens:
                                finish_reason = "length"
                                stopped = True
                                break
                        if on_decode_tokens and emitted_this_step > 0:
                            on_decode_tokens(emitted_this_step)
                        if stopped:
                            break
                    else:
                        nxt = int(self.lib.glimmer_decode_step(self.handle, ctypes.c_int(anchor)))
                        if not greedy:
                            if step_seed:
                                step_seed = (step_seed + 1) & 0xFFFFFFFFFFFFFFFF
                            nxt = self._sample_last(
                                temperature, top_p, top_k, min_p, repeat_penalty, generated, step_seed
                            )
                        decode_loop_tokens += 1
                        if on_decode_tokens:
                            on_decode_tokens(1)
                        if nxt in STOP_TOKEN_IDS:
                            finish_reason = "stop"
                            break
                        generated.append(nxt)
                        yield {"type": "token", "token_id": nxt}

                t_dec_1 = time.perf_counter()
                decode_sec = max(t_dec_1 - t_dec_0, 1e-9)
                tim = self._build_timings(
                    prompt_n=total_prompt_n,
                    cache_n=cache_n,
                    prompt_sec=prompt_sec,
                    predicted_n=len(generated),
                    decode_sec=decode_sec,
                    decode_loop_tokens=decode_loop_tokens,
                    draft_n=draft_n,
                    draft_n_accepted=draft_n_accepted,
                )
                if on_done:
                    on_done(tim)
                yield {"type": "done", "finish_reason": finish_reason, "timings": tim}
            finally:
                if on_state:
                    on_state("IDLE")

    @staticmethod
    def _build_timings(
        prompt_n: int,
        cache_n: int,
        prompt_sec: float,
        predicted_n: int,
        decode_sec: float,
        decode_loop_tokens: int,
        draft_n: int,
        draft_n_accepted: int,
    ) -> Dict[str, Any]:
        eval_n = max(1, prompt_n - cache_n)
        prompt_ms = prompt_sec * 1000.0
        prompt_tps = eval_n / prompt_sec if prompt_sec > 0 else 0.0
        decode_ms = decode_sec * 1000.0
        if decode_loop_tokens > 0 and decode_sec > 0:
            pred_tps = decode_loop_tokens / decode_sec
        else:
            pred_tps = 0.0
        return {
            "prompt_n": prompt_n,
            "cache_n": cache_n,
            "prompt_eval_n": eval_n,
            "prompt_ms": round(prompt_ms, 2),
            "prompt_per_second": round(prompt_tps, 2),
            "predicted_n": predicted_n,
            "predicted_ms": round(decode_ms, 2),
            "predicted_per_second": round(pred_tps, 2),
            "draft_n": draft_n,
            "draft_n_accepted": draft_n_accepted,
        }


# ---------------------------------------------------------------------------
# Live Hardware & Inference Telemetry (for /api/metrics & WebUI Dashboard)
# ---------------------------------------------------------------------------

class TelemetryMonitor:
    def __init__(
        self,
        host: str,
        port: int,
        model_id: str,
        preset_name: str,
        max_ctx: int,
        tp_size: int,
        dflash_enabled: bool,
        vision_enabled: bool,
        cvec_enabled: bool,
        cvec_dose: float,
        api_key_enabled: bool,
        live_prefill_tps_fn: Optional[Callable[[], float]] = None,
    ) -> None:
        self.host = host
        self.port = port
        self.model_id = model_id
        self.preset_name = preset_name
        self.max_ctx = max_ctx
        self.tp_size = tp_size
        self.dflash_enabled = dflash_enabled
        self.vision_enabled = vision_enabled
        self.cvec_enabled = cvec_enabled
        self.cvec_dose = cvec_dose
        self.api_key_enabled = api_key_enabled
        self._live_prefill_tps_fn = live_prefill_tps_fn
        self.start_ts = time.time()

        self._lock = threading.Lock()
        self._state = "IDLE"
        self._req_seq = 0
        self._requests: deque[Dict[str, Any]] = deque(maxlen=50)
        self._tps_history: deque[Dict[str, Any]] = deque(maxlen=240)
        self._sec_decode_tokens = 0
        self._pending_prefill_tps = 0.0
        self._hardware: Dict[str, Any] = {}
        self._recent_debug: deque[Dict[str, Any]] = deque(maxlen=10)
        self._total_prompt_tokens = 0
        self._total_decode_tokens = 0
        self._stop_evt = threading.Event()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()

    def set_state(self, state: str) -> None:
        with self._lock:
            self._state = state

    def set_last_debug(self, info: Dict[str, Any]) -> None:
        with self._lock:
            self._recent_debug.append(info)

    def get_last_debug(self) -> Dict[str, Any]:
        with self._lock:
            items = list(self._recent_debug)
            return {"recent": items, "last": items[-1] if items else {}}

    def add_decode_tokens(self, n: int) -> None:
        with self._lock:
            self._sec_decode_tokens += n

    def record_prefill(self, t0_wall: float, t1_wall: float, prompt_n: int) -> None:
        dt = max(t1_wall - t0_wall, 1e-6)
        rate = round(prompt_n / dt, 1)
        s0 = int(t0_wall)
        s1 = int(t1_wall)
        with self._lock:
            self._pending_prefill_tps = max(self._pending_prefill_tps, rate)
            for item in self._tps_history:
                if s0 <= item["t"] <= s1:
                    item["prefill_tps"] = max(item["prefill_tps"], rate)

    def record_request(self, endpoint: str, timings: Dict[str, Any]) -> None:
        prompt_n = int(timings.get("prompt_n") or 0)
        cache_n = int(timings.get("cache_n") or 0)
        eval_n = int(timings.get("prompt_eval_n") or max(prompt_n - cache_n, 0))
        prompt_ms = float(timings.get("prompt_ms") or 0.0)
        prompt_tps = float(timings.get("prompt_per_second") or 0.0)
        pred_n = int(timings.get("predicted_n") or 0)
        pred_ms = float(timings.get("predicted_ms") or 0.0)
        decode_tps = float(timings.get("predicted_per_second") or 0.0)
        draft_n = int(timings.get("draft_n") or 0)
        draft_acc = int(timings.get("draft_n_accepted") or 0)

        steps = (draft_n / 15.0) if draft_n > 0 else float(max(pred_n, 1))
        ms_per_step = (pred_ms / steps) if (steps > 0 and pred_ms > 0) else 0.0
        mean_len = (pred_n / steps) if (draft_n > 0 and steps > 0) else 1.0
        accept_pct = (100.0 * draft_acc / draft_n) if draft_n > 0 else 0.0

        with self._lock:
            self._req_seq += 1
            seq = self._req_seq
            self._total_prompt_tokens += eval_n
            self._total_decode_tokens += pred_n
            self._requests.append(
                {
                    "seq": seq,
                    "time": datetime.datetime.now().strftime("%H:%M:%S"),
                    "endpoint": endpoint,
                    "prompt_n": prompt_n,
                    "cache_n": cache_n,
                    "prompt_ms": round(prompt_ms, 2),
                    "prompt_tps": round(prompt_tps, 2),
                    "predicted_n": pred_n,
                    "predicted_ms": round(pred_ms, 2),
                    "decode_tps": round(decode_tps, 2),
                    "ms_per_step": round(ms_per_step, 2),
                    "mean_len": round(mean_len, 2),
                    "accept_pct": round(accept_pct, 1),
                }
            )

        ts = datetime.datetime.now().strftime("%H:%M:%S")
        cache_info = f" (cache {cache_n}, new {eval_n})" if cache_n > 0 else ""
        dflash_info = f", mean_len {mean_len:.2f}, acc {accept_pct:.1f}%" if draft_n > 0 else ""
        print(
            f"[{ts}] #{seq} | "
            f"prefill {prompt_n} tok{cache_info} {prompt_tps:.1f} t/s ({prompt_ms / 1000.0:.2f}s) | "
            f"decode {pred_n} tok {decode_tps:.2f} t/s ({ms_per_step:.1f} ms/step{dflash_info})",
            flush=True,
        )

    @staticmethod
    def _sample_hw() -> Dict[str, Any]:
        ram_used_gb = 0.0
        ram_total_gb = 0.0
        ram_pct = 0.0
        if os.name == "nt":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            ram_total_gb = st.ullTotalPhys / (1024 ** 3)
            ram_used_gb = (st.ullTotalPhys - st.ullAvailPhys) / (1024 ** 3)
            ram_pct = round(100.0 * ram_used_gb / ram_total_gb, 1) if ram_total_gb > 0 else 0.0

        gpus: List[Dict[str, Any]] = []
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=3,
                creationflags=0x08000000 if os.name == "nt" else 0,
            )
            for line in out.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 5:
                    idx = int(parts[0])
                    used = float(parts[1])
                    total = float(parts[2])
                    util = int(float(parts[3]))
                    temp = int(float(parts[4]))
                    gpus.append(
                        {
                            "gpu": idx,
                            "used_mib": int(used),
                            "total_mib": int(total),
                            "pct": round(100.0 * used / total, 1) if total > 0 else 0.0,
                            "util": util,
                            "temp": temp,
                        }
                    )
        except Exception:
            pass

        return {
            "ram_used_gb": round(ram_used_gb, 2),
            "ram_total_gb": round(ram_total_gb, 2),
            "ram_pct": ram_pct,
            "gpus": gpus,
        }

    def _poll_loop(self) -> None:
        tick = 0
        last_mono = time.perf_counter()
        while not self._stop_evt.is_set():
            if tick % 8 == 0:
                hw = self._sample_hw()
                with self._lock:
                    self._hardware = hw
            now_mono = time.perf_counter()
            dt = max(now_mono - last_mono, 0.05)
            last_mono = now_mono
            now_ts = int(time.time())
            now_lbl = datetime.datetime.now().strftime("%H:%M:%S")
            with self._lock:
                dec_toks = self._sec_decode_tokens
                self._sec_decode_tokens = 0
                pref_tps = self._pending_prefill_tps
                self._pending_prefill_tps = 0.0
                if pref_tps <= 0.0 and self._state == "PREFILL" and self._live_prefill_tps_fn is not None:
                    pref_tps = self._live_prefill_tps_fn()
                self._tps_history.append(
                    {
                        "t": now_ts,
                        "label": now_lbl,
                        "prefill_tps": round(pref_tps, 1),
                        "decode_tps": round(dec_toks / dt, 2) if dec_toks > 0 else 0.0,
                    }
                )
            tick += 1
            self._stop_evt.wait(0.25)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            reqs = list(self._requests)
            tps_hist = list(self._tps_history)
            hw = dict(self._hardware)
            state = self._state
            tot_p = self._total_prompt_tokens
            tot_d = self._total_decode_tokens
            tot_r = self._req_seq

        p_vals = [r["prompt_tps"] for r in reqs if r["prompt_tps"] > 0]
        d_vals = [r["decode_tps"] for r in reqs if r["decode_tps"] > 0]
        last = reqs[-1] if reqs else None
        last_tps = tps_hist[-1] if tps_hist else None
        summary = {
            "last_prompt_tps": last["prompt_tps"] if last else None,
            "peak_prompt_tps": max(p_vals) if p_vals else None,
            "avg_prompt_tps": (sum(p_vals) / len(p_vals)) if p_vals else None,
            "last_decode_tps": last["decode_tps"] if last else None,
            "peak_decode_tps": max(d_vals) if d_vals else None,
            "avg_decode_tps": (sum(d_vals) / len(d_vals)) if d_vals else None,
            "live_prefill_tps": last_tps["prefill_tps"] if last_tps else 0.0,
            "live_decode_tps": last_tps["decode_tps"] if last_tps else 0.0,
            "last_ms_per_step": last["ms_per_step"] if last else None,
            "last_mean_len": last["mean_len"] if last else None,
            "last_accept_pct": last["accept_pct"] if last else None,
            "total_requests": tot_r,
            "total_prompt_tokens": tot_p,
            "total_decode_tokens": tot_d,
        }
        return {
            "state": state,
            "host": self.host,
            "port": self.port,
            "model_id": self.model_id,
            "preset_name": self.preset_name,
            "max_ctx": self.max_ctx,
            "tp_size": self.tp_size,
            "dflash_enabled": self.dflash_enabled,
            "vision_enabled": self.vision_enabled,
            "cvec_enabled": self.cvec_enabled,
            "cvec_dose": self.cvec_dose,
            "api_key_enabled": self.api_key_enabled,
            "uptime_s": round(time.time() - self.start_ts, 1),
            "summary": summary,
            "hardware": hw,
            "tps_history": tps_hist,
            "requests": reqs,
        }


# ---------------------------------------------------------------------------
# HTTP Request Handler (OpenAI-Compatible API)
# ---------------------------------------------------------------------------

class ServerContext:
    def __init__(
        self,
        engine: GlimmerNativeEngine,
        tokenizer: GlimmerTokenizer,
        formatter: ChatFormatter,
        model_id: str,
        default_reasoning_effort: str,
        dflash_always: bool,
        default_sampling: Optional[Dict[str, Any]] = None,
        api_key: str = "",
        telemetry: Optional[TelemetryMonitor] = None,
    ) -> None:
        self.engine = engine
        self.tokenizer = tokenizer
        self.formatter = formatter
        self.model_id = model_id
        self.default_reasoning_effort = default_reasoning_effort
        self.dflash_always = dflash_always
        self.default_sampling = default_sampling or {}
        self.api_key = api_key
        self.telemetry = telemetry
        self.created_ts = int(time.time())


def _normalize_stop(stop_val: Any) -> List[str]:
    if not stop_val:
        return []
    if isinstance(stop_val, str):
        return [stop_val] if stop_val else []
    if isinstance(stop_val, list):
        return [str(s) for s in stop_val if isinstance(s, str) and s]
    return []


def _normalize_reasoning_effort(raw: Any, fallback: str = "high") -> str:
    if not raw or not isinstance(raw, str):
        return fallback
    val = raw.strip().lower()
    if val in REASONING_EFFORT_MAP:
        return val
    if val in ("none", "off", "minimal"):
        return "low"
    return fallback


def _extract_sampling_params(
    body: Dict[str, Any],
    engine: GlimmerNativeEngine,
    dflash_always: bool,
    defaults: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    defs = defaults or {}
    raw_temp = body.get("temperature")
    if raw_temp is None:
        if defs.get("temperature") is not None:
            temperature = float(defs["temperature"])
        else:
            temperature = 0.0 if engine.dflash_enabled else 0.7
    else:
        temperature = float(raw_temp)

    top_p = float(body.get("top_p") if body.get("top_p") is not None else defs.get("top_p", 0.95))
    top_k = int(body.get("top_k") if body.get("top_k") is not None else defs.get("top_k", 64))
    min_p = float(body.get("min_p") if body.get("min_p") is not None else defs.get("min_p", 0.0))
    raw_rp = body.get("repeat_penalty")
    if raw_rp is None:
        raw_rp = body.get("repetition_penalty")
    repeat_penalty = float(raw_rp if raw_rp is not None else defs.get("repeat_penalty", 1.0))
    max_tokens = int(
        body.get("max_tokens")
        or body.get("max_completion_tokens")
        or defs.get("max_tokens", 4096)
    )
    seed = int(body.get("seed") or 0)
    use_dflash = engine.dflash_enabled and (
        dflash_always or ((temperature <= 1e-5 or top_k == 1) and repeat_penalty <= 1.0)
    )

    return {
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": min_p,
        "repeat_penalty": repeat_penalty,
        "max_tokens": max_tokens,
        "seed": seed,
        "use_dflash": use_dflash,
        "stop": _normalize_stop(body.get("stop")),
    }


def _apply_stop_strings(text: str, stop_strings: List[str]) -> Tuple[str, bool]:
    if not stop_strings:
        return text, False
    earliest = -1
    for s in stop_strings:
        idx = text.find(s)
        if idx != -1 and (earliest == -1 or idx < earliest):
            earliest = idx
    if earliest != -1:
        return text[:earliest], True
    return text, False


class GlimmerHTTPHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    ctx: ServerContext

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, status: int, message: str, err_type: str = "invalid_request_error") -> None:
        self._send_json(
            status,
            {
                "error": {
                    "message": message,
                    "type": err_type,
                    "param": None,
                    "code": status,
                }
            },
        )

    def _is_client_disconnected(self) -> bool:
        sock = getattr(self, "connection", None)
        if sock is None:
            return True
        try:
            r, _, e = select.select([sock], [], [sock], 0.0)
            if e:
                return True
            if r:
                data = sock.recv(1, socket.MSG_PEEK)
                if len(data) == 0:
                    return True
            return False
        except (OSError, ValueError):
            return True

    def _start_sse(self) -> None:
        self.send_response(200)
        self._send_cors_headers()
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

    def _write_sse(self, data: Any) -> None:
        if isinstance(data, str):
            line = f"data: {data}\n\n".encode("utf-8")
        else:
            line = f"data: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")
        self.wfile.write(line)
        self.wfile.flush()

    def _read_json_body(self) -> Optional[Dict[str, Any]]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_error_json(400, "Invalid Content-Length header")
            return None
        if length <= 0:
            self._send_error_json(400, "Empty request body")
            return None
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._send_error_json(400, f"Malformed JSON body: {exc}")
            return None
        if not isinstance(parsed, dict):
            self._send_error_json(400, "JSON body must be an object")
            return None
        return parsed

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _check_api_key(self) -> bool:
        expected = self.ctx.api_key
        if not expected:
            return True
        auth = self.headers.get("Authorization", "")
        if auth.startswith("Bearer ") and auth[7:].strip() == expected:
            return True
        if self.headers.get("x-api-key", "").strip() == expected:
            return True
        self._send_error_json(401, "Invalid or missing API key", "authentication_error")
        return False

    def _send_html(self, status: int, html_text: str) -> None:
        body = html_text.encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/", "/dashboard"):
            dash_path = Path(__file__).resolve().parent / "dashboard.html"
            if dash_path.is_file():
                self._send_html(200, dash_path.read_text(encoding="utf-8"))
            else:
                self._send_error_json(404, "dashboard.html not found", "not_found_error")
            return
        if path == "/api/metrics":
            if self.ctx.telemetry is not None:
                self._send_json(200, self.ctx.telemetry.snapshot())
            else:
                self._send_json(200, {"state": "IDLE"})
            return
        if path == "/api/last":
            if self.ctx.telemetry is not None:
                self._send_json(200, self.ctx.telemetry.get_last_debug())
            else:
                self._send_json(200, {})
            return
        if path == "/health":
            self._send_json(200, {"status": "ok"})
            return
        if path == "/v1/models":
            if not self._check_api_key():
                return
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": self.ctx.model_id,
                            "object": "model",
                            "created": self.ctx.created_ts,
                            "owned_by": "poodle.cpp",
                            "max_model_len": self.ctx.engine.max_ctx,
                        }
                    ],
                },
            )
            return
        self._send_error_json(404, f"Unknown endpoint: {path}", "not_found_error")

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path not in ("/v1/completions", "/v1/chat/completions"):
            self._send_error_json(404, f"Unknown endpoint: {path}", "not_found_error")
            return
        if not self._check_api_key():
            return

        body = self._read_json_body()
        if body is None:
            return

        try:
            if path == "/v1/completions":
                self._handle_completions(body)
            else:
                self._handle_chat_completions(body)
        except ValueError as exc:
            self._send_error_json(400, str(exc), "invalid_request_error")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            self._send_error_json(500, f"Internal server error: {exc}", "server_error")

    # ------------------------------------------------------------------
    # /v1/completions
    # ------------------------------------------------------------------
    def _handle_completions(self, body: Dict[str, Any]) -> None:
        raw_prompt = body.get("prompt", "")
        if isinstance(raw_prompt, list) and all(isinstance(x, int) for x in raw_prompt):
            prompt_tokens = list(raw_prompt)
            prompt_str = ""
        else:
            if isinstance(raw_prompt, list):
                prompt_str = str(raw_prompt[0]) if raw_prompt else ""
            else:
                prompt_str = str(raw_prompt)
            add_bos = not prompt_str.startswith(BOS_TOKEN_STR)
            prompt_tokens = self.ctx.tokenizer.encode(prompt_str, add_special_tokens=add_bos)

        params = _extract_sampling_params(
            body, self.ctx.engine, self.ctx.dflash_always, self.ctx.default_sampling
        )
        stream = bool(body.get("stream", False))
        echo = bool(body.get("echo", False))
        model_name = str(body.get("model") or self.ctx.model_id)
        req_id = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        if len(prompt_tokens) >= self.ctx.engine.max_ctx:
            raise ValueError(
                f"Prompt length ({len(prompt_tokens)}) exceeds max_ctx ({self.ctx.engine.max_ctx})."
            )

        tel = self.ctx.telemetry
        gen = self.ctx.engine.generate_stream(
            prompt_tokens=prompt_tokens,
            max_tokens=params["max_tokens"],
            temperature=params["temperature"],
            top_p=params["top_p"],
            top_k=params["top_k"],
            min_p=params["min_p"],
            repeat_penalty=params["repeat_penalty"],
            seed=params["seed"],
            use_dflash=params["use_dflash"],
            on_state=tel.set_state if tel else None,
            on_prefill_done=tel.record_prefill if tel else None,
            on_decode_tokens=tel.add_decode_tokens if tel else None,
            on_done=(lambda tim: tel.record_request("/v1/completions", tim)) if tel else None,
            cancel_check=self._is_client_disconnected,
        )

        stop_strings = params["stop"]
        decoder = IncrementalTokenDecoder(self.ctx.tokenizer)
        max_stop_len = max((len(s) for s in stop_strings), default=0)

        if not stream:
            gen_ids: List[int] = []
            done_evt: Dict[str, Any] = {}
            for evt in gen:
                if evt["type"] == "token":
                    gen_ids.append(evt["token_id"])
                else:
                    done_evt = evt
            if done_evt.get("finish_reason") == "cancelled":
                return

            text = self.ctx.tokenizer.decode(gen_ids, skip_special_tokens=True)
            text, hit_stop = _apply_stop_strings(text, stop_strings)
            if echo and prompt_str:
                text = prompt_str + text
            finish_reason = "stop" if hit_stop else done_evt.get("finish_reason", "length")
            timings = done_evt.get("timings", {})
            usage = {
                "prompt_tokens": timings.get("prompt_n", len(prompt_tokens)),
                "completion_tokens": len(gen_ids),
                "total_tokens": timings.get("prompt_n", len(prompt_tokens)) + len(gen_ids),
                "prompt_tokens_details": {"cached_tokens": timings.get("cache_n", 0)},
            }
            self._send_json(
                200,
                {
                    "id": req_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "text": text,
                            "logprobs": None,
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": usage,
                    "timings": timings,
                },
            )
            return

        # Streaming SSE
        self._start_sse()
        pending = ""
        n_tokens = 0
        done_evt = {}
        hit_stop = False

        try:
            if echo and prompt_str:
                self._write_sse(
                    {
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "text": prompt_str, "logprobs": None, "finish_reason": None}],
                    }
                )

            for evt in gen:
                if evt["type"] == "token":
                    n_tokens += 1
                    piece = decoder.push(evt["token_id"])
                    if not piece:
                        continue
                    pending += piece
                    if stop_strings:
                        cut_text, hit = _apply_stop_strings(pending, stop_strings)
                        if hit:
                            if cut_text:
                                self._write_sse(
                                    {
                                        "id": req_id,
                                        "object": "text_completion",
                                        "created": created,
                                        "model": model_name,
                                        "choices": [{"index": 0, "text": cut_text, "logprobs": None, "finish_reason": None}],
                                    }
                                )
                            pending = ""
                            hit_stop = True
                            break
                        if len(pending) > max_stop_len:
                            emit_len = len(pending) - max_stop_len
                            chunk_txt = pending[:emit_len]
                            pending = pending[emit_len:]
                            self._write_sse(
                                {
                                    "id": req_id,
                                    "object": "text_completion",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [{"index": 0, "text": chunk_txt, "logprobs": None, "finish_reason": None}],
                                }
                            )
                    else:
                        self._write_sse(
                            {
                                "id": req_id,
                                "object": "text_completion",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "text": pending, "logprobs": None, "finish_reason": None}],
                            }
                        )
                        pending = ""
                else:
                    done_evt = evt
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            return
        finally:
            gen.close()

        if done_evt.get("finish_reason") == "cancelled":
            return

        if not hit_stop:
            tail = decoder.flush()
            pending += tail
            if pending:
                cut_text, hit_stop = _apply_stop_strings(pending, stop_strings)
                if cut_text:
                    self._write_sse(
                        {
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "text": cut_text, "logprobs": None, "finish_reason": None}],
                        }
                    )

        timings = done_evt.get("timings", {})
        finish_reason = "stop" if hit_stop else done_evt.get("finish_reason", "length")
        usage = {
            "prompt_tokens": timings.get("prompt_n", len(prompt_tokens)),
            "completion_tokens": timings.get("predicted_n", n_tokens),
            "total_tokens": timings.get("prompt_n", len(prompt_tokens)) + timings.get("predicted_n", n_tokens),
            "prompt_tokens_details": {"cached_tokens": timings.get("cache_n", 0)},
        }
        self._write_sse(
            {
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "text": "", "logprobs": None, "finish_reason": finish_reason}],
                "usage": usage,
                "timings": timings,
            }
        )
        self._write_sse("[DONE]")

    # ------------------------------------------------------------------
    # /v1/chat/completions
    # ------------------------------------------------------------------
    def _handle_chat_completions(self, body: Dict[str, Any]) -> None:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("'messages' must be a non-empty list")

        raw_effort = (
            body.get("reasoning_effort")
            or (body.get("reasoning") or {}).get("effort")
            or (body.get("chat_template_kwargs") or {}).get("reasoning_effort")
            or self.ctx.default_reasoning_effort
        )
        reasoning_effort = _normalize_reasoning_effort(raw_effort, self.ctx.default_reasoning_effort)
        tools = body.get("tools")
        response_format = body.get("response_format")

        prompt_str = self.ctx.formatter.render(
            messages=messages,
            reasoning_effort=str(reasoning_effort),
            tools=tools,
            response_format=response_format,
            add_generation_prompt=True,
        )
        prompt_tokens = self.ctx.tokenizer.encode(prompt_str, add_special_tokens=False)

        # Build multimodal segments if request contains images and mmproj is loaded
        mm_segments: Optional[List[Tuple[str, Any]]] = None
        image_urls = _extract_image_urls_from_messages(messages)
        if image_urls:
            if not self.ctx.engine.vision_enabled:
                raise ValueError("Image input received, but server was started without --mmproj.")
            patch_positions = [i for i, tid in enumerate(prompt_tokens) if tid == PATCH_TOKEN_ID]
            if len(patch_positions) != len(image_urls):
                raise ValueError(
                    f"Image count mismatch: {len(image_urls)} image(s) vs {len(patch_positions)} <|patch|> token(s)."
                )
            preprocessed = [_load_and_preprocess_image(u) for u in image_urls]
            mm_segments = []
            cursor = 0
            for p_idx, img_data in zip(patch_positions, preprocessed):
                prefix = prompt_tokens[cursor:p_idx] + [IMAGE_START_TOKEN_ID]
                mm_segments.append(("tokens", prefix))
                mm_segments.append(("image", img_data))
                cursor = p_idx + 1
                # Prepend <|image_end|> to next token segment
                if cursor <= len(prompt_tokens):
                    mm_segments.append(("tokens", [IMAGE_END_TOKEN_ID]))
            tail = prompt_tokens[cursor:]
            if tail:
                if mm_segments and mm_segments[-1][0] == "tokens":
                    mm_segments[-1] = ("tokens", mm_segments[-1][1] + tail)
                else:
                    mm_segments.append(("tokens", tail))
            # Merge adjacent token segments for fewer prefill calls
            merged_segs: List[Tuple[str, Any]] = []
            for k, v in mm_segments:
                if k == "tokens" and merged_segs and merged_segs[-1][0] == "tokens":
                    merged_segs[-1] = ("tokens", merged_segs[-1][1] + v)
                else:
                    merged_segs.append((k, v))
            mm_segments = merged_segs

        params = _extract_sampling_params(
            body, self.ctx.engine, self.ctx.dflash_always, self.ctx.default_sampling
        )
        stream = bool(body.get("stream", False))
        include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))
        model_name = str(body.get("model") or self.ctx.model_id)
        req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        if len(prompt_tokens) >= self.ctx.engine.max_ctx:
            raise ValueError(
                f"Prompt length ({len(prompt_tokens)}) exceeds max_ctx ({self.ctx.engine.max_ctx})."
            )

        tool_param_types = _build_tool_param_types(tools)

        tel = self.ctx.telemetry
        gen = self.ctx.engine.generate_stream(
            prompt_tokens=prompt_tokens,
            max_tokens=params["max_tokens"],
            temperature=params["temperature"],
            top_p=params["top_p"],
            top_k=params["top_k"],
            min_p=params["min_p"],
            repeat_penalty=params["repeat_penalty"],
            seed=params["seed"],
            use_dflash=params["use_dflash"],
            mm_segments=mm_segments,
            on_state=tel.set_state if tel else None,
            on_prefill_done=tel.record_prefill if tel else None,
            on_decode_tokens=tel.add_decode_tokens if tel else None,
            on_done=(lambda tim: tel.record_request("/v1/chat/completions", tim)) if tel else None,
            cancel_check=self._is_client_disconnected,
        )

        stop_strings = params["stop"]

        if not stream:
            gen_ids: List[int] = []
            done_evt: Dict[str, Any] = {}
            for evt in gen:
                if evt["type"] == "token":
                    gen_ids.append(evt["token_id"])
                else:
                    done_evt = evt
            if done_evt.get("finish_reason") == "cancelled":
                return

            raw_out = self.ctx.tokenizer.decode(gen_ids, skip_special_tokens=False)
            parsed = parse_atem_assistant_output(raw_out, tool_param_types=tool_param_types)

            hit_stop = False
            if parsed["content"] is not None and stop_strings:
                parsed["content"], hit_stop = _apply_stop_strings(parsed["content"], stop_strings)

            if parsed["tool_calls"]:
                finish_reason = "tool_calls"
            elif hit_stop:
                finish_reason = "stop"
            else:
                finish_reason = done_evt.get("finish_reason", "length")

            message_obj: Dict[str, Any] = {
                "role": "assistant",
                "content": parsed["content"],
            }
            if parsed["reasoning_content"] is not None:
                message_obj["reasoning_content"] = parsed["reasoning_content"]
            if parsed["tool_calls"]:
                message_obj["tool_calls"] = parsed["tool_calls"]

            if tel:
                tel.set_last_debug(
                    {
                        "stream": False,
                        "finish_reason": finish_reason,
                        "n_tools_offered": len(tools) if isinstance(tools, list) else 0,
                        "n_tool_calls": len(parsed["tool_calls"]),
                        "tool_names": [tc["function"]["name"] for tc in parsed["tool_calls"]],
                        "raw_out": raw_out[-1200:],
                    }
                )
            timings = done_evt.get("timings", {})
            usage = {
                "prompt_tokens": timings.get("prompt_n", len(prompt_tokens)),
                "completion_tokens": len(gen_ids),
                "total_tokens": timings.get("prompt_n", len(prompt_tokens)) + len(gen_ids),
                "prompt_tokens_details": {"cached_tokens": timings.get("cache_n", 0)},
            }
            self._send_json(
                200,
                {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": message_obj,
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": usage,
                    "timings": timings,
                },
            )
            return

        # Streaming SSE
        self._start_sse()
        decoder = IncrementalTokenDecoder(self.ctx.tokenizer)
        atem_parser = AtemStreamParser(tool_param_types=tool_param_types)
        n_tokens = 0
        done_evt = {}
        sent_role = False
        saw_tool_calls = False
        hit_stop = False
        raw_stream_parts: List[str] = []
        emitted_tool_names: List[str] = []

        def emit_delta(delta: Dict[str, Any]) -> None:
            nonlocal sent_role
            if not sent_role:
                delta = {"role": "assistant", **delta}
                sent_role = True
            self._write_sse(
                {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                }
            )

        try:
            # Send initial role chunk
            emit_delta({})

            for evt in gen:
                if evt["type"] == "token":
                    n_tokens += 1
                    text_piece = decoder.push(evt["token_id"])
                    if not text_piece:
                        continue
                    raw_stream_parts.append(text_piece)
                    for delta_ev in atem_parser.feed(text_piece):
                        if "tool_calls" in delta_ev:
                            saw_tool_calls = True
                            for tc in delta_ev["tool_calls"]:
                                emitted_tool_names.append(tc.get("function", {}).get("name", ""))
                        if "content" in delta_ev and stop_strings:
                            cut_txt, hit = _apply_stop_strings(delta_ev["content"], stop_strings)
                            if hit:
                                if cut_txt:
                                    emit_delta({"content": cut_txt})
                                hit_stop = True
                                break
                        emit_delta(delta_ev)
                    if hit_stop:
                        break
                else:
                    done_evt = evt
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            return
        finally:
            gen.close()

        if done_evt.get("finish_reason") == "cancelled":
            return

        if not hit_stop:
            tail_txt = decoder.flush()
            if tail_txt:
                raw_stream_parts.append(tail_txt)
                for delta_ev in atem_parser.feed(tail_txt):
                    if "tool_calls" in delta_ev:
                        saw_tool_calls = True
                        for tc in delta_ev["tool_calls"]:
                            emitted_tool_names.append(tc.get("function", {}).get("name", ""))
                    emit_delta(delta_ev)
            for delta_ev in atem_parser.finish():
                if "tool_calls" in delta_ev:
                    saw_tool_calls = True
                    for tc in delta_ev["tool_calls"]:
                        emitted_tool_names.append(tc.get("function", {}).get("name", ""))
                emit_delta(delta_ev)

        timings = done_evt.get("timings", {})
        if saw_tool_calls:
            finish_reason = "tool_calls"
        elif hit_stop:
            finish_reason = "stop"
        else:
            finish_reason = done_evt.get("finish_reason", "length")

        if tel:
            raw_joined = "".join(raw_stream_parts)
            tel.set_last_debug(
                {
                    "stream": True,
                    "finish_reason": finish_reason,
                    "n_tools_offered": len(tools) if isinstance(tools, list) else 0,
                    "n_tool_calls": len(emitted_tool_names),
                    "tool_names": emitted_tool_names,
                    "raw_out": raw_joined[-1200:],
                }
            )

        usage = {
            "prompt_tokens": timings.get("prompt_n", len(prompt_tokens)),
            "completion_tokens": timings.get("predicted_n", n_tokens),
            "total_tokens": timings.get("prompt_n", len(prompt_tokens)) + timings.get("predicted_n", n_tokens),
            "prompt_tokens_details": {"cached_tokens": timings.get("cache_n", 0)},
        }
        final_chunk: Dict[str, Any] = {
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
            "timings": timings,
        }
        if include_usage:
            final_chunk["usage"] = usage
            self._write_sse(final_chunk)
            self._write_sse(
                {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [],
                    "usage": usage,
                    "timings": timings,
                }
            )
        else:
            final_chunk["usage"] = usage
            self._write_sse(final_chunk)

        self._write_sse("[DONE]")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="OpenAI-compatible server for poodle.cpp")
    p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    p.add_argument("--dll", default=DEFAULT_DLL_PATH, help="Path to poodle_engine.dll")
    p.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Path to main model GGUF")
    p.add_argument("--dflash", default=DEFAULT_DFLASH_PATH, help="Path to DFlash-2 drafter GGUF")
    p.add_argument("--no-dflash", action="store_true", help="Disable DFlash-2 speculative decoding")
    p.add_argument(
        "--dflash-always",
        action="store_true",
        help="Use DFlash-2 greedy verification even when temperature > 0 is requested",
    )
    p.add_argument("--cvec", default="", help="Optional control vector path (.gguf, .safetensors, .pt, .npy, or folder)")
    p.add_argument("--cvec-dose", type=float, default=0.0, help="Control vector dose (default: 0.0)")
    p.add_argument("--mmproj", default="", help="Optional mmproj GGUF path for native CUDA Vision support")
    p.add_argument("--tp", type=int, default=2, choices=[1, 2], help="Number of Blackwell GPUs (1=single GPU e.g. RTX 5090, 2=dual GPU TP=2)")
    p.add_argument("--ctx", type=int, default=32768, help="Max context length (default: 32768)")
    p.add_argument("--no-graph", action="store_true", help="Disable CUDA Graphs")
    p.add_argument("--tokenizer-dir", default=DEFAULT_TOKENIZER_DIR, help="Directory with tokenizer.json and chat_template.jinja")
    p.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Served model ID for /v1/models")
    p.add_argument("--api-key", default=os.environ.get("GLIMMER_API_KEY", ""), help="Optional Bearer API key for /v1/* endpoints")
    p.add_argument("--preset-name", default="", help="Preset name shown on the WebUI dashboard")
    p.add_argument(
        "--reasoning-effort",
        default="high",
        choices=sorted(REASONING_EFFORT_MAP.keys()),
        help="Default reasoning_effort (default: high)",
    )
    p.add_argument("--temperature", type=float, default=None, help="Default sampling temperature (default: 0.0 with DFlash, else 0.7)")
    p.add_argument("--top-p", type=float, default=0.95, help="Default top_p (default: 0.95)")
    p.add_argument("--top-k", type=int, default=64, help="Default top_k (default: 64)")
    p.add_argument("--min-p", type=float, default=0.0, help="Default min_p (default: 0.0)")
    p.add_argument("--repeat-penalty", type=float, default=1.0, help="Default repeat_penalty (default: 1.0)")
    p.add_argument("--max-tokens", type=int, default=4096, help="Default max_tokens when omitted by client (default: 4096)")
    return p


def _auto_detect_tokenizer_dir(model_path: str) -> str:
    if not model_path:
        return ""
    parent = Path(model_path).resolve().parent
    if (parent / "tokenizer.json").is_file():
        return str(parent)
    if parent.is_dir():
        for sub in parent.iterdir():
            if sub.is_dir() and (sub / "tokenizer.json").is_file():
                return str(sub)
    return ""


def main() -> None:
    args = build_arg_parser().parse_args()

    if not args.model or not os.path.isfile(args.model):
        sys.stderr.write("Error: --model <path/to/model.gguf> is required (or use glimmer_launcher.py).\n")
        raise SystemExit(1)

    tok_dir = args.tokenizer_dir or _auto_detect_tokenizer_dir(args.model)
    has_tok_file = bool(tok_dir and os.path.isfile(os.path.join(tok_dir, "tokenizer.json")))

    t0 = time.perf_counter()
    if has_tok_file:
        print(f"[server] Loading tokenizer & chat template from {tok_dir}...")
        tokenizer = GlimmerTokenizer(tokenizer_dir=tok_dir)
        formatter = ChatFormatter(tokenizer_dir=tok_dir)
    else:
        print(f"[server] Loading tokenizer & chat template directly from GGUF ({os.path.basename(args.model)})...")
        tokenizer = GlimmerTokenizer(gguf_path=args.model)
        formatter = ChatFormatter(template_str=tokenizer.gguf_chat_template)
    print(
        f"[server] Tokenizer={tokenizer.backend_name}, Formatter={formatter.backend_name} "
        f"({time.perf_counter() - t0:.2f}s)"
    )

    dflash_path = "" if args.no_dflash else args.dflash
    if dflash_path and not os.path.isfile(dflash_path):
        print(f"[server] Warning: DFlash model not found at {dflash_path}; running without DFlash.")
        dflash_path = ""

    cvec_path = args.cvec
    if cvec_path and resolve_cvec_path is not None:
        try:
            cvec_path = resolve_cvec_path(cvec_path)
        except Exception as exc:
            print(f"[server] Warning: failed to resolve control vector '{cvec_path}': {exc}")
            cvec_path = ""
    mmproj_path = args.mmproj
    if mmproj_path and not os.path.isfile(mmproj_path):
        print(f"[server] Warning: mmproj not found at {mmproj_path}; running text-only.")
        mmproj_path = ""

    print(f"[server] Initializing GlimmerNativeEngine ({args.dll}, TP={args.tp})...")
    engine = GlimmerNativeEngine(
        dll_path=args.dll,
        model_path=args.model,
        dflash_path=dflash_path,
        cvec_path=cvec_path,
        cvec_dose=args.cvec_dose if cvec_path else 0.0,
        mmproj_path=mmproj_path,
        max_ctx=args.ctx,
        tp_size=args.tp,
        use_cuda_graph=not args.no_graph,
    )
    print(
        f"[server] Engine ready (TP={engine.tp_size}, max_ctx={args.ctx}, dflash={engine.dflash_enabled}, "
        f"vision={engine.vision_enabled}, cvec={bool(cvec_path)}, cuda_graph={not args.no_graph})"
    )

    telemetry = TelemetryMonitor(
        host=args.host,
        port=args.port,
        model_id=args.model_id,
        preset_name=args.preset_name or args.model_id,
        max_ctx=args.ctx,
        tp_size=engine.tp_size,
        dflash_enabled=engine.dflash_enabled,
        vision_enabled=engine.vision_enabled,
        cvec_enabled=bool(cvec_path and args.cvec_dose != 0.0),
        cvec_dose=args.cvec_dose,
        api_key_enabled=bool(args.api_key),
        live_prefill_tps_fn=engine.get_live_prefill_tps,
    )

    default_sampling = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_p": args.min_p,
        "repeat_penalty": args.repeat_penalty,
        "max_tokens": args.max_tokens,
    }

    ctx = ServerContext(
        engine=engine,
        tokenizer=tokenizer,
        formatter=formatter,
        model_id=args.model_id,
        default_reasoning_effort=args.reasoning_effort,
        dflash_always=args.dflash_always,
        default_sampling=default_sampling,
        api_key=args.api_key,
        telemetry=telemetry,
    )

    class BoundHandler(GlimmerHTTPHandler):
        pass

    BoundHandler.ctx = ctx

    httpd = http.server.ThreadingHTTPServer((args.host, args.port), BoundHandler)
    httpd.daemon_threads = True

    def _shutdown_handler(signum: int, frame: Any) -> None:
        print("\n[server] Shutting down...")
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown_handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _shutdown_handler)

    disp_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    print(f"[server] API Endpoint:    http://{args.host}:{args.port}/v1 (model={args.model_id})")
    print(f"[server] WebUI Dashboard: http://{disp_host}:{args.port}/dashboard")
    if args.api_key:
        print(f"[server] API Key auth:    ENABLED (Bearer token required for /v1/*)")
    try:
        httpd.serve_forever()
    finally:
        telemetry.stop()
        httpd.server_close()
        engine.close()
        print("[server] Stopped cleanly.")


if __name__ == "__main__":
    main()
