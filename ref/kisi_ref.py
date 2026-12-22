#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh
"""KISI reference reader and writer (KISI Format Specification 4.2.0, container KISI0004 minor 0, 1 and 2).

With --spek 4.3 (Kisi(..., reader_minor=3)) it also reads the 4.3 container (KISI Format Specification 4.3.0,
final 17 Dec 2026), minor 3: profile version 2 (RoPE scaling, EOS list, sampling defaults, MTP; rules R02 and R05)
and, in minor 3 files, strict JSON for the provenance card and the self-test (rules J01-J03, checked in the five
steps of 4.3 section 4); minor 0-2 files keep the 4.2 rules. Its Level 2 dump adds value_root and, for files with
embedded state, "states" (S01/S02, 4.3 section 6). The default stays exactly 4.2.

With --spek 4.4 (reader_minor=4) it reads the 4.4 DRAFT (KISI-FORMAT-4.4.md, draft 2, not final), minor 4: QPACK
modes nvfp4 / mxfp4 / mxfp8 and affine 1-bit (rules Q01, Q03, Q05), layer kind 7 and profile family 4
(inkling2_loop; rules R02, R06, L05, H07).

Python standard library only (numpy is used when present, only to speed up dequantisation).
The file is treated as UNTRUSTED: every rule of spec section 13 is checked before any byte is used.

CLI:
    kisi_ref.py check  FILE            exit 0 valid, 1 rejected (reason on stderr: "RULE-ID: message")
    kisi_ref.py verify FILE            check, then hash every tensor's bytes against its SHA-256 (rule D03)
    kisi_ref.py dump   FILE            JSON for the conformance suite (header, sections, tensors with digests)
    kisi_ref.py tensor FILE NAME [ROW] dequantised values as JSON (Q4 matrices by base name, without .qs/.sc)
    kisi_ref.py value-root FILE        value_root (4.3): SHA-256 over the logical tensor values and profile
    add --spek 4.3 (or 4.4, draft) after the command to read as a 4.3 (4.4) reader

Module:
    from kisi_ref import Kisi, Rejected, write_kisi
"""
import hashlib
import json
import math
import mmap
import os
import re
import struct
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # python -I does not add the script's folder
import ed25519_ref as _ed  # noqa: E402

try:
    import numpy as _np
except ImportError:  # pragma: no cover
    _np = None

MAGIC = b"KISI0004"
VERSION = 4
MINOR_MAX = 2                     # highest format_minor this reader understands
SPEC = "4.2.0"
SPEC_43 = "4.3.0"                 # reader_minor 3: final 17 Dec 2026
SPEC_DRAFT = SPEC_43              # old name, kept for callers written before 4.3 was final
SPEC_44 = "4.4.0-draft2"          # reader_minor 4: draft, not final
READER_MINORS = (2, 3, 4)
ALIGN = 16384
TENSOR_ALIGN = 64
NAME_LEN = 96
MAX = dict(layers=256, dim=16384, experts=1024, vocab=1 << 20, tensors=65536, meta=256 << 20)

DTYPES = ["F32", "F16", "BF16", "Q8_0", "Q4_0_QS", "Q4_0_SC", "I32", "U8", "QPACK"]
DTYPES_FOR_MINOR = {0: 8, 1: 8, 2: 9, 3: 9, 4: 9}     # number of dtype codes defined per minor
QBITS = (2, 3, 4, 5, 6, 8)
QBITS_44 = (1,) + QBITS           # 4.4: affine 1-bit
QMODES = {1: "affine", 2: "nvfp4", 3: "mxfp4", 4: "mxfp8"}
QMODE_FIXED = {2: (4, 16), 3: (4, 32), 4: (8, 32)}      # 4.4: (qbits, qgroup) of the float modes
QGROUPS = (32, 64, 128)
NONE32 = 0xFFFFFFFF
LAYER_KINDS = {0: {1: "kisi3", 2: "delta", 3: "attention", 4: "eq_moe"}}
LAYER_KINDS[1] = {**LAYER_KINDS[0], 5: "qdelta", 6: "qattn"}
LAYER_KINDS[2] = LAYER_KINDS[1]
LAYER_KINDS[3] = LAYER_KINDS[2]
LAYER_KINDS[4] = {**LAYER_KINDS[3], 7: "inkling"}       # 4.4: only with profile family 4
TOKENIZERS = {0: "byte", 1: "bpe", 2: "unigram"}
ROLES = ["?", "bos", "eos", "pad", "unk", "image_begin", "image_end", "audio_begin", "audio_end",
         "tool_call_begin", "tool_call_end", "tool_result_begin", "tool_result_end",
         "turn_system", "turn_user", "turn_assistant", "turn_end", "think_begin", "think_end", "interrupt"]
SECTIONS = ["tensors", "layers", "tokenizer", "special_tokens", "provenance", "modality", "profile",
            "tensor_ext", "files", "shards", "selftest"]
SECTIONS_USED = {0: 6, 1: 7, 2: 11, 3: 11, 4: 11}   # slots in use per minor; the rest MUST be zero
SECTIONS_OPTIONAL = {6, 8, 9, 10}     # may be (0, 0)
ROOT_TAG = b"KISI0004 root v1"        # 16 bytes, prefix of the signed message
SHARD_MAGIC = b"KISISHD1"
_EXT = struct.Struct("<IBBHII32s")          # 48 B tensor_ext record
_SHARDREC = struct.Struct("<96sQQQQ32s")    # 160 B shard record
_FILEREC = struct.Struct("<96sQQ32s")       # 144 B embedded-file record
_SHDR = struct.Struct("<8sIIIIQQQ16s")      # 64 B used of the 16384-byte shard header

_HDR = struct.Struct("<8s12I2I7Q")          # 120 B, then 16 x (u64 offset, u64 bytes) at 120, reserved at 376
_TENSOR = struct.Struct("<96sII4QQQiI")     # 160 B
_LAYER = struct.Struct("<8IQQ")             # 48 B
_TOKH = struct.Struct("<4I64sQ")            # 88 B
_SPECIAL = struct.Struct("<Ii56s")          # 64 B
_MODAL = struct.Struct("<16I16I")           # 128 B
_PROFILE = struct.Struct("<24I3d")          # 120 B used of 256
_PROFILE3 = struct.Struct("<16IQII32s3I")    # family 3 extension at offset 128 (124 B)
_PROFILE_V2 = struct.Struct("<I4fI3III8I5f4I")  # 4.3: common block of profile version 2 (112 B)
PROFILE_V2_AT = {1: 120, 2: 120, 3: 256, 4: 256}       # offset of that block inside the profile, per family
PROFILE_V2_KEYS = ["rope_type", "rope_factor", "yarn_beta_fast", "yarn_beta_slow", "yarn_attn_factor",
                   "rope_orig_ctx", "mrope0", "mrope1", "mrope2", "mrope_interleaved", "n_eos",
                   "eos0", "eos1", "eos2", "eos3", "eos4", "eos5", "eos6", "eos7",
                   "temperature", "top_p", "min_p", "repetition_penalty", "presence_penalty",
                   "top_k", "mtp_layers", "mtp_dedicated_emb", "rope_flags"]
ROPE_TYPES = {0: "default", 1: "linear", 2: "yarn"}
STATE_DTYPES = ("F32", "F16", "BF16")           # 4.3, section 6: dtypes of konv, k and v state tensors
DELTA_DTYPES = ("F32",)                         # 4.3, section 6 (v4): delta state is F32 only
NAN32 = 0x7FC00000                             # the one NaN bit pattern allowed for "unset" (rule R05)
VALUE_ROOT_TAG = b"KISI-VALUE-ROOT-1\0"
PROFILE_BYTES = 256
PROFILE3_BYTES = 512
FAMILIES = {1: "qwen35", 2: "qwen3", 3: "qwen_moe_hybrid", 4: "inkling2_loop"}
FAMILIES_FOR_MINOR = {0: (), 1: (1, 2), 2: (1, 2, 3), 3: (1, 2, 3), 4: (1, 2, 3, 4)}
_PROFILE4 = struct.Struct("<4I32s11I7f2I")      # 4.4: family 4 extension at offset 128 (128 B)
PROFILE4_KEYS = ["num_experts", "top_k", "shared_experts", "window", "local_layers", "loop_start", "loop_end",
                 "loop_passes", "loop_gate_rank", "d_rel", "rel_extent", "attn_res_block", "attn_res_norm",
                 "vocab_unpadded", "log_n_floor", "flags", "final_softcap", "gate_softcap", "up_softcap",
                 "route_scale", "log_alpha", "qk_clip", "rel_clip", "pad2", "pad3"]
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def e4m3fn(b):
    """E4M3FN byte -> float (bias 7, no infinity, S.1111.111 NaN)."""
    s = -1.0 if b & 0x80 else 1.0
    e, m = (b >> 3) & 0xF, b & 7
    if (b & 0x7F) == 0x7F:
        return float("nan")
    return s * (m / 8.0 * 2.0 ** -6 if e == 0 else (1 + m / 8.0) * 2.0 ** (e - 7))


def e8m0(b):
    """E8M0 byte -> 2^(b - 127); 0xFF is NaN."""
    return float("nan") if b == 0xFF else math.ldexp(1.0, b - 127)
PROFILE3_KEYS = ["num_experts", "top_k", "moe_ffn", "shared_ffn", "norm_topk", "hc_count", "hc_lowrank", "ple_dim",
                 "ple_conv_k", "ngram_size", "heads_per_ngram", "ix_heads", "ix_kv_heads", "ix_head_dim", "ix_budget",
                 "ix_compress", "ngram_vocab_base", "output_gate", "pad1", "ple_layers", "mrope0", "mrope1", "mrope2"]
MODAL_KEYS = ["vis_channels", "vis_patch", "vis_grid_max", "vis_in_dim", "ai_sample_rate", "ai_n_mel", "ai_win",
              "ai_hop", "ai_frames_per_token", "ai_in_dim", "ao_kind", "ao_sample_rate", "ao_n_mel",
              "ao_n_codebook", "ao_codebook", "ao_frame_rate"]
PROFILE_KEYS = ["family", "version", "n_layers", "dim", "ffn", "vocab", "heads", "kv_heads", "head_dim", "rot_dim",
                "nk", "nv", "dk", "dv", "conv_k", "tie", "norm_plus_one", "angle_f32", "has_tokenizer",
                "max_context", "bos_id", "eos_id", "attn_plain", "pad0", "eps", "eps_l2", "rope_theta"]


class Rejected(ValueError):
    def __init__(self, rule, msg):
        super().__init__("%s: %s" % (rule, msg))
        self.rule = rule


def fnv1a64(b):
    h = 0xCBF29CE484222325
    for x in b:
        h = ((h ^ x) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def _need(cond, rule, msg):
    if not cond:
        raise Rejected(rule, msg)


class _Obj(dict):
    """A parsed JSON object that remembers whether it repeated a key (checked after the syntax, rule J01)."""
    dup = False


def _pairs(pairs):
    o = _Obj(pairs)
    o.dup = len(o) != len(pairs)
    return o


_NUM = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
_WORD = re.compile(r"[A-Za-z]+")


def _raw_strict(raw):
    """J01, raw part (4.3, section 4 step 1): needs no parser, so it also applies to malformed text.
    Byte order mark, invalid UTF-8, NaN / Infinity / -Infinity outside strings, numbers that overflow to infinity,
    unpaired surrogate escapes. Returns the decoded text."""
    _need(raw[:3] != b"\xef\xbb\xbf", "J01", "byte order mark")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise Rejected("J01", "not valid UTF-8")
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == '"':                                   # a string: look at its escapes only
            i += 1
            hi = False                                 # the previous escape was a high surrogate
            while i < n and text[i] != '"':
                if text[i] == "\\" and i + 1 < n:
                    if text[i + 1] == "u" and re.fullmatch(r"[0-9A-Fa-f]{4}", text[i + 2:i + 6]):
                        u = int(text[i + 2:i + 6], 16)
                        if 0xDC00 <= u <= 0xDFFF:
                            _need(hi, "J01", "string holds an unpaired surrogate escape")
                            hi = False
                        else:
                            _need(not hi, "J01", "string holds an unpaired surrogate escape")
                            hi = 0xD800 <= u <= 0xDBFF
                        i += 6
                        continue
                    _need(not hi, "J01", "string holds an unpaired surrogate escape")
                    i += 2
                    continue
                _need(not hi, "J01", "string holds an unpaired surrogate escape")
                i += 1
            _need(not hi, "J01", "string holds an unpaired surrogate escape")
            i += 1
        elif c == "-" or "0" <= c <= "9":
            m = _NUM.match(text, i)
            if m is None:                              # a lone "-": "-Infinity" or a syntax error
                i += 1
                continue
            _need(math.isfinite(float(m.group())), "J01", "number %s overflows to infinity" % m.group()[:24])
            i = m.end()
        elif c.isascii() and c.isalpha():
            m = _WORD.match(text, i)
            _need(m.group() not in ("NaN", "Infinity"), "J01", "%s is not JSON" % m.group())
            i = m.end()
        else:
            i += 1
    return text


def _walk_strict(x):
    """Steps 3 and 4 of section 4 (4.3) over a parsed value: J01 repeated keys in any object, then J02 null."""
    stack = [x]
    while stack:
        y = stack.pop()
        if isinstance(y, dict):
            _need(not getattr(y, "dup", False), "J01", "repeated key in an object")
            stack.extend(y.values())
        elif isinstance(y, list):
            stack.extend(y)
    stack = [x]
    while stack:
        y = stack.pop()
        _need(y is not None, "J02", "null is not allowed")
        if isinstance(y, dict):
            stack.extend(y.values())
        elif isinstance(y, list):
            stack.extend(y)


def load_json(raw, rule, strict, shape=None):
    """Parse a JSON section. Any syntax error is reported under `rule` (P01 for the card, V01 for the self-test);
    shape() is an extra syntax check of the caller (the card must start with "{"), run with the syntax.

    strict (4.3, section 4), in this order: (1) J01 raw part (_raw_strict), (2) syntax, (3) J01 repeated
    keys, (4) J02 null. J03 and the content rules (P02, V01/V02) are the caller's steps 4 and 5."""
    if not strict:
        if shape:
            shape()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            raise Rejected(rule, "not valid UTF-8")
        try:
            return json.loads(text)
        except ValueError:
            raise Rejected(rule, "not valid JSON")
    text = _raw_strict(raw)
    if shape:
        shape()
    try:
        x = json.loads(text, object_pairs_hook=_pairs)
    except ValueError:
        raise Rejected(rule, "not valid JSON")
    _walk_strict(x)
    return x


def _fits(off, n, limit):
    return 0 <= off <= limit and 0 <= n <= limit - off


def nbytes(dtype, shape, qbits=0):
    """Byte size implied by dtype and shape (and qbits for QPACK), or 0 when the pair is invalid (spec 5.1)."""
    if not 1 <= len(shape) <= 4:
        return 0
    n = 1
    for d in shape:
        if d == 0 or d > 1 << 40 or n > (1 << 46) // d:
            return 0
        n *= d
    cols = shape[-1]
    if dtype in ("F32", "I32"):
        return 4 * n
    if dtype in ("F16", "BF16", "Q4_0_SC"):
        return 2 * n
    if dtype == "U8":
        return n
    if dtype == "Q8_0":
        return 0 if cols % 32 else n // 32 * 34
    if dtype == "Q4_0_QS":
        return 0 if cols % 32 else n // 2
    if dtype == "QPACK":
        return 0 if qbits not in QBITS_44 or cols * qbits % 32 else n * qbits // 8
    return 0


class Kisi:
    """Validated, memory-mapped KISI0004 file. Raises Rejected on the first violated rule."""

    def __init__(self, path, verify_hash=True, reader_minor=MINOR_MAX):
        """reader_minor 2 = a 4.2 reader (default); 3 = a 4.3 reader (profile version 2, strict JSON)."""
        if reader_minor not in READER_MINORS:
            raise ValueError("reader_minor must be one of %s" % (READER_MINORS,))
        self.reader_minor = reader_minor
        self.strict_json = False          # set by _header: J01-J03 apply to files read as minor 3 or later
        self.path = path
        self._shard_mm = {}
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            _need(size >= ALIGN, "H01", "file smaller than the 16384-byte header")
            self._mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        self.d = memoryview(self._mm)
        self.size = size
        self._header(verify_hash)
        self._shards()
        self._tensor_ext()
        self._tensors()
        self._layers()
        self._tokenizer()
        self._special()
        self._provenance()
        self._modality()
        self._profile()
        self._check44()
        self._files()
        self._selftest()
        if verify_hash:
            self._root()
            self._signature()

    def close(self):
        self.d.release()
        self._mm.close()
        for mm, view in self._shard_mm.values():
            view.release()
            mm.close()

    # ---------------- header (spec 4) ----------------
    def _header(self, verify_hash):
        d = self.d
        v = _HDR.unpack_from(d, 0)
        _need(v[0] == MAGIC, "H02", "magic is not KISI0004")
        (self.version, self.minor, self.n_layers, self.dim, self.heads, self.num_experts, self.expert_dim,
         self.top_k, self.vocab, self.n_tensors, self.preset, self.modal_mask) = v[1:13]
        _need(self.version == VERSION, "H03", "version %d, expected 4" % self.version)
        self.format_minor = self.minor
        self.compat_minor = struct.unpack_from("<I", d, 488)[0]
        self.compat_read = False
        rmax = self.reader_minor
        if self.minor > rmax:
            # spec 4.5: a newer file may declare the lowest minor that can still read every value correctly
            _need(2 <= self.compat_minor <= rmax, "H04",
                  "format_minor %d is newer than this reader (%d) and compat_minor %d does not allow it"
                  % (self.minor, rmax, self.compat_minor))
            self.minor, self.compat_read = self.compat_minor, True
        self.strict_json = self.reader_minor >= 3 and self.minor >= 3
        (self.file_size, self.meta_offset, self.meta_bytes, self.meta_hash64, self.payload_offset,
         self.payload_bytes, self.param_count) = v[15:22]
        _need(self.file_size == self.size, "H05", "file_size %d, actual %d" % (self.file_size, self.size))
        _need(1 <= self.n_layers <= MAX["layers"], "H06", "n_layers out of range")
        _need(32 <= self.dim <= MAX["dim"] and self.dim % 32 == 0, "H06", "dim invalid")
        # 4.3.4: in a file read as minor 3, heads need not divide dim (head_dim is in the profile; Qwen3.5-27B has
        # dim 5120, 24 heads of 256); minor 0 … 2 keep the 4.2 rule
        _need(self.heads >= 1 and (self.dim % self.heads == 0 or (self.reader_minor >= 3 and self.minor >= 3)), "H06",
              "heads does not divide dim")
        _need(self.num_experts <= MAX["experts"] and self.top_k <= self.num_experts, "H06", "experts/top_k invalid")
        _need(1 <= self.vocab <= MAX["vocab"], "H06", "vocab out of range")
        _need(self.n_tensors <= MAX["tensors"], "H06", "n_tensors too large")
        _need(self.preset <= 3 and self.modal_mask <= 15 and self.modal_mask & 1, "H06", "preset/modal_mask invalid")
        _need(v[13] == 0 and v[14] == 0, "H07", "header padding not zero")
        if self.minor < 2:
            _need(not any(d[376:ALIGN]), "H07", "header reserved bytes not zero")
            self.hash_alg, self.root, self.sig_alg, self.signature = 0, bytes(32), 0, bytes(64)
        else:
            self.hash_alg, hflags = struct.unpack_from("<II", d, 376)
            self.root = bytes(d[384:416])
            self.sig_alg, spad = struct.unpack_from("<II", d, 416)
            self.signature = bytes(d[424:488])
            if self.compat_read:          # flags, pad and bytes 492 … 16383 belong to the newer minor: ignored
                pass
            elif self.minor >= 3:         # 4.3: compat_minor is 0 or 2 … minor - 1, the rest stays zero
                _need(hflags == 0 and spad == 0 and not any(d[492:ALIGN]), "H07",
                      "header reserved bytes not zero")
                _need(self.compat_minor == 0 or 2 <= self.compat_minor < self.minor, "H07",
                      "compat_minor %d invalid for format_minor %d" % (self.compat_minor, self.minor))
            else:
                _need(hflags == 0 and spad == 0 and not any(d[488:ALIGN]), "H07",
                      "header reserved bytes not zero (compat_minor MUST be 0 in a minor 0–2 file)")
            _need(self.hash_alg in (0, 1), "D01", "hash_alg %d unknown" % self.hash_alg)
            _need(self.hash_alg == 1 or not any(self.root), "D01", "root must be zero when hash_alg is 0")
            _need(self.sig_alg in (0, 1), "G01", "sig_alg %d unknown" % self.sig_alg)
            _need(self.sig_alg == 1 or not any(self.signature), "G01", "signature must be zero when sig_alg is 0")
            _need(self.sig_alg == 0 or self.hash_alg == 1, "G01", "a signature needs hash_alg 1")
        _need(self.meta_offset == ALIGN and 0 < self.meta_bytes <= MAX["meta"] and
              _fits(self.meta_offset, self.meta_bytes, self.size), "H08", "meta zone outside the file")
        meta_end = self.meta_offset + self.meta_bytes
        _need(self.payload_offset % ALIGN == 0 and self.payload_offset >= meta_end and
              _fits(self.payload_offset, self.payload_bytes, self.size) and
              self.payload_offset + self.payload_bytes == self.size, "H09", "payload zone invalid")
        self.sections = {}
        used = SECTIONS_USED[self.minor]
        for i in range(16):
            o, n = struct.unpack_from("<QQ", d, 120 + 16 * i)
            if i >= used:
                if not self.compat_read:  # in a compat read, slots of the newer minor are ignored
                    _need(o == 0 and n == 0, "H10", "section slot %d must be zero" % i)
                continue
            if i in SECTIONS_OPTIONAL and o == 0 and n == 0:     # optional section absent
                continue
            _need(o >= self.meta_offset and o % 8 == 0 and _fits(o, n, meta_end), "H10",
                  "section %s outside the meta zone" % SECTIONS[i])
            self.sections[SECTIONS[i]] = (o, n)
        if verify_hash:
            _need(fnv1a64(d[self.meta_offset:meta_end]) == self.meta_hash64, "H11", "meta zone hash mismatch")

    # ---------------- shards (spec 18, minor 2) ----------------
    def _shards(self):
        self.shards = []
        self.set_id = None
        if "shards" not in self.sections:
            return
        o, n = self.sections["shards"]
        _need(n >= 32, "F01", "shard section too small")
        count, pad = struct.unpack_from("<II", self.d, o)
        self.set_id = bytes(self.d[o + 8:o + 24])
        _need(1 <= count <= 4096 and pad == 0 and not any(self.d[o + 24:o + 32]), "F01", "shard section header invalid")
        _need(n == 32 + 160 * count, "F01", "shard section size != 32 + 160 * count")
        folder = os.path.dirname(os.path.abspath(self.path))
        seen = set()
        for k in range(count):
            raw, fsize, poff, pbytes, resv, hsha = _SHARDREC.unpack_from(self.d, o + 32 + 160 * k)
            z = raw.find(b"\0")
            name = raw[:z].decode("ascii", "replace") if z > 0 else ""
            _need(z > 0 and all(0x21 <= c <= 0x7E and c not in b"/\\" for c in raw[:z]) and not any(raw[z:])
                  and name.endswith(".kisi4s") and name not in seen, "F01", "shard %d: name invalid" % (k + 1))
            seen.add(name)
            _need(poff == ALIGN and fsize >= ALIGN and pbytes == fsize - ALIGN and resv == 0, "F01",
                  "shard %d: sizes invalid" % (k + 1))
            path = os.path.join(folder, name)
            try:
                with open(path, "rb") as f:
                    f.seek(0, 2)
                    real = f.tell()
                    _need(real == fsize, "F02", "shard %s: size %d, expected %d" % (name, real, fsize))
                    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            except OSError:
                raise Rejected("F02", "shard %s missing or unreadable" % name)
            view = memoryview(mm)
            self._shard_mm[k + 1] = (mm, view)
            _need(hashlib.sha256(view[:ALIGN]).digest() == hsha, "F02", "shard %s: header SHA-256 mismatch" % name)
            mg, ver, mi, idx, cnt, sz, po, pb, sid = _SHDR.unpack_from(view, 0)
            _need(mg == SHARD_MAGIC and ver == VERSION and mi == self.format_minor and idx == k + 1 and cnt == count and sz == fsize
                  and po == ALIGN and pb == pbytes and sid == self.set_id and not any(view[_SHDR.size:ALIGN]),
                  "F02", "shard %s: header does not match the model" % name)
            self.shards.append({"name": name, "file_size": fsize, "header_sha256": hsha.hex()})

    def _buf(self, shard):
        return self.d if shard == 0 else self._shard_mm[shard][1]

    # ---------------- tensor_ext (spec 5.5, minor 2) ----------------
    def _tensor_ext(self):
        self.ext = None
        if self.minor < 2:
            return
        o, n = self.sections["tensor_ext"]
        _need(n == self.n_tensors * _EXT.size, "X01", "tensor_ext size != n_tensors * 48")
        self.ext = [_EXT.unpack_from(self.d, o + i * _EXT.size) for i in range(self.n_tensors)]

    # ---------------- tensor directory (spec 5) ----------------
    def _tensors(self):
        o, n = self.sections["tensors"]
        _need(n == self.n_tensors * _TENSOR.size, "T01", "tensor section size != n_tensors * 160")
        self.tensors = {}
        order = []
        for i in range(self.n_tensors):
            raw = bytes(self.d[o + i * 160:o + i * 160 + 96])
            name_b, dt, ndim, b0, b1, b2, b3, toff, nb, layer, pad = _TENSOR.unpack_from(self.d, o + i * 160)
            z = raw.find(b"\0")
            _need(z > 0, "T02", "tensor %d: name empty or not NUL-terminated" % i)
            _need(all(0x21 <= c <= 0x7E for c in raw[:z]), "T02", "tensor %d: name has non-printable bytes" % i)
            _need(not any(raw[z:]), "T02", "tensor %d: bytes after the name's NUL not zero" % i)
            name = raw[:z].decode("ascii")
            _need(name not in self.tensors, "T03", "duplicate tensor name %s" % name)
            _need(dt < DTYPES_FOR_MINOR[self.minor] and pad == 0, "T04", "tensor %s: unknown dtype or padding" % name)
            _need(1 <= ndim <= 4, "T05", "tensor %s: ndim %d" % (name, ndim))
            dims = [b0, b1, b2, b3]
            _need(not any(dims[ndim:]), "T05", "tensor %s: unused dimensions not zero" % name)
            shape = dims[:ndim]
            dtn = DTYPES[dt]
            shard, qmode, qbits, qgroup, isc, ibi, sha = self.ext[i] if self.ext else (0, 0, 0, 0, NONE32, NONE32, bytes(32))
            if dtn == "QPACK":
                if qmode == 1:
                    bits_ok = QBITS_44 if self.minor >= 4 else QBITS
                    _need(qbits in bits_ok and qgroup in QGROUPS, "Q01",
                          "tensor %s: affine QPACK needs qbits in %s, qgroup in %s" % (name, bits_ok, QGROUPS))
                else:
                    _need(self.minor >= 4 and qmode in QMODE_FIXED and (qbits, qgroup) == QMODE_FIXED[qmode], "Q01",
                          "tensor %s: QPACK qmode %d (minor 4: 2 nvfp4 4/16, 3 mxfp4 4/32, 4 mxfp8 8/32)"
                          % (name, qmode))
                cols = shape[-1]
                want = nbytes(dtn, shape, qbits)
                _need(cols % qgroup == 0 and want != 0 and want == nb, "Q02",
                      "tensor %s: cols %d, bits %d, group %d, bytes %d inconsistent" % (name, cols, qbits, qgroup, nb))
            else:
                _need(qmode == 0 and qbits == 0 and qgroup == 0 and isc == NONE32 and ibi == NONE32, "Q04",
                      "tensor %s: quantisation fields set on a %s tensor" % (name, dtn))
                want = nbytes(dtn, shape)
                _need(want != 0 and want == nb, "T06", "tensor %s: bytes %d do not match dtype/shape" % (name, nb))
            if shard == 0:
                _need(toff % TENSOR_ALIGN == 0 and toff >= self.payload_offset and _fits(toff, nb, self.size), "T07",
                      "tensor %s outside the payload zone" % name)
            else:
                _need(shard <= len(self.shards), "F03", "tensor %s: shard %d does not exist" % (name, shard))
                fs = self.shards[shard - 1]["file_size"]
                _need(toff % TENSOR_ALIGN == 0 and toff >= ALIGN and _fits(toff, nb, fs), "F03",
                      "tensor %s outside the payload of shard %d" % (name, shard))
            _need(-1 <= layer < self.n_layers, "T08", "tensor %s: layer index %d" % (name, layer))
            self.tensors[name] = {"dtype": dtn, "shape": shape, "offset": toff, "bytes": nb, "layer": layer,
                                  "shard": shard, "sha256": sha if self.ext else None}
            if dtn == "QPACK":
                self.tensors[name].update(qmode=qmode, qbits=qbits, qgroup=qgroup, _isc=isc, _ibi=ibi)
            order.append(name)
        self.order = order
        for name in order:                       # QPACK companions (spec 5.6)
            t = self.tensors[name]
            if t["dtype"] != "QPACK":
                continue
            want = t["shape"][:-1] + [t["shape"][-1] // t["qgroup"]]
            if t["qmode"] != 1:                  # 4.4: float modes, U8 scale bytes, no biases (Q03, Q05)
                idx = t["_isc"]
                _need(idx < self.n_tensors and order[idx] != name, "Q03", "tensor %s: scales index invalid" % name)
                c = self.tensors[order[idx]]
                _need(c["dtype"] == "U8" and c["shape"] == want, "Q03",
                      "tensor %s: scales must be U8 of shape %s" % (name, want))
                t["scales"], t["biases"], t["global_scale"] = order[idx], None, None
                g = t["_ibi"]
                if t["qmode"] == 2 and g != NONE32:
                    gshape = t["shape"][:-2] or [1]
                    _need(g < self.n_tensors and order[g] not in (name, order[idx]), "Q05",
                          "tensor %s: global scale index invalid" % name)
                    gc = self.tensors[order[g]]
                    _need(gc["dtype"] == "F32" and gc["shape"] == gshape, "Q05",
                          "tensor %s: global scale must be F32 of shape %s" % (name, gshape))
                    t["global_scale"] = order[g]
                else:
                    _need(g == NONE32, "Q03", "tensor %s: biases must be 0xFFFFFFFF for qmode %d" % (name, t["qmode"]))
                del t["_isc"], t["_ibi"]
                continue
            comp = []
            _need(t["_isc"] != t["_ibi"], "Q03", "tensor %s: scales and biases must be two tensors" % name)
            for idx in (t["_isc"], t["_ibi"]):
                _need(idx < self.n_tensors and order[idx] != name, "Q03", "tensor %s: scales/biases index invalid" % name)
                c = self.tensors[order[idx]]
                _need(c["dtype"] in ("F16", "BF16", "F32") and c["shape"] == want, "Q03",
                      "tensor %s: scales/biases must be F16/BF16/F32 of shape %s" % (name, want))
                comp.append(order[idx])
            _need(self.tensors[comp[0]]["dtype"] == self.tensors[comp[1]]["dtype"], "Q03",
                  "tensor %s: scales and biases must share a dtype" % name)
            t["scales"], t["biases"] = comp
            del t["_isc"], t["_ibi"]
        for name, t in self.tensors.items():   # Q4_0 siblings (spec 5.3)
            if t["dtype"] in ("Q4_0_QS", "Q4_0_SC"):
                base, suf = name.rsplit(".", 1) if "." in name else (name, "")
                want_suf = "qs" if t["dtype"] == "Q4_0_QS" else "sc"
                _need(suf == want_suf, "T09", "tensor %s: %s must be named <base>.%s" % (name, t["dtype"], want_suf))
                other = self.tensors.get(base + (".sc" if want_suf == "qs" else ".qs"))
                _need(other is not None, "T09", "tensor %s: Q4_0 sibling missing" % name)
                if want_suf == "qs":
                    s = t["shape"]
                    _need(other["dtype"] == "Q4_0_SC" and other["shape"] == s[:-1] + [s[-1] // 32], "T09",
                          "tensor %s: sibling .sc shape must be %s" % (name, s[:-1] + [s[-1] // 32]))

    # ---------------- layer table (spec 6) ----------------
    def _layers(self):
        o, n = self.sections["layers"]
        _need(n == self.n_layers * _LAYER.size, "L01", "layer section size != n_layers * 48")
        kinds = LAYER_KINDS[self.minor]
        self.layers = []
        for i in range(self.n_layers):
            k, dim, h, e, de, top, win, pad, bo, bn = _LAYER.unpack_from(self.d, o + i * 48)
            _need(k in kinds and pad == 0, "L02", "layer %d: kind %d unknown" % (i, k))
            _need(dim == self.dim and h >= 1, "L03", "layer %d: dim must equal header dim, heads >= 1" % i)
            _need(e <= MAX["experts"] and top <= e, "L03", "layer %d: experts/top_k invalid" % i)
            if k == 1:
                _need(bo % ALIGN == 0 and bo >= self.payload_offset and _fits(bo, bn, self.size) and bn >= 512,
                      "L04", "layer %d: embedded KISI0003 block outside payload" % i)
            else:
                _need(bo == 0 and bn == 0, "L04", "layer %d: block offset only allowed for kind kisi3" % i)
            self.layers.append({"kind": kinds[k], "dim": dim, "heads": h, "num_experts": e, "expert_dim": de,
                                "top_k": top, "window": win, "block_offset": bo, "block_bytes": bn})

    # ---------------- tokenizer (spec 7) ----------------
    def _tokenizer(self):
        o, n = self.sections["tokenizer"]
        if n == 0 and self.minor >= 1:
            self.tokenizer = None
            return
        _need(n >= _TOKH.size, "K01", "tokenizer section too small")
        kind, n_ent, n_merge, fallback, teacher, teacher_hash = _TOKH.unpack_from(self.d, o)
        ent_ok = n_ent == self.vocab if self.minor < 2 else 1 <= n_ent <= self.vocab
        _need(kind in TOKENIZERS and ent_ok and fallback <= 1 and b"\0" in teacher, "K02",
              "tokenizer header invalid")
        _need(kind == 1 or n_merge == 0, "K02", "n_merge only allowed for BPE")
        p, end = o + _TOKH.size, o + n
        entries = []
        for i in range(n_ent):
            _need(end - p >= 6, "K03", "tokenizer entry %d truncated" % i)
            ln, score = struct.unpack_from("<Hf", self.d, p)
            _need(ln >= 1 and p + 6 + ln <= end, "K03", "tokenizer entry %d invalid" % i)
            tok = bytes(self.d[p + 6:p + 6 + ln])
            if kind == 0:
                _need(ln == 1 and tok[0] == i, "K03", "byte tokenizer: entry %d must be byte %d" % (i, i))
            entries.append((tok, score))
            p += 6 + ln
        _need(end - p == 8 * n_merge, "K04", "merge table length mismatch")
        merges = [struct.unpack_from("<II", self.d, p + 8 * i) for i in range(n_merge)]
        _need(all(a < n_ent and b < n_ent for a, b in merges), "K04", "merge refers to a token outside the vocab")
        self.tokenizer = {"kind": TOKENIZERS[kind], "n_entries": n_ent, "byte_fallback": bool(fallback),
                          "teacher": teacher.split(b"\0", 1)[0].decode("utf-8", "replace"),
                          "teacher_hash64": "%016x" % teacher_hash, "n_merges": n_merge,
                          "entries_fnv1a64": "%016x" % fnv1a64(self.d[o + _TOKH.size:end])}
        self._tok_entries, self._tok_merges = entries, merges

    def _special(self):
        o, n = self.sections["special_tokens"]
        _need(n % 64 == 0, "S01", "special token section not a multiple of 64")
        self.special_tokens = []
        for i in range(n // 64):
            role, tid, text = _SPECIAL.unpack_from(self.d, o + 64 * i)
            _need(1 <= role < len(ROLES) and -1 <= tid < self.vocab and b"\0" in text and (tid >= 0 or text[0] != 0),
                  "S02", "special token %d invalid" % i)
            self.special_tokens.append({"role": ROLES[role], "id": tid,
                                        "text": text.split(b"\0", 1)[0].decode("utf-8", "replace")})

    def _provenance(self):
        o, n = self.sections["provenance"]
        raw = bytes(self.d[o:o + n])
        card = load_json(raw, "P01", self.strict_json,
                         lambda: _need(n >= 2 and raw[:1] == b"{" and b"\0" not in raw, "P01",
                                       "provenance card must be a JSON object"))
        _need(isinstance(card, dict), "P01", "provenance card must be a JSON object")
        if self.minor >= 2:
            _str = lambda x: isinstance(x, str) and x != ""
            _need(_str(card.get("license")), "P02", "provenance needs a non-empty license (SPDX expression)")
            _need("creator" not in card or _str(card["creator"]), "P02", "creator must be a non-empty string")
            data = card.get("data", [])
            _need(isinstance(data, list) and all(isinstance(x, dict) and _str(x.get("name")) and _str(x.get("license"))
                                                 for x in data), "P02", "data must be a list of {name, license}")
            sg = card.get("signing")
            if sg is not None:
                pk = sg.get("public_key", "") if isinstance(sg, dict) else ""
                _need(isinstance(sg, dict) and sg.get("alg") == "ed25519" and _str(sg.get("signer")) and
                      isinstance(pk, str) and len(pk) == 64 and all(c in "0123456789abcdef" for c in pk), "P02",
                      "signing must be {alg: ed25519, public_key: 64 lowercase hex, signer}")
        self.provenance = card

    def _modality(self):
        o, n = self.sections["modality"]
        _need(n == _MODAL.size, "M01", "modality section must be 128 bytes")
        v = _MODAL.unpack_from(self.d, o)
        _need(not any(v[16:]), "M01", "modality reserved words not zero")
        m = dict(zip(MODAL_KEYS, v[:16]))
        if self.modal_mask & 2:
            _need(m["vis_channels"] in (1, 3) and 4 <= m["vis_patch"] <= 32 and 1 <= m["vis_grid_max"] <= 256 and
                  m["vis_in_dim"] == m["vis_patch"] ** 2 * m["vis_channels"] + 2, "M02", "image slot invalid")
        if self.modal_mask & 4:
            _need(8000 <= m["ai_sample_rate"] <= 48000 and 16 <= m["ai_n_mel"] <= 256 and 1 <= m["ai_hop"] <= m["ai_win"] <= 4096
                  and 1 <= m["ai_frames_per_token"] <= 16 and m["ai_in_dim"] == m["ai_n_mel"] * m["ai_frames_per_token"],
                  "M03", "audio-in slot invalid")
        if self.modal_mask & 8:
            k = m["ao_kind"]
            _need(k in (1, 2) and 8000 <= m["ao_sample_rate"] <= 48000 and 1 <= m["ao_frame_rate"] <= 1000 and
                  (k != 1 or 16 <= m["ao_n_mel"] <= 256) and
                  (k != 2 or (1 <= m["ao_n_codebook"] <= 32 and 2 <= m["ao_codebook"] <= 65536)), "M04", "audio-out slot invalid")
        self.modality = m

    def _profile(self):
        self.profile = None
        if "profile" not in self.sections:
            return
        o, n = self.sections["profile"]
        _need(n >= 8, "R01", "profile section too small")
        fam, ver = struct.unpack_from("<II", self.d, o)
        if fam in FAMILIES_FOR_MINOR[self.minor]:
            size = PROFILE3_BYTES if fam in (3, 4) else PROFILE_BYTES
            vers = (2,) if fam == 4 else (1, 2) if self.minor >= 3 else (1,)   # 4.3: v2 from minor 3; 4.4: fam 4 v2 only
            _need(n == size and ver in vers, "R02", "profile family %d must be %d bytes, version %s"
                  % (fam, size, " or ".join(map(str, vers))))
            # 4.3 (A3): a file with a version 2 profile must not have a compat_minor that a 4.2 reader accepts
            # (that is, 2). A later minor with compat_minor 3 is read as minor 3 and may carry version 2.
            _need(ver != 2 or self.compat_minor != 2, "R02",
                  "profile version 2 with compat_minor 2: a 4.2 reader would open the file")
            v = _PROFILE.unpack_from(self.d, o)
            # used byte ranges: common 0-120, family 3 extension 128-252, version 2 block (112 B); the rest is zero
            used = [(0, _PROFILE.size)] + ([(128, 128 + _PROFILE3.size)] if fam == 3 else []) + \
                ([(128, 128 + _PROFILE4.size)] if fam == 4 else [])
            if ver == 2:
                used.append((PROFILE_V2_AT[fam], PROFILE_V2_AT[fam] + _PROFILE_V2.size))
            gaps = [(a[1], b[0]) for a, b in zip(used, used[1:] + [(n, n)])]
            _need(not any(any(self.d[o + a:o + b]) for a, b in gaps), "R02", "profile reserved bytes not zero")
            p = dict(zip(PROFILE_KEYS, v))
            _need(p["pad0"] == 0 and p["n_layers"] == self.n_layers and p["dim"] == self.dim and
                  p["vocab"] == self.vocab and p["heads"] == self.heads, "R03", "profile does not match the header")
            _need(all(p[k] <= 1 for k in ("tie", "norm_plus_one", "angle_f32", "has_tokenizer", "attn_plain")), "R03",
                  "profile flags must be 0 or 1")
            _need((self.tokenizer is not None) == bool(p["has_tokenizer"]), "R03", "has_tokenizer does not match section")
            if fam == 3:
                e = dict(zip(PROFILE3_KEYS, _PROFILE3.unpack_from(self.d, o + 128)))
                bits = int.from_bytes(e["ple_layers"], "little")
                _need(e["num_experts"] == self.num_experts and e["top_k"] == self.top_k and 1 <= e["top_k"] <= e["num_experts"]
                      and e["moe_ffn"] >= 1 and e["norm_topk"] <= 1 and e["output_gate"] <= 1 and e["pad1"] == 0
                      and bits >> self.n_layers == 0 and (e["ix_heads"] == 0 or (e["ix_compress"] >= 1 and e["ix_head_dim"] >= 1)),
                      "R04", "family 3 MoE/extension fields invalid")
                e["ple_layers"] = [i for i in range(self.n_layers) if bits >> i & 1]
                del e["pad1"]
                p.update(e)
            if fam == 4:
                p.update(self._profile4(o, p))
            if ver == 2:
                p.update(self._profile_v2(o + PROFILE_V2_AT[fam], p))
                if fam == 4:
                    _need(p["mtp_layers"] == 0, "R06", "family 4: mtp_layers must be 0 in 4.4")
            p["family"] = FAMILIES[fam]
            self.profile = p
        else:
            self.profile = {"family": "unknown:%d" % fam, "version": ver, "bytes": n}

    def _profile4(self, o, p):
        """4.4: profile family 4 (inkling2_loop), rule R06. Returns the decoded extension fields."""
        e = dict(zip(PROFILE4_KEYS, _PROFILE4.unpack_from(self.d, o + 128)))
        bits = int.from_bytes(e["local_layers"], "little")
        _need(all(p[k] == 0 for k in ("rot_dim", "nk", "nv", "dk", "dv", "tie", "norm_plus_one", "angle_f32",
                                       "attn_plain")) and p["rope_theta"] == 0 and p["eps_l2"] == 0 and p["ffn"] >= 1,
              "R06", "family 4: rot_dim, nk, nv, dk, dv, tie, norm_plus_one, angle_f32, attn_plain, rope_theta, "
                     "eps_l2 must be 0, ffn >= 1")
        _need(e["num_experts"] == self.num_experts and e["top_k"] == self.top_k and 1 <= e["top_k"] <= e["num_experts"]
              and e["shared_experts"] == 0, "R06", "family 4: experts / top_k / shared_experts invalid")
        _need(e["loop_start"] < e["loop_end"] <= self.n_layers and e["loop_passes"] >= 1 and
              (e["loop_passes"] == 1 or e["loop_gate_rank"] >= 1), "R06", "family 4: loop fields invalid")
        _need(bits >> self.n_layers == 0 and (bits == 0 or e["window"] >= 1), "R06", "family 4: local_layers / window invalid")
        for i, l in enumerate(self.layers):
            _need(l["window"] == (e["window"] if bits >> i & 1 else 0), "R06",
                  "family 4: layer %d window must be %d" % (i, e["window"] if bits >> i & 1 else 0))
        _need(e["d_rel"] >= 1 and e["rel_extent"] >= 1 and e["attn_res_block"] >= 1 and e["attn_res_norm"] <= 1 and
              1 <= e["vocab_unpadded"] <= self.vocab and e["flags"] & ~3 == 0 and e["pad2"] == 0 and e["pad3"] == 0,
              "R06", "family 4: d_rel, rel_extent, attn_res, vocab_unpadded, flags or pads invalid")
        fk = ("final_softcap", "gate_softcap", "up_softcap", "route_scale", "log_alpha", "qk_clip", "rel_clip")
        _need(all(math.isfinite(e[k]) and e[k] > 0 for k in fk), "R06", "family 4: f32 fields must be finite and > 0")
        e["local_layers"] = [i for i in range(self.n_layers) if bits >> i & 1]
        e["use_gate_bias"], e["value_norm_no_gamma"] = e["flags"] & 1, e["flags"] >> 1 & 1
        for k in ("flags", "pad2", "pad3"):
            del e[k]
        return e

    def _check44(self):
        """4.4: global scales finite and > 0 (Q05), kind 7 exactly with family 4 (L05), compat_minor 0 when a
        minor 4 addition is used (H07)."""
        for name, t in self.tensors.items():
            if t.get("global_scale"):
                g = struct.unpack("<%df" % (self.tensors[t["global_scale"]]["bytes"] // 4), bytes(self.raw(t["global_scale"])))
                _need(all(math.isfinite(x) and x > 0 for x in g), "Q05", "tensor %s: global scales must be finite and > 0" % name)
        kind7 = any(l["kind"] == "inkling" for l in self.layers)
        fam4 = self.profile is not None and self.profile.get("family") == "inkling2_loop"
        _need(kind7 == fam4 and (not fam4 or all(l["kind"] == "inkling" for l in self.layers)), "L05",
              "layer kind 7 exactly with profile family 4, and then for every layer")
        if self.minor >= 4 and not self.compat_read:
            uses = fam4 or kind7 or any(t.get("qmode", 1) != 1 or t.get("qbits") == 1 for t in self.tensors.values())
            _need(not uses or self.compat_minor == 0, "H07",
                  "a file that uses a minor 4 addition must have compat_minor 0")

    def _profile_v2(self, at, p):
        """4.3: the 112-byte common block of profile version 2 (rule R05). Returns the decoded fields."""
        raw = bytes(self.d[at:at + _PROFILE_V2.size])
        e = dict(zip(PROFILE_V2_KEYS, _PROFILE_V2.unpack(raw)))
        bits = dict(zip(PROFILE_V2_KEYS, struct.unpack("<28I", raw)))
        fin = math.isfinite
        rt = e["rope_type"]
        _need(rt in ROPE_TYPES, "R05", "rope_type %d unknown" % rt)
        yarn_keys = ("yarn_beta_fast", "yarn_beta_slow", "yarn_attn_factor", "rope_orig_ctx")
        if rt == 0:
            _need(e["rope_factor"] == 1.0 and not any(bits[k] for k in yarn_keys) and e["rope_flags"] == 0, "R05",
                  "default RoPE: factor must be 1.0 and the YaRN fields and rope_flags zero")
        elif rt == 1:
            _need(fin(e["rope_factor"]) and e["rope_factor"] > 0 and not any(bits[k] for k in yarn_keys) and
                  e["rope_flags"] == 0, "R05", "linear RoPE: factor > 0, YaRN fields and rope_flags zero")
        else:
            _need(all(fin(e[k]) and e[k] > 0 for k in ("rope_factor", "yarn_beta_fast", "yarn_beta_slow",
                                                     "yarn_attn_factor")) and e["rope_orig_ctx"] > 0 and
                  e["rope_flags"] & ~1 == 0, "R05", "YaRN: factor, betas and attention factor > 0, "
                                                   "original context > 0, only rope_flags bit 0")
        ms = [e["mrope0"], e["mrope1"], e["mrope2"]]
        _need((not any(ms) and e["mrope_interleaved"] == 0) or
              (sum(ms) == p["rot_dim"] // 2 and e["mrope_interleaved"] <= 1), "R05",
              "mrope_section must be zero or sum to rot_dim / 2; mrope_interleaved 0 or 1")
        if p["family"] == 3:
            _need(ms == [p["mrope0"], p["mrope1"], p["mrope2"]], "R05",
                  "mrope_section must equal the family 3 extension")
        ne = e["n_eos"]
        eos = [e["eos%d" % i] for i in range(8)]
        _need(ne <= 8 and not any(eos[ne:]) and len(set(eos[:ne])) == ne and all(x < self.vocab for x in eos[:ne]) and
              ((ne == 0 and p["eos_id"] == NONE32) or (ne >= 1 and eos[0] == p["eos_id"])), "R05",
              "eos list invalid (n_eos 0-8, distinct ids < vocab, eos_ids[0] == eos_id, unused ids zero)")
        smp = {}
        lim = {"temperature": lambda x: x >= 0, "top_p": lambda x: 0 < x <= 1, "min_p": lambda x: 0 <= x <= 1,
               "repetition_penalty": lambda x: x > 0, "presence_penalty": lambda x: True}
        for k, ok in lim.items():
            x = e[k]
            if x != x:
                _need(bits[k] == NAN32, "R05", "%s: unset must be the NaN 0x7fc00000" % k)
                smp[k] = None
            else:
                _need(fin(x) and ok(x), "R05", "%s out of range" % k)
                smp[k] = x
        _need(e["top_k"] <= self.vocab, "R05", "top_k larger than the vocab")
        n_mtp = e["mtp_layers"]
        has_mtp = any(x.startswith("mtp.") for x in self.tensors)
        idx, bad = mtp_layer_indices(self.tensors)
        _need(not bad, "R05", "malformed MTP layer name %s (mtp.layers.<i>. with i in canonical decimal)" % bad[:1])
        _need(n_mtp <= MAX["layers"] and (n_mtp == 0) == (not has_mtp) and idx == set(range(n_mtp)), "R05",
              "mtp_layers must equal the MTP layer indices: mtp.layers.<i>. for exactly i = 0 .. mtp_layers - 1, "
              "and mtp_layers 0 exactly when there are no mtp.* tensors")
        _need(e["mtp_dedicated_emb"] <= 1 and (e["mtp_dedicated_emb"] == 0 or n_mtp > 0), "R05",
              "mtp_dedicated_emb must be 0 or 1, and 0 when mtp_layers is 0")
        out = {"rope_type": ROPE_TYPES[rt], "rope_factor": e["rope_factor"], "mrope_section": ms,
               "mrope_interleaved": e["mrope_interleaved"], "eos_ids": eos[:ne], "top_k": e["top_k"],
               "mtp_layers": e["mtp_layers"], "mtp_dedicated_emb": e["mtp_dedicated_emb"]}
        if rt == 2:
            out.update(yarn_beta_fast=e["yarn_beta_fast"], yarn_beta_slow=e["yarn_beta_slow"],
                       yarn_attn_factor=e["yarn_attn_factor"], rope_orig_ctx=e["rope_orig_ctx"],
                       yarn_truncate=e["rope_flags"] & 1)
        out.update(smp)
        return out

    # ---------------- embedded files (spec 17, minor 2) ----------------
    def _files(self):
        self.files = {}
        if "files" not in self.sections:
            return
        o, n = self.sections["files"]
        _need(n >= 8, "C01", "files section too small")
        count, pad = struct.unpack_from("<II", self.d, o)
        _need(1 <= count <= 1024 and pad == 0 and n >= 8 + 144 * count, "C01", "files section header invalid")
        ranges = []
        for k in range(count):
            raw, off, nb, sha = _FILEREC.unpack_from(self.d, o + 8 + 144 * k)
            z = raw.find(b"\0")
            name = raw[:z].decode("ascii", "replace") if z > 0 else ""
            parts = name.split("/")
            _need(z > 0 and all(0x21 <= c <= 0x7E and c != 0x5C for c in raw[:z]) and not any(raw[z:]) and
                  all(x not in ("", ".", "..") for x in parts) and name not in self.files, "C01",
                  "file %d: name invalid" % k)
            _need(off >= 8 + 144 * count and off % 8 == 0 and _fits(off, nb, n), "C01", "file %s outside the section" % name)
            ranges.append((off, off + nb))
            body = self.d[o + off:o + off + nb]
            _need(hashlib.sha256(body).digest() == sha, "C02", "file %s: SHA-256 mismatch" % name)
            if name.rsplit("/", 1)[-1] in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"):
                try:
                    ok = isinstance(json.loads(bytes(body).decode("utf-8")), dict)
                except (UnicodeDecodeError, ValueError):
                    ok = False
                _need(ok, "C03", "file %s must be a UTF-8 JSON object" % name)
            elif name.endswith(".jinja"):
                try:
                    bytes(body).decode("utf-8")
                except UnicodeDecodeError:
                    raise Rejected("C03", "file %s must be UTF-8" % name)
            self.files[name] = {"offset": o + off, "bytes": nb, "sha256": sha.hex()}
        ranges.sort()
        _need(all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:])), "C01", "embedded files overlap")

    def file(self, name):
        f = self.files[name]
        return bytes(self.d[f["offset"]:f["offset"] + f["bytes"]])

    # ---------------- embedded self-test (spec 19, minor 2) ----------------
    def _selftest(self):
        self.selftest = None
        if "selftest" not in self.sections:
            return
        o, n = self.sections["selftest"]
        raw = bytes(self.d[o:o + n])
        st = load_json(raw, "V01", self.strict_json)
        if self.strict_json and isinstance(st, dict):
            self._integers_strict(st)
        _need(isinstance(st, dict) and st.get("version") == 1, "V01", "selftest must be an object with version 1")
        ids = lambda x: isinstance(x, list) and all(type(i) is int for i in x)
        num = lambda x: type(x) in (int, float) and math.isfinite(x)
        tk, ch, ge = st.get("tokenize", []), st.get("chat", []), st.get("generate", [])
        _need(isinstance(tk, list) and all(isinstance(c, dict) and isinstance(c.get("text"), str) and ids(c.get("ids"))
                                           for c in tk), "V01", "tokenize cases must be {text, ids}")
        _need(isinstance(ch, list) and all(isinstance(c, dict) and isinstance(c.get("messages"), list) and
                                           all(isinstance(m, dict) and isinstance(m.get("role"), str) and
                                               isinstance(m.get("content"), str) for m in c["messages"]) and
                                           isinstance(c.get("add_generation_prompt", False), bool) and
                                           isinstance(c.get("text"), str) for c in ch), "V01",
              "chat cases must be {messages, add_generation_prompt, text}")
        _need(isinstance(ge, list), "V01", "generate must be a list")
        for c in ge:
            _need(isinstance(c, dict) and ids(c.get("input_ids")) and len(c["input_ids"]) >= 1 and
                  ids(c.get("greedy_ids")) and isinstance(c.get("top"), list) and num(c.get("min_margin")) and
                  num(c.get("atol")) and c["min_margin"] >= 0 and c["atol"] >= 0, "V01",
                  "generate cases must be {input_ids, greedy_ids, top, min_margin, atol}")
            _need(len(c["top"]) == len(c["greedy_ids"]), "V02", "one top list per generated token")
            for k, step in enumerate(c["top"]):
                _need(isinstance(step, list) and len(step) >= 2 and
                      all(isinstance(e, list) and len(e) == 2 and type(e[0]) is int and num(e[1]) for e in step), "V02",
                      "top lists must hold at least two [id, logit] pairs")
                lg = [e[1] for e in step]
                _need(all(a >= b for a, b in zip(lg, lg[1:])) and step[0][0] == c["greedy_ids"][k], "V02",
                      "top lists must be sorted and start with the greedy token")
        every = [i for c in tk for i in c["ids"]] + [i for c in ge for i in c["input_ids"] + c["greedy_ids"]] + \
                [e[0] for c in ge for step in c["top"] for e in step]
        _need(all(0 <= i < self.vocab for i in every), "V02", "selftest token id outside the vocab")
        self.selftest = st

    @staticmethod
    def _integers_strict(st):
        """J03 (4.3): an integer field of the self-test written as 1.0, 1e0 or true is rejected."""
        nums = [st.get("version")]
        lists = lambda c, k: c.get(k) if isinstance(c, dict) and isinstance(c.get(k), list) else []
        for c in st.get("tokenize") if isinstance(st.get("tokenize"), list) else []:
            nums += lists(c, "ids")
        for c in st.get("generate") if isinstance(st.get("generate"), list) else []:
            nums += lists(c, "input_ids") + lists(c, "greedy_ids")
            for step in lists(c, "top"):
                nums += [e[0] for e in step if isinstance(e, list) and e] if isinstance(step, list) else []
        _need(not any(isinstance(x, (bool, float)) for x in nums), "J03",
              "integer field written as a fraction, exponent or boolean")

    # ---------------- root and signature (spec 15, minor 2) ----------------
    def compute_root(self):
        h = hashlib.sha256()
        hdr = bytearray(self.d[0:ALIGN])
        hdr[384:488] = bytes(104)
        h.update(hdr)
        h.update(self.d[self.meta_offset:self.meta_offset + self.meta_bytes])
        return h.digest()

    def _root(self):
        if self.minor < 2:
            return
        if self.hash_alg == 1:
            _need(all(any(t["sha256"]) for t in self.tensors.values()), "D01",
                  "hash_alg 1 needs a SHA-256 for every tensor")
            _need(self.compute_root() == self.root, "D02", "root hash mismatch")
        else:
            _need(not any(any(t["sha256"]) for t in self.tensors.values()), "D01",
                  "tensor digests present but hash_alg is 0")

    def _signature(self):
        if self.minor < 2:
            return
        sg = self.provenance.get("signing")
        _need((self.sig_alg == 1) == (sg is not None), "G01", "sig_alg and provenance.signing must agree")
        if self.sig_alg == 1:
            _need(_ed.verify(bytes.fromhex(sg["public_key"]), ROOT_TAG + self.root, self.signature), "G02",
                  "Ed25519 signature does not verify")

    def verify_payload(self, threads=4):
        """Rule D03: hash every tensor's bytes and compare with its SHA-256. Returns the number of bytes hashed."""
        _need(self.minor >= 2 and self.hash_alg == 1, "D03", "file carries no tensor digests")
        names = self.order

        def one(name):
            return name, hashlib.sha256(self.raw(name)).digest() == self.tensors[name]["sha256"]
        with ThreadPoolExecutor(max(1, threads)) as ex:
            for name, ok in ex.map(one, names):
                _need(ok, "D03", "tensor %s: SHA-256 mismatch" % name)
        return sum(self.tensors[n]["bytes"] for n in names)

    def value_root(self, verify=False):
        """4.3: SHA-256 over the profile and the logical tensors (name order, without state.*), independent
        of shards, card, self-test, signature and payload layout.
        Uses each tensor's directory SHA-256 when present; verify=True hashes the bytes (rule D03)."""
        h = hashlib.sha256(VALUE_ROOT_TAG)
        if "profile" in self.sections:
            o, n = self.sections["profile"]
            prof = bytes(self.d[o:o + n])
            h.update(prof)
            fam, ver = struct.unpack_from("<II", prof, 0) if n >= 8 else (0, 0)
            # 4.3 (A2): only a version 1 profile of family 1, 2 or 3 takes RoPE scaling from config.json; a file
            # without a profile, or with a profile of a family this reader does not know, does not add it
            if fam in (1, 2, 3) and ver == 1 and "config.json" in getattr(self, "files", {}):
                h.update(b"config.json\0" + bytes.fromhex(self.files["config.json"]["sha256"]))
        for x in sorted((x for x in self.tensors if not x.startswith("state.")), key=lambda s: s.encode("utf-8")):
            t = self.tensors[x]
            sha = t["sha256"]
            if verify or sha is None or not any(sha):
                got = hashlib.sha256(self.raw(x)).digest()
                _need(not (verify and sha is not None and any(sha) and got != sha), "D03",
                      "tensor %s: SHA-256 mismatch" % x)
                sha = got
            nb, dt = x.encode("utf-8"), t["dtype"].encode("ascii")
            h.update(struct.pack("<H", len(nb)) + nb + struct.pack("<B", len(dt)) + dt)
            h.update(struct.pack("<BHi", t.get("qbits", 0), t.get("qgroup", 0), t["layer"]))
            if t.get("qmode", 1) != 1:             # 4.4: the float modes add their qmode byte (affine roots unchanged)
                h.update(struct.pack("<B", t["qmode"]))
            h.update(struct.pack("<B", len(t["shape"])) + b"".join(struct.pack("<Q", d) for d in t["shape"]))
            h.update(sha)
        return h.hexdigest()

    # ---------------- embedded state (4.3, section 6) ----------------
    def states(self):
        """4.3: {name: "ok" | "S01" | "S02"} for every state.<name>.* in the file ({} when there is none).

        S01 and S02 reject the state, not the file. S01: a tensor of the state has the wrong dtype, shape or layer, a
        part is missing or unknown, t < 2, or pos != t - 1 (shapes from the profile as in KSESI-003 section 3, so a
        file without a profile of family 1, 2 or 3 cannot carry state). S02: the card has no state entry for the
        name, or its value_root is not the file's. S03 (cek) is an engine test (Level 3), not checked here."""
        groups = {}
        for x in self.tensors:
            if x.startswith("state."):
                name, _, part = x[len("state."):].partition(".")
                groups.setdefault(name, {})[part] = self.tensors[x]
        if not groups:
            return {}
        out = {}
        vr = None
        for name in sorted(groups):
            if not self._state_shape_ok(name, groups[name]):
                out[name] = "S01"
                continue
            if vr is None:
                vr = self.value_root()
            sc = self.provenance.get("state")
            e = sc.get(name) if isinstance(sc, dict) else None
            out[name] = "ok" if isinstance(e, dict) and e.get("value_root") == vr else "S02"
        return out

    def _state_shape_ok(self, name, parts):
        p = self.profile
        if not re.fullmatch(r"[a-z0-9_]{1,32}", name) or p is None or p["family"] not in FAMILIES.values():
            return False
        if any(t["layer"] != -1 for t in parts.values()):
            return False
        ids, pos = parts.get("ids"), parts.get("pos")
        if ids is None or ids["dtype"] != "I32" or len(ids["shape"]) != 1 or ids["shape"][0] < 2:
            return False
        tt = ids["shape"][0]
        if pos is None or pos["dtype"] != "I32" or pos["shape"] != [1] or \
                struct.unpack("<i", bytes(self.raw("state.%s.pos" % name)))[0] != tt - 1:
            return False
        want = {"ids": None, "pos": None, "cek_ids": (("I32",), [8]), "cek": (("F32",), [8])}
        conv_c = 2 * p["nk"] * p["dk"] + p["nv"] * p["dv"]
        for i, l in enumerate(self.layers):
            if l["kind"] in ("delta", "qdelta"):
                want["delta.L%d" % i] = (DELTA_DTYPES, [p["nv"], p["dk"], p["dv"]])
                want["konv.L%d" % i] = (STATE_DTYPES, [conv_c, p["conv_k"] - 1])
            elif l["kind"] in ("attention", "qattn"):
                for kv in ("k", "v"):
                    want["%s.L%d" % (kv, i)] = (STATE_DTYPES, [tt - 1, p["kv_heads"], p["head_dim"]])
            else:                                  # kisi3 and eq_moe layers have no state convention
                return False
        if set(parts) != set(want):
            return False
        for part, w in want.items():
            if w is not None and (parts[part]["dtype"] not in w[0] or parts[part]["shape"] != w[1]):
                return False
        return True

    # ---------------- values (spec 8) ----------------
    def raw(self, name):
        t = self.tensors[name]
        return self._buf(t.get("shard", 0))[t["offset"]:t["offset"] + t["bytes"]]

    def values(self, name):
        """Dequantised float32 values (numpy array when numpy is present, else list).

        For a Q4_0 matrix pass the base name or the .qs name; .sc alone yields its f16 scales."""
        if name + ".qs" in self.tensors:
            name = name + ".qs"
        t = self.tensors[name]
        dt, raw = t["dtype"], self.raw(name)
        if _np is None:
            return self._values_py(name, t, raw)
        np = _np
        if dt == "F32":
            return np.frombuffer(raw, "<f4").copy()
        if dt in ("F16", "Q4_0_SC"):
            return np.frombuffer(raw, "<f2").astype(np.float32)
        if dt == "BF16":
            return (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32)
        if dt == "I32":
            return np.frombuffer(raw, "<i4").astype(np.float32)
        if dt == "U8":
            return np.frombuffer(raw, np.uint8).astype(np.float32)
        if dt == "Q8_0":
            blk = np.frombuffer(raw, np.uint8).reshape(-1, 34)
            s = blk[:, :2].copy().view("<f2").astype(np.float32)
            q = blk[:, 2:].view(np.int8).astype(np.float32)
            return (q * s).reshape(-1)
        if dt == "Q4_0_QS":
            sc = np.frombuffer(self.raw(name[:-3] + ".sc"), "<f2").astype(np.float32)
            b = np.frombuffer(raw, np.uint8)
            q = np.empty(b.size * 2, np.float32)
            q[0::2] = (b & 15).astype(np.float32) - 8
            q[1::2] = (b >> 4).astype(np.float32) - 8
            return (q.reshape(-1, 32) * sc[:, None]).reshape(-1)
        if dt == "QPACK" and t["qmode"] != 1:          # 4.4: fl32(code x scale), then the global scale (2.3, 2.4)
            bits, grp, cols = t["qbits"], t["qgroup"], t["shape"][-1]
            rows = t["bytes"] * 8 // (bits * cols)
            q = qpack_unpack(raw, rows, cols, bits)
            if bits == 4:
                k = np.array(E2M1, np.float32)[q]
            else:
                k = np.array([e4m3fn(i) for i in range(256)], np.float32)[q]
            sb = np.frombuffer(self.raw(t["scales"]), np.uint8)
            tab = np.array([e4m3fn(i) if t["qmode"] == 2 else e8m0(i) for i in range(256)], np.float64)
            s = np.repeat(tab[sb].reshape(rows, cols // grp), grp, axis=1)
            v = (k.astype(np.float64) * s).astype(np.float32)
            if t.get("global_scale"):
                g = np.frombuffer(self.raw(t["global_scale"]), "<f4")
                per = rows // g.size                       # rows of one 2-D matrix
                v = (v.astype(np.float64) * np.repeat(g.astype(np.float64), per)[:, None]).astype(np.float32)
            return v.reshape(-1)
        if dt == "QPACK":
            bits, grp, cols = t["qbits"], t["qgroup"], t["shape"][-1]
            rows = t["bytes"] * 8 // (bits * cols)
            q = qpack_unpack(raw, rows, cols, bits).astype(np.float32)
            s = np.repeat(self.values(t["scales"]).astype(np.float32).reshape(rows, cols // grp), grp, axis=1)
            b = np.repeat(self.values(t["biases"]).astype(np.float32).reshape(rows, cols // grp), grp, axis=1)
            return ((s * q).astype(np.float32) + b).astype(np.float32).reshape(-1)   # two f32 roundings, spec 5.6
        raise ValueError(dt)

    def _values_py(self, name, t, raw):
        dt, b = t["dtype"], bytes(raw)
        f16 = lambda u: struct.unpack("<e", struct.pack("<H", u))[0]
        if dt == "F32":
            return list(struct.unpack("<%df" % (len(b) // 4), b))
        if dt in ("F16", "Q4_0_SC"):
            return [f16(u) for u in struct.unpack("<%dH" % (len(b) // 2), b)]
        if dt == "BF16":
            return [struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in struct.unpack("<%dH" % (len(b) // 2), b)]
        if dt == "I32":
            return [float(x) for x in struct.unpack("<%di" % (len(b) // 4), b)]
        if dt == "U8":
            return [float(x) for x in b]
        if dt == "Q8_0":
            out = []
            for g in range(len(b) // 34):
                s = f16(struct.unpack_from("<H", b, 34 * g)[0])
                out.extend(_f32(q * s) for q in struct.unpack_from("<32b", b, 34 * g + 2))
            return out
        if dt == "Q4_0_QS":
            sc = bytes(self.raw(name[:-3] + ".sc"))
            out = []
            for g in range(len(b) // 16):
                s = f16(struct.unpack_from("<H", sc, 2 * g)[0])
                for j in range(16):
                    x = b[16 * g + j]
                    out.append(_f32(((x & 15) - 8) * s))
                    out.append(_f32(((x >> 4) - 8) * s))
            return out
        if dt == "QPACK" and t["qmode"] != 1:
            bits, grp, cols = t["qbits"], t["qgroup"], t["shape"][-1]
            sb = bytes(self.raw(t["scales"]))
            g = list(struct.unpack("<%df" % (self.tensors[t["global_scale"]]["bytes"] // 4),
                                   bytes(self.raw(t["global_scale"])))) if t.get("global_scale") else None
            row_bytes = cols * bits // 8
            rows = len(b) // row_bytes
            out = []
            for r in range(rows):
                acc = int.from_bytes(b[r * row_bytes:(r + 1) * row_bytes], "little")
                for j in range(cols):
                    q = acc >> (j * bits) & ((1 << bits) - 1)
                    kv = E2M1[q] if bits == 4 else e4m3fn(q)
                    sbyte = sb[r * (cols // grp) + j // grp]
                    x = _f32(kv * (e4m3fn(sbyte) if t["qmode"] == 2 else e8m0(sbyte)))
                    out.append(_f32(x * g[r // (rows // len(g))]) if g else x)
            return out
        if dt == "QPACK":
            bits, grp, cols = t["qbits"], t["qgroup"], t["shape"][-1]
            sc, bi = self.values(t["scales"]), self.values(t["biases"])
            row_bytes = cols * bits // 8
            out = []
            for r in range(len(b) // row_bytes):
                acc = int.from_bytes(b[r * row_bytes:(r + 1) * row_bytes], "little")
                for j in range(cols):
                    q = acc >> (j * bits) & ((1 << bits) - 1)
                    k = r * (cols // grp) + j // grp
                    out.append(_f32(_f32(sc[k] * q) + bi[k]))
            return out
        raise ValueError(dt)

    def value_digest(self, name):
        """FNV-1a/64 over the dequantised values as float32 little-endian (spec 8.4)."""
        v = self.values(name)
        b = v.astype("<f4").tobytes() if _np is not None else struct.pack("<%df" % len(v), *v)
        return "%016x" % fnv1a64(b)

    def dump(self):
        tensors = []
        for name in sorted(self.tensors):
            t = self.tensors[name]
            e = {"name": name, "dtype": t["dtype"], "shape": t["shape"], "layer": t["layer"],
                 "raw_fnv1a64": "%016x" % fnv1a64(self.raw(name)), "value_fnv1a64": self.value_digest(name)}
            if self.minor >= 2:
                e["shard"] = t["shard"]
                e["sha256"] = t["sha256"].hex() if any(t["sha256"]) else None
                if t["dtype"] == "QPACK":
                    e["quant"] = {"mode": QMODES[t["qmode"]], "bits": t["qbits"], "group": t["qgroup"],
                                  "scales": t["scales"], "biases": t["biases"]}
                    if t["qmode"] == 2:
                        e["quant"]["global_scale"] = t["global_scale"]
            tensors.append(e)
        out = {"format": "KISI0004", "minor": self.minor, "n_layers": self.n_layers, "dim": self.dim,
               "heads": self.heads, "num_experts": self.num_experts, "vocab": self.vocab,
               "modal_mask": self.modal_mask, "meta_hash64": "%016x" % self.meta_hash64,
               "layers": [l["kind"] for l in self.layers], "tokenizer": self.tokenizer,
               "special_tokens": self.special_tokens, "modality": self.modality, "profile": self.profile,
               "provenance": self.provenance, "tensors": tensors}
        if self.compat_read:
            out.update(format_minor=self.format_minor, compat_minor=self.compat_minor)
        if self.reader_minor >= 3:                 # 4.3 reader: the value_root is part of the dump
            out["value_root"] = self.value_root()
            st = self.states()
            if st:                                 # left out when the file has no state.* tensor
                out["states"] = st
        if self.minor >= 2:
            out.update(hash_alg=self.hash_alg, root=self.root.hex() if self.hash_alg else None,
                       signed=self.sig_alg == 1, shards=[x["name"] for x in self.shards],
                       files={k: {"bytes": v["bytes"], "sha256": v["sha256"]} for k, v in sorted(self.files.items())},
                       selftest=None if self.selftest is None else
                       {k: len(self.selftest.get(k, [])) for k in ("tokenize", "chat", "generate")})
        return out


def _f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def qpack_unpack(raw, rows, cols, bits):
    """Unsigned integers of a QPACK tensor: per row a continuous little-endian bit stream (spec 5.6)."""
    np = _np
    b = np.frombuffer(raw, np.uint8).reshape(rows, cols * bits // 8)
    bitv = np.unpackbits(b, axis=1, bitorder="little").reshape(rows, cols, bits).astype(np.uint32)
    return (bitv << np.arange(bits, dtype=np.uint32)).sum(axis=2, dtype=np.uint32)


def qpack_pack(q, bits):
    """Inverse of qpack_unpack for a [rows, cols] array of integers < 2**bits."""
    np = _np
    q = np.asarray(q, np.uint32)
    rows, cols = q.shape
    bitv = (q[:, :, None] >> np.arange(bits, dtype=np.uint32)) & 1
    return np.packbits(bitv.reshape(rows, cols * bits).astype(np.uint8), axis=1, bitorder="little").tobytes()


# ====================================================================================
# Writer (spec 10: canonical layout). Produces files that every conforming reader accepts.
# ====================================================================================
def _al(x, a):
    return (x + a - 1) // a * a


def write_kisi(path, **kw):
    """Write a KISI0004 file (and its shard files next to it); returns the main file's size.

    See build_kisi_set() for the arguments. Shard files are named <stem>-NNNNN-of-NNNNN.kisi4s."""
    if kw.get("shard_bytes"):
        kw.setdefault("shard_stem", os.path.splitext(os.path.basename(path))[0])
    main, shards = build_kisi_set(**kw)
    folder = os.path.dirname(os.path.abspath(path))
    for name, buf in shards:
        with open(os.path.join(folder, name), "wb") as f:
            f.write(buf)
    with open(path, "wb") as f:
        f.write(main)
    return len(main)


def compute_root(buf):
    """Root hash of a minor-2 file held in memory (spec 15.2)."""
    mo, mb = struct.unpack_from("<QQ", buf, 72)
    hdr = bytearray(buf[0:ALIGN])
    hdr[384:488] = bytes(104)
    return hashlib.sha256(bytes(hdr) + bytes(buf[mo:mo + mb])).digest()


def rehash(buf, sign_key=None):
    """Recompute meta_hash64, then (minor 2) the root and, when a key is given, the signature. In place."""
    mo, mb = struct.unpack_from("<QQ", buf, 72)
    if mo + mb <= len(buf):
        struct.pack_into("<Q", buf, 88, fnv1a64(buf[mo:mo + mb]))
        minor, = struct.unpack_from("<I", buf, 12)
        if minor >= 2 and len(buf) >= ALIGN:
            hash_alg, = struct.unpack_from("<I", buf, 376)
            sig_alg, = struct.unpack_from("<I", buf, 416)
            if hash_alg == 1:
                buf[384:416] = compute_root(buf)
                if sig_alg == 1 and sign_key is not None:
                    buf[424:488] = _ed.sign(sign_key, ROOT_TAG + bytes(buf[384:416]))
    return buf


def build_kisi(**kw):
    """Build a single-file KISI0004 in memory (bytearray). See build_kisi_set()."""
    main, shards = build_kisi_set(**kw)
    if shards:
        raise ValueError("build_kisi: use build_kisi_set() for sharded files")
    return main


def build_kisi_set(*, dim, heads, vocab, tensors, layers, tokenizer=None, special_tokens=(), provenance=None,
                   modality=None, modal_mask=1, minor=0, profile=None, num_experts=0, expert_dim=0, top_k=0,
                   preset=0, param_count=None, digests=False, sign_key=None, files=None, selftest=None,
                   shard_bytes=None, shard_stem="model", compat_minor=0, extra_sections=None, page_align=0):
    """Build a KISI0004 file in memory: returns (main bytearray, [(shard_name, bytearray), ...]).

    tensors: list of (name, dtype, shape, data_bytes, layer[, quant]). quant (QPACK only) is a dict with
             bits, group, scales (tensor name), biases (tensor name). Data is placed in order, 64-byte aligned.
    layers:  list of dicts with keys kind (int), heads, num_experts, expert_dim, top_k, window.
    tokenizer: dict(kind, entries=[(bytes, score)], merges=[(a,b)], byte_fallback, teacher, teacher_hash64)
               or None (minor >= 1 only: empty tokenizer section).
    profile: raw bytes of the profile section (minor >= 1), or None.
    Minor 2 only: digests (SHA-256 per tensor + root), sign_key (32-byte Ed25519 seed; needs digests),
    files (list of (name, bytes)), selftest (dict), shard_bytes (target shard payload size; all tensors go to shards).
    page_align: tensors of at least this many bytes start at a 16384-byte offset (4.4 section 6, a SHOULD for engines
    that map tensors to the GPU without copying); 0 = every tensor 64-byte aligned, as before.
    """
    if compat_minor and not (2 <= compat_minor < minor):
        raise ValueError("compat_minor must be 0, or 2 ... minor - 1 (spec 4.5)")
    if extra_sections and minor <= MINOR_MAX:
        raise ValueError("extra_sections (slots 11-15) only exist in minors newer than %d" % MINOR_MAX)
    if minor < 2 and (digests or sign_key or files or selftest or shard_bytes):
        raise ValueError("digests, signatures, files, selftest and shards need minor 2")
    if sign_key is not None and not digests:
        raise ValueError("a signature needs digests")
    names = [t[0] for t in tensors]
    index = {n: i for i, n in enumerate(names)}
    # payload layout: shard 0 = this file, k >= 1 = shard files
    place, cur, used = [], 0 if not shard_bytes else 1, 0
    shard_end = {}
    for (_n, _dt, _sh, data, _l, *_q) in tensors:
        al = ALIGN if page_align and len(data) >= page_align else TENSOR_ALIGN
        if shard_bytes:
            start = _al(used, al)
            if used and start + len(data) > shard_bytes:
                cur, start = cur + 1, 0
            place.append((cur, start))
            used = start + len(data)
            shard_end[cur] = used
        else:
            used = _al(used, al)
            place.append((0, used))
            used += len(data)
    payload_rel = 0 if shard_bytes else used
    sha = [hashlib.sha256(t[3]).digest() for t in tensors] if (digests or shard_bytes) else None
    # shard files (their headers do not depend on the main file)
    shard_bufs, shard_recs = [], b""
    count = max(shard_end) if shard_bytes and shard_end else 0
    set_id = hashlib.sha256(b"KISI set" + b"".join(sha)).digest()[:16] if count else bytes(16)
    for k in range(1, count + 1):
        size = ALIGN + shard_end.get(k, 0)
        sb = bytearray(size)
        sb[0:_SHDR.size] = _SHDR.pack(SHARD_MAGIC, VERSION, minor, k, count, size, ALIGN, size - ALIGN, set_id)
        for (_n, _dt, _sh, data, _l, *_q), (sh, o) in zip(tensors, place):
            if sh == k:
                sb[ALIGN + o:ALIGN + o + len(data)] = data
        name = "%s-%05d-of-%05d.kisi4s" % (shard_stem, k, count)
        shard_bufs.append((name, sb))
        shard_recs += _SHARDREC.pack(name.encode().ljust(96, b"\0"), size, ALIGN, size - ALIGN, 0,
                                     hashlib.sha256(sb[:ALIGN]).digest())
    # meta parts
    lay = b"".join(_LAYER.pack(l["kind"], dim, l.get("heads", heads), l.get("num_experts", 0), l.get("expert_dim", 0),
                               l.get("top_k", 0), l.get("window", 0), 0, 0, 0) for l in layers)
    if tokenizer is None:
        tok = b""
    else:
        ent = tokenizer["entries"]
        tok = _TOKH.pack(tokenizer.get("kind", 0), len(ent), len(tokenizer.get("merges", [])),
                         int(tokenizer.get("byte_fallback", 0)),
                         tokenizer.get("teacher", "").encode()[:63].ljust(64, b"\0"), tokenizer.get("teacher_hash64", 0))
        tok += b"".join(struct.pack("<Hf", len(t), s) + t for t, s in ent)
        tok += b"".join(struct.pack("<II", a, b) for a, b in tokenizer.get("merges", []))
    roles = {r: i for i, r in enumerate(ROLES)}
    spec_tok = b"".join(_SPECIAL.pack(roles[r], i, t.encode()[:55].ljust(56, b"\0")) for r, i, t in special_tokens)
    card_obj = dict(provenance) if provenance is not None else {"license": "Apache-2.0"}
    if sign_key is not None:
        sg = dict(card_obj.get("signing", {}))
        sg.setdefault("alg", "ed25519")
        sg.setdefault("signer", card_obj.get("creator", "unknown"))
        sg["public_key"] = _ed.public_key(sign_key).hex()
        card_obj["signing"] = sg
    card = json.dumps(card_obj, ensure_ascii=False, sort_keys=True).encode()
    mod = dict.fromkeys(MODAL_KEYS, 0)
    mod.update({"vis_channels": 1, "vis_patch": 8, "vis_grid_max": 16, "vis_in_dim": 66, "ai_sample_rate": 16000,
                "ai_n_mel": 80, "ai_win": 400, "ai_hop": 160, "ai_frames_per_token": 4, "ai_in_dim": 320,
                "ao_sample_rate": 24000})
    if modality:
        mod.update(modality)
    modb = _MODAL.pack(*[mod[k] for k in MODAL_KEYS], *[0] * 16)
    tdir_len = len(tensors) * 160
    parts = [(0, tdir_len), (1, lay), (2, tok), (3, spec_tok), (4, card), (5, modb)]
    if minor >= 1 and profile is not None:
        parts.append((6, profile))
    if minor >= 2:
        ext = b""
        for i, (_n, dt, _sh, _d, _l, *q) in enumerate(tensors):
            q = q[0] if q else None
            d = sha[i] if digests else bytes(32)
            if q:
                bi = q.get("biases")
                ext += _EXT.pack(place[i][0], q.get("mode", 1), q["bits"], q["group"], index[q["scales"]],
                                 NONE32 if bi is None else index[bi], d)
            else:
                ext += _EXT.pack(place[i][0], 0, 0, 0, NONE32, NONE32, d)
        parts.append((7, ext))
        if files:
            tab, body = b"", b""
            base = 8 + 144 * len(files)
            for fname, fb in files:
                off = _al(base + len(body), 8)
                body += b"\0" * (off - base - len(body)) + fb
                tab += _FILEREC.pack(fname.encode().ljust(96, b"\0"), off, len(fb), hashlib.sha256(fb).digest())
            parts.append((8, struct.pack("<II", len(files), 0) + tab + body))
        if count:
            parts.append((9, struct.pack("<II", count, 0) + set_id + bytes(8) + shard_recs))
        if selftest is not None:
            parts.append((10, json.dumps(selftest, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()))
    for slot, raw in sorted((extra_sections or {}).items()):   # newer-minor sections, opaque to this reader
        if not 11 <= slot <= 15:
            raise ValueError("extra section slot must be 11 ... 15")
        parts.append((slot, bytes(raw)))
    meta = bytearray()
    locs = {}
    for slot, p in parts:
        meta += b"\0" * (_al(len(meta), 8) - len(meta))
        n = p if isinstance(p, int) else len(p)
        locs[slot] = (ALIGN + len(meta), n)
        meta += (b"\0" * p) if isinstance(p, int) else p
    meta_bytes = len(meta)
    payload_off = _al(ALIGN + meta_bytes, ALIGN)
    # tensor directory
    tdir = bytearray()
    nparam = 0
    for (name, dt, shape, data, layer, *_q), (sh, o) in zip(tensors, place):
        dims = list(shape) + [0] * (4 - len(shape))
        off = payload_off + o if sh == 0 else ALIGN + o
        tdir += _TENSOR.pack(name.encode().ljust(96, b"\0"), DTYPES.index(dt), len(shape), *dims, off, len(data), layer, 0)
        if dt in ("F32", "F16", "BF16", "Q8_0", "Q4_0_QS", "QPACK"):
            n = 1
            for x in shape:
                n *= x
            nparam += n
    meta[0:tdir_len] = tdir
    size = payload_off + payload_rel
    buf = bytearray(size)
    hdr = _HDR.pack(MAGIC, VERSION, minor, len(layers), dim, heads, num_experts, expert_dim, top_k, vocab,
                    len(tensors), preset, modal_mask, 0, 0, size, ALIGN, meta_bytes, 0, payload_off, payload_rel,
                    nparam if param_count is None else param_count)
    buf[0:len(hdr)] = hdr
    for slot, (o, n) in locs.items():
        struct.pack_into("<QQ", buf, 120 + 16 * slot, o, n)
    if minor >= 2:
        struct.pack_into("<II", buf, 376, 1 if digests else 0, 0)
        struct.pack_into("<II", buf, 416, 1 if sign_key is not None else 0, 0)
        struct.pack_into("<I", buf, 488, compat_minor)
    buf[ALIGN:ALIGN + meta_bytes] = meta
    for (_n, _dt, _sh, data, _l, *_q), (sh, o) in zip(tensors, place):
        if sh == 0:
            buf[payload_off + o:payload_off + o + len(data)] = data
    return rehash(buf, sign_key), shard_bufs


def mtp_layer_indices(names):
    """4.3 (R05): the MTP layer indices of a tensor list. Returns (set of i in mtp.layers.<i>.*, malformed names).

    A name that starts with "mtp.layers." must go on with a canonical decimal index (no sign, no leading zero, at most
    9 digits) and a dot; anything else is malformed. Other mtp.* names (mtp.fc.weight, mtp.norm.weight) carry no index."""
    idx, bad = set(), []
    for x in names:
        if not x.startswith("mtp.layers."):
            continue
        r = x[len("mtp.layers."):]
        i = r.split(".", 1)[0]
        if "." not in r or not i.isdigit() or not i.isascii() or len(i) > 9 or (len(i) > 1 and i[0] == "0"):
            bad.append(x)
        else:
            idx.add(int(i))
    return idx, sorted(bad)


def profile_v2(profile_v1, **f):
    """4.3: turn a version-1 profile (256 or 512 bytes) into version 2 by writing the 112-byte common block.

    Fields (PROFILE_V2_KEYS, plus eos_ids=[...] and mrope_section=[a, b, c] as shortcuts); unset sampling
    values are written as the NaN 0x7fc00000, everything else defaults to 0 (rope_factor to 1.0)."""
    b = bytearray(profile_v1)
    fam = struct.unpack_from("<I", b, 0)[0]
    at = PROFILE_V2_AT[fam]
    v = dict.fromkeys(PROFILE_V2_KEYS, 0)
    v["rope_factor"] = 1.0
    nan = struct.unpack("<f", struct.pack("<I", NAN32))[0]
    for k in ("temperature", "top_p", "min_p", "repetition_penalty", "presence_penalty"):
        v[k] = nan
    eos = f.pop("eos_ids", None)
    if eos is not None:
        if len(eos) > 8:
            raise ValueError("at most 8 eos ids")
        v["n_eos"] = len(eos)
        for i, x in enumerate(eos):
            v["eos%d" % i] = x
    ms = f.pop("mrope_section", None)
    if ms:
        v["mrope0"], v["mrope1"], v["mrope2"] = ms
    for k, x in f.items():
        if k not in v:
            raise ValueError("unknown profile version 2 field %s" % k)
        v[k] = nan if x is None else x
    struct.pack_into("<I", b, 4, 2)
    b[at:at + _PROFILE_V2.size] = _PROFILE_V2.pack(*[v[k] for k in PROFILE_V2_KEYS])
    return bytes(b)


def profile_family4(**f):
    """4.4 (draft): a 512-byte family 4 profile, version 1 layout plus the family 4 extension; pass it to
    profile_v2() to add the common block (version 2 is required for family 4). Keys: PROFILE_KEYS (family and
    version are set) and PROFILE4_KEYS; local_layers is a list of layer indices."""
    v1 = dict.fromkeys(PROFILE_KEYS, 0)
    v1.update(family=4, version=1, bos_id=NONE32, eos_id=NONE32, eps=0.0, eps_l2=0.0, rope_theta=0.0)
    e = dict.fromkeys(PROFILE4_KEYS, 0)
    for k, x in f.items():
        if k in v1 and k not in ("family", "version"):
            v1[k] = x
        elif k in e:
            e[k] = x
        else:
            raise ValueError("unknown family 4 field %s" % k)
    bits = 0
    for i in (e["local_layers"] or []):
        bits |= 1 << i
    e["local_layers"] = bits.to_bytes(32, "little")
    b = bytearray(PROFILE3_BYTES)
    b[0:_PROFILE.size] = _PROFILE.pack(*[v1[k] for k in PROFILE_KEYS])
    b[128:128 + _PROFILE4.size] = _PROFILE4.pack(*[e[k] for k in PROFILE4_KEYS])
    return bytes(b)


def byte_tokenizer():
    return {"kind": 0, "entries": [(bytes([i]), 0.0) for i in range(256)]}


def main(argv):
    argv = list(argv)
    rmin = MINOR_MAX
    if "--spek" in argv:
        i = argv.index("--spek")
        val = argv[i + 1] if i + 1 < len(argv) else ""
        if val not in ("4.2", "4.3", "4.4"):
            print("--spek must be 4.2, 4.3 or 4.4", file=sys.stderr)
            return 2
        rmin = {"4.2": 2, "4.3": 3, "4.4": 4}[val]
        del argv[i:i + 2]
    if len(argv) < 3 or argv[1] not in ("check", "verify", "dump", "tensor", "value-root"):
        print(__doc__)
        return 2
    try:
        k = Kisi(argv[2], reader_minor=rmin)
    except Rejected as e:
        print(str(e), file=sys.stderr)
        return 1
    except (OSError, struct.error, ValueError) as e:
        print("X00: %s" % e, file=sys.stderr)
        return 1
    if argv[1] == "verify":
        try:
            n = k.verify_payload()
        except Rejected as e:
            print(str(e), file=sys.stderr)
            return 1
        print("ok: %d tensors, %d bytes verified" % (len(k.tensors), n))
    elif argv[1] == "dump":
        print(json.dumps(k.dump(), ensure_ascii=False, sort_keys=True))
    elif argv[1] == "value-root":
        try:
            print(k.value_root(verify="--verify" in argv))
        except Rejected as e:
            print(str(e), file=sys.stderr)
            return 1
    elif argv[1] == "tensor":
        v = k.values(argv[3])
        v = v.tolist() if hasattr(v, "tolist") else v
        if len(argv) > 4:
            t = k.tensors.get(argv[3] + ".qs", k.tensors.get(argv[3]))
            cols = t["shape"][-1]
            r = int(argv[4])
            v = v[r * cols:(r + 1) * cols]
        print(json.dumps(v))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
