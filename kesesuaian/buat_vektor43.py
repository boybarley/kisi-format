#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh
"""Build the 4.3 conformance vectors (kit version 4): format_minor 3, profile version 2, strict JSON.

    python3 -I buat_vektor43.py OUT_DIR [KIT3_DIR]

Writes OUT_DIR/<id>.kisi4 and OUT_DIR/MANIFEST.json. Like buat_vektor.py, every vector comes from fixed inputs, so
the output is byte-identical on every machine, and every negative vector breaks exactly one rule. The reference
reader checks each vector as a 4.3 reader (kisi_ref.Kisi(..., reader_minor=3)).

The 4.2 kit (vektor/, kit version 3) stays as it is. A 4.3 reader runs it too, but six of its vectors are about
"a newer minor" and change meaning once minor 3 exists. When KIT3_DIR is given, this script runs the 4.3 reader on
every kit-3 vector and writes the differences to MANIFEST.json "overrides_kit3" (valid, rule and, for files the
4.3 reader accepts, the expected dump). jalankan.py --override applies them. The script stops if any other kit-3
vector changes its verdict, so 4.3 cannot silently break 4.2 files.

KISI 4.3.0 is final (17 Dec 2026); the second reader (bihaba-serve, C++) passed this kit of 97 vectors.
"""
import json
import os
import re
import struct
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ref"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kisi_ref as K  # noqa: E402
import vektor42 as V42  # noqa: E402

KIT = 4
PAD = "x" * 96                 # room for edits of the card and the self-test (they are padded with spaces)

# Kit-3 vectors whose verdict a 4.3 reader is expected to change (everything else must stay the same).
EXPECTED_FLIPS = {
    "n2_H04_1": "format_minor 3 is no longer newer than the reader: a plain minor 3 file is valid",
    "v2_compat3": "a minor 3 file is read natively, so flags, pad, header bytes and slots 11-15 must be zero",
}


# ---------------------------------------------------------------- bases
def prof_v1(family=1, n_layers=1, **over):
    d = dict.fromkeys(K.PROFILE_KEYS, 0)
    d.update(family=family, version=1, n_layers=n_layers, dim=64, ffn=96, vocab=320, heads=4, kv_heads=2,
             head_dim=16, rot_dim=8, nk=2, nv=4, dk=16, dv=16, conv_k=4, norm_plus_one=1, angle_f32=1,
             has_tokenizer=1, max_context=262144, bos_id=0xFFFFFFFF, eos_id=2, eps=1e-6, eps_l2=1e-6,
             rope_theta=1e7)
    if family == 2:
        d.update(nk=0, nv=0, dk=0, dv=0, conv_k=0, norm_plus_one=0, attn_plain=1)
    d.update(over)
    b = K._PROFILE.pack(*[d[k] for k in K.PROFILE_KEYS])
    return b + bytes(K.PROFILE_BYTES - len(b))


YARN = dict(rope_type=2, rope_factor=4.0, yarn_beta_fast=32.0, yarn_beta_slow=1.0,
            yarn_attn_factor=1.1386294361119890, rope_orig_ctx=65536, rope_flags=1)
SAMPLING = dict(temperature=0.6, top_p=0.95, min_p=0.0, top_k=20)


def card(name, **extra):
    c = {"license": "Apache-2.0", "name": name, "pad": PAD}
    c.update(extra)
    return c


def selftest():
    st = json.loads(json.dumps(V42.SELFTEST))
    st["pad"] = PAD
    return st


def plain3(**over):
    t = V42.base_tensors() + V42.qpack("L0.ffn_up", [96, 64], 4, 64, "BF16", layer=0)
    kw = dict(dim=64, heads=4, vocab=320, tensors=t, layers=[{"kind": 2}], tokenizer=V42.bpe_small(320), minor=3,
              digests=True, provenance=card("conformance-v3-plain"))
    kw.update(over)
    return kw


def signed3():
    return plain3(sign_key=V42.TEST_KEY, files=V42.FILES, selftest=selftest(),
                  provenance=card("conformance-v3-signed", creator="KISI conformance kit",
                                  data=[{"name": "synthetic", "license": "CC0-1.0"}],
                                  signing={"signer": "KISI conformance kit (public test key)"},
                                  note="strict JSON: café ✓, escapes \\\" \\n, numbers -0.5 1.5e3",
                                  nested={"a": [1, 2.5, -3, True, False], "b": {}}))


def v2(profile=None, **f):
    return K.profile_v2(profile or prof_v1(), **f)


def yarn3():
    p = v2(eos_ids=[2, 5], mrope_section=[2, 1, 1], mrope_interleaved=1, **YARN, **SAMPLING)
    return plain3(profile=p, provenance=card("conformance-v3-yarn"))


def mtp_t(layers=(0,), extra=()):
    """MTP head tensors: mtp.fc / mtp.norm plus one norm per mtp.layers.<i> (i from layers), and extra names."""
    t = [("mtp.fc.weight", "BF16", [64, 128], V42._bf16([0.25] * (64 * 128)), -1),
         ("mtp.norm.weight", "F32", [64], V42._f32([1.0] * 64), -1)]
    for i in layers:
        t.append(("mtp.layers.%s.input_layernorm.weight" % i, "F32", [64], V42._f32([1.0 + 0.125 * len(t)] * 64), -1))
    for nm in extra:
        t.append((nm, "F32", [64], V42._f32([0.5] * 64), -1))
    return plain3()["tensors"] + t


def linear_mtp3():
    p = v2(prof_v1(family=2), rope_type=1, rope_factor=2.0, eos_ids=[2], mtp_layers=1, mtp_dedicated_emb=1,
           repetition_penalty=1.05, presence_penalty=-0.5)
    return plain3(tensors=mtp_t(), profile=p, provenance=card("conformance-v3-linear-mtp"))


def mtp2_3():
    """Two MTP layers (indices 0 and 1): mtp_layers 2."""
    return plain3(tensors=mtp_t((0, 1)), profile=v2(eos_ids=[2], mtp_layers=2),
                  provenance=card("conformance-v3-mtp2"))


def mtp_neg(layers, n, extra=()):
    return plain3(tensors=mtp_t(layers, extra), profile=v2(eos_ids=[2], mtp_layers=n))


def family3_v2(**f):
    kw = V42.family3()
    p = V42.family3_profile(rot_dim=64, head_dim=64)
    kw.update(minor=3, profile=K.profile_v2(p, **{**dict(mrope_section=[11, 11, 10], eos_ids=[2]), **f}),
              provenance=card("conformance-v3-family3"))
    return kw


def compat4():
    """A minor 4 file with compat_minor 3: a 4.3 reader opens it as minor 3 and ignores what minor 4 adds."""
    return plain3(minor=4, compat_minor=3, extra_sections={11: b"opaque section of minor 4\0"},
                  provenance=card("conformance-v3-compat4"))


def compat4_extra(b, sh):
    struct.pack_into("<I", b, 380, 0x3)
    b[3000] = 0x17
    return True


def unknown_family_config():
    """A2: a profile of a family this reader does not know (9), opaque, with config.json embedded."""
    prof = struct.pack("<II", 9, 1) + bytes(248)
    return plain3(profile=prof, files=V42.FILES, provenance=card("conformance-v3-unknown-family-config"))


# ---------------------------------------------------------------- embedded state (4.3 section 6)
def _i32(vals):
    return struct.pack("<%di" % len(vals), *vals)


def _vr(kw):
    """value_root of a file built from kw (state.* tensors and the card do not enter it)."""
    main, _ = K.build_kisi_set(**kw, shard_stem="vr")
    fd, path = tempfile.mkstemp(suffix=".kisi4")
    with os.fdopen(fd, "wb") as f:
        f.write(main)
    try:
        k = K.Kisi(path, reader_minor=3)
        vr = k.value_root()
        k.close()
    finally:
        os.remove(path)
    return vr


def state_t(name, t, kv_rows=None, pos=None, kv_dtype="F16", delta_dtype="F32"):
    """Tensors of state.<name>.* for the two-layer state model (layer 0 DeltaNet, layer 1 attention): t prompt
    tokens, state after t - 1 of them. kv_rows and pos override the k/v rows and pos (for S01 vectors)."""
    p = "state.%s." % name
    rows = t - 1 if kv_rows is None else kv_rows
    out = [(p + "ids", "I32", [t], _i32([257 + i % 40 for i in range(t)]), -1),
           (p + "pos", "I32", [1], _i32([t - 1 if pos is None else pos]), -1),
           (p + "delta.L0", delta_dtype, [4, 16, 16],
            {"F32": V42._f32, "F16": V42._f16}[delta_dtype]([0.03125 * (i % 7 - 3) for i in range(4 * 16 * 16)]), -1),
           (p + "konv.L0", "F32", [128, 3], V42._f32([0.0625 * (i % 5 - 2) for i in range(128 * 3)]), -1)]
    if rows > 0:
        enc = V42._f16 if kv_dtype == "F16" else V42._bf16
        for kv in ("k", "v"):
            out.append((p + kv + ".L1", kv_dtype, [rows, 2, 16], enc([0.125 * (i % 9 - 4) for i in range(rows * 32)]),
                        -1))
    cek = [9.5 - 0.75 * i for i in range(8)]
    out += [(p + "cek_ids", "I32", [8], _i32([257 + 3 * i for i in range(8)]), -1),
            (p + "cek", "F32", [8], V42._f32(cek), -1)]
    return out


def state3(states, root=None, **over):
    """Two-layer model (DeltaNet + attention, profile family 1) with embedded states. states: list of
    (name, state tensors). The card's state object binds each name to the file's value_root (or to root).
    over changes the file (for example minor=2) before its value_root is computed."""
    kw = plain3(tensors=plain3()["tensors"], layers=[{"kind": 2}, {"kind": 3}], profile=prof_v1(n_layers=2), **over)
    vr = _vr(kw)
    st = {nm: {"engine": "KISI conformance kit", "precision": "delta f32, konv f32, kv f16, accumulate f32",
               "value_root": root or vr} for nm, _ in states}
    kw.update(tensors=kw["tensors"] + [x for _, ts in states for x in ts],
              provenance=card("conformance-v3-state", state=st))
    return kw


OTHER_ROOT = "00" * 31 + "01"


def compat4_profile2():
    """v3 (17 Dec 2026, item 1): a minor 4 file with compat_minor 3 and a version 2 profile. No 4.2 reader opens it
    (it would need compat_minor 2), so R02 allows it; a 4.3 reader reads it as minor 3."""
    return plain3(minor=4, compat_minor=3, profile=v2(eos_ids=[2], **YARN),
                  provenance=card("conformance-v3-compat4-profile2"))


def signed3_big():
    """signed3 with a long card field, room for a 400-digit number (item 2)."""
    kw = signed3()
    kw["provenance"]["big"] = "y" * 410
    return kw

VALID = [
    ("v3_plain", plain3, "minor 3 without a profile: digests, QPACK"),
    ("v3_heads_not_dividing_dim", lambda: plain3(heads=3, provenance=card("conformance-v3-heads")),
     "minor 3 with dim 64 and 3 heads: in a minor 3 file heads need not divide dim (4.3.4, rule H06)"),
    ("v3_signed", signed3, "minor 3, signed, embedded files, self-test; card with non-ASCII text, escapes, nested "
                           "objects, booleans and fractions (all allowed by strict JSON); no profile, so its "
                           "value_root does not include config.json (A2)"),
    ("v3_profile1", lambda: plain3(profile=prof_v1(), provenance=card("conformance-v3-profile1")),
     "minor 3 with a version 1 profile (still allowed)"),
    ("v3_profile2_yarn", yarn3, "profile version 2, family 1: YaRN with truncate, two EOS ids, mrope, sampling "
                                "defaults (min_p 0, others unset as NaN)"),
    ("v3_profile2_mtp", linear_mtp3, "profile version 2, family 2: linear RoPE, one MTP layer (mtp.layers.0.*) "
                                     "with dedicated embeddings, negative presence penalty"),
    ("v3_mtp_two_layers", mtp2_3, "mtp_layers 2 with MTP layer indices exactly 0 and 1"),
    ("v3_family3", family3_v2, "profile version 2, family 3: common block at offset 256, mrope equal to the "
                               "family 3 extension"),
    ("v3_sharded", lambda: dict(V42.sharded(), minor=3, provenance=card("conformance-v3-sharded")),
     "minor 3 over 3 shard files (shard headers carry minor 3)"),
    ("v3_m2_lenient_json", lambda: dict(V42.plain(), provenance={"license": "Apache-2.0", "name": "m2-null",
                                                                  "note": None, "x": 1.0}),
     "a minor 2 file whose card holds null: still valid for a 4.3 reader (strict JSON is for minor 3 only)"),
    ("v3_compat4", compat4, "format_minor 4 with compat_minor 3: slot 11, flags and a header byte set; a 4.3 "
                            "reader opens it as minor 3 and ignores them", compat4_extra),
    # kit 4, rebuilt 17 Dec 2026 (A2, A6)
    ("v3_unknown_family_config", unknown_family_config,
     "profile of an unknown family (9) with config.json embedded: the value_root does not include config.json (A2)"),
    ("v3_state_ok", lambda: state3([("persona_a", state_t("persona_a", 3)), ("persona_b", state_t("persona_b", 2))]),
     "two embedded states, t = 3 and t = 2 (k/v of one row), both bound to the file's value_root: states ok"),
    ("v3_state_t1", lambda: state3([("p", state_t("p", 1))]),
     "embedded state with t = 1 (no k/v rows): state rejected S01, file valid"),
    ("v3_state_shape", lambda: state3([("p", state_t("p", 3, kv_rows=3))]),
     "embedded state whose k/v have t rows instead of t - 1: state rejected S01, file valid"),
    ("v3_state_pos", lambda: state3([("p", state_t("p", 3, pos=3))]),
     "embedded state with pos = t instead of t - 1: state rejected S01, file valid"),
    ("v3_state_root", lambda: state3([("p", state_t("p", 3, kv_dtype="BF16"))], root=OTHER_ROOT),
     "embedded state (k/v BF16) whose card entry names another value_root: state rejected S02, file valid"),
    # kit 4, v3 of 17 Dec 2026 (second reader's items 1 and 3d)
    ("v3_compat4_profile2", compat4_profile2,
     "format_minor 4, compat_minor 3, profile version 2 (YaRN): valid, since no 4.2 reader opens it (R02, item 1)"),
    ("v3_state_minor2", lambda: state3([("p", state_t("p", 3))], minor=2),
     "a minor 2 file with an embedded state bound to its value_root: a 4.3 reader outputs states ok (item 3d)"),
    # kit 4, v4 of 17 Dec 2026 (decision 1 on v3: delta state is F32 only)
    ("v3_state_delta_f16", lambda: state3([("p", state_t("p", 3, delta_dtype="F16"))]),
     "embedded state whose delta.L0 is F16 (delta state must be F32): state rejected S01, file valid"),
]


# ---------------------------------------------------------------- mutations
def sec(b, slot):
    return struct.unpack_from("<QQ", b, 120 + 16 * slot)


def u32(off, v, meta=False):
    def f(b, sh):
        struct.pack_into("<I", b, off(b) if callable(off) else off, v)
        return meta
    return f


def text_edit(slot, old, new, prefix=b""):
    """Replace `old` by `new` (regular expression on the decoded section), shorten the pad to keep the length,
    then pad with spaces. prefix is put in front as raw bytes (a byte order mark)."""
    def f(b, sh):
        o, n = sec(b, slot)
        raw = bytes(b[o:o + n]).decode()
        txt, k = re.subn(old, lambda m: new, raw, count=1)
        assert k == 1, (old, raw[:200])
        out = prefix + txt.encode()
        over = len(out) - n
        if over > 0:
            out = out.replace(PAD.encode(), PAD[:len(PAD) - over].encode(), 1)
        assert len(out) <= n, "edit longer than the section"
        b[o:o + n] = out + b" " * (n - len(out))
        return True
    return f


def raw_edit(slot, old, new):
    """Like text_edit, on bytes: replace the first `old` by `new` (raw bytes, may be invalid UTF-8)."""
    def f(b, sh):
        o, n = sec(b, slot)
        raw = bytes(b[o:o + n])
        assert raw.count(old) >= 1, old
        out = raw.replace(old, new, 1)
        over = len(out) - n
        if over > 0:
            out = out.replace(PAD.encode(), PAD[:len(PAD) - over].encode(), 1)
        assert len(out) <= n, "edit longer than the section"
        b[o:o + n] = out + b" " * (n - len(out))
        return True
    return f


CARD, ST = 4, 10
PAD_CARD = r'"pad": "x+"'
PAD_ST = r'"pad":"x+"'


def negatives():
    P, S, Y = plain3(), signed3(), yarn3()
    p1 = prof_v1()
    m2_v2 = plain3(minor=2, profile=v2(**YARN), provenance=card("conformance-v2-with-profile2"))
    no_mtp_t = plain3()["tensors"]
    return [
        # header (4.3)
        ("H06", plain3(minor=2, heads=3), None, "minor 2 file whose heads do not divide dim (4.2 rule, kept for minor 0 … 2)"),
        ("H07", P, u32(488, 3), "compat_minor 3 in a minor 3 file (must be below the minor)"),
        ("H07", P, u32(488, 1), "compat_minor 1 in a minor 3 file"),
        ("H07", P, u32(380, 1), "hash flags not zero in a minor 3 file"),
        ("H07", P, lambda b, sh: (b.__setitem__(1000, 1), False)[1], "header byte past 492 not zero"),
        ("H10", plain3(minor=3, extra_sections={11: b"x" * 8}), None, "section slot 11 used in a minor 3 file"),
        ("H04", plain3(minor=4, compat_minor=0), None, "format_minor 4 with compat_minor 0"),
        ("H04", plain3(minor=5, compat_minor=4), None, "format_minor 5 with compat_minor 4 (needs a minor-4 reader)"),
        ("T04", P, u32(lambda b: sec(b, 0)[0] + 96, 9, True), "dtype code 9 in a minor 3 file"),
        # profile version 2 (R02 layout, R05 values)
        ("R02", m2_v2, None, "profile version 2 in a minor 2 file"),
        ("R02", plain3(profile=v2(**YARN)), u32(lambda b: sec(b, 6)[0] + 240, 1, True),
         "byte after the version 2 block not zero"),
        ("R02", plain3(profile=v2()), u32(lambda b: sec(b, 6)[0] + 4, 3, True), "profile version 3"),
        ("R02", family3_v2(), u32(lambda b: sec(b, 6)[0] + 124, 1, True),
         "family 3: byte between the common part and the extension not zero"),
        ("R05", plain3(profile=v2(rope_type=3)), None, "rope_type 3"),
        ("R05", plain3(profile=v2(rope_factor=2.0)), None, "default RoPE with factor 2"),
        ("R05", plain3(profile=v2(rope_type=1, rope_factor=2.0, yarn_beta_fast=32.0)), None,
         "linear RoPE with a YaRN beta set"),
        ("R05", plain3(profile=v2(**{**YARN, "rope_orig_ctx": 0})), None, "YaRN without the original context"),
        ("R05", plain3(profile=v2(**{**YARN, "rope_flags": 3})), None, "rope_flags bit 1 set"),
        ("R05", plain3(profile=v2(**{**YARN, "rope_factor": float("inf")})), None, "YaRN factor infinite"),
        ("R05", plain3(profile=v2(**{**YARN, "yarn_attn_factor": 0.0})), None, "YaRN attention factor 0"),
        ("R05", plain3(profile=v2(rope_flags=1)), None, "truncate flag on default RoPE"),
        ("R05", plain3(profile=v2(mrope_section=[2, 1, 2])), None, "mrope_section does not sum to rot_dim / 2"),
        ("R05", plain3(profile=v2(mrope_interleaved=1)), None, "mrope_interleaved without mrope_section"),
        ("R05", family3_v2(mrope_section=[10, 11, 11]), None, "family 3: mrope differs from the extension"),
        ("R05", plain3(profile=v2(eos_ids=[5, 2])), None, "eos_ids[0] differs from eos_id"),
        ("R05", plain3(profile=v2(eos_ids=[2, 320])), None, "eos id >= vocab"),
        ("R05", plain3(profile=v2(eos_ids=[2, 2])), None, "duplicate eos id"),
        ("R05", plain3(profile=v2(eos_ids=[2], eos3=7)), None, "unused eos slot not zero"),
        ("R05", plain3(profile=v2(n_eos=9, eos0=2)), None, "n_eos 9"),
        ("R05", plain3(profile=v2(prof_v1(eos_id=0xFFFFFFFF), eos_ids=[2])), None, "eos list while eos_id is none"),
        ("R05", plain3(profile=v2(eos_ids=[2])), u32(lambda b: sec(b, 6)[0] + 120 + 76, 0x7FC00001, True),
         "temperature unset with a non-canonical NaN"),
        ("R05", plain3(profile=v2(eos_ids=[2], temperature=-1.0)), None, "temperature -1"),
        ("R05", plain3(profile=v2(eos_ids=[2], top_p=1.5)), None, "top_p 1.5"),
        ("R05", plain3(profile=v2(eos_ids=[2], top_p=0.0)), None, "top_p 0"),
        ("R05", plain3(profile=v2(eos_ids=[2], min_p=1.25)), None, "min_p 1.25"),
        ("R05", plain3(profile=v2(eos_ids=[2], repetition_penalty=0.0)), None, "repetition_penalty 0"),
        ("R05", plain3(profile=v2(eos_ids=[2], top_k=321)), None, "top_k larger than the vocab"),
        ("R05", plain3(tensors=no_mtp_t, profile=v2(eos_ids=[2], mtp_layers=1)), None,
         "mtp_layers 1 without mtp.* tensors"),
        ("R05", plain3(tensors=linear_mtp3()["tensors"], profile=v2(eos_ids=[2])), None,
         "mtp.* tensors with mtp_layers 0 (a checkpoint whose MTP head was dropped must carry no mtp.* tensors)"),
        ("R05", mtp_neg((), 1), None, "mtp.fc and mtp.norm only, no mtp.layers.<i>, with mtp_layers 1 "
                                      "(mtp_layers counts layer indices, not tensors)"),
        ("R05", mtp_neg((0,), 2), None, "mtp_layers 2 with only layer index 0"),
        ("R05", mtp_neg((0, 1), 1), None, "mtp_layers 1 with layer indices 0 and 1"),
        ("R05", mtp_neg((1,), 1), None, "mtp_layers 1 with layer index 1 instead of 0"),
        ("R05", mtp_neg((0, 2), 2), None, "mtp_layers 2 with layer indices 0 and 2 (gap)"),
        ("R05", mtp_neg((0,), 1, ["mtp.layers.00.post_attention_layernorm.weight"]), None,
         "MTP layer index with a leading zero (00)"),
        ("R05", mtp_neg((0,), 1, ["mtp.layers.x.post_attention_layernorm.weight"]), None,
         "MTP layer index that is not a number"),
        ("R05", mtp_neg((0,), 1, ["mtp.layers.0"]), None, "mtp.layers.<i> with no dot and name after the index"),
        ("R05", plain3(profile=v2(eos_ids=[2], mtp_dedicated_emb=1)), None, "dedicated MTP embeddings without MTP"),
        # strict JSON (J01-J03), provenance card
        ("J01", S, text_edit(CARD, r"^", "", prefix=b"\xef\xbb\xbf"), "card starts with a byte order mark"),
        ("J01", S, text_edit(CARD, PAD_CARD, '"pad": NaN'), "card holds NaN"),
        ("J01", S, text_edit(CARD, PAD_CARD, '"pad": -Infinity'), "card holds -Infinity"),
        ("J01", S, text_edit(CARD, PAD_CARD, '"pad": 1e999'), "card holds a number that overflows to infinity"),
        ("J01", S, text_edit(CARD, PAD_CARD, '"pad": "a", "pad": "b"'), "card repeats a key"),
        ("J01", S, text_edit(CARD, PAD_CARD, '"pad": "\\ud800"'), "card holds a lone surrogate escape"),
        ("J02", S, text_edit(CARD, PAD_CARD, '"pad": null'), "card holds null"),
        ("J02", S, text_edit(CARD, PAD_CARD, '"pad": [1, {"x": null}]'), "card holds a nested null"),
        # strict JSON, self-test
        ("J01", S, text_edit(ST, r"^", "", prefix=b"\xef\xbb\xbf"), "self-test starts with a byte order mark"),
        ("J01", S, text_edit(ST, PAD_ST, '"pad":1,"pad":2'), "self-test repeats a key"),
        ("J01", S, text_edit(ST, PAD_ST, '"pad":Infinity'), "self-test holds Infinity"),
        ("J02", S, text_edit(ST, PAD_ST, '"pad":null'), "self-test holds null"),
        ("J03", S, text_edit(ST, r'"version":1', '"version":1.0'), "self-test version written as 1.0"),
        ("J03", S, text_edit(ST, r'"version":1', '"version":true'), "self-test version written as true"),
        ("J03", S, text_edit(ST, r'"ids":\[257\]', '"ids":[257.0]'), "tokenize id written as 257.0"),
        ("J03", S, text_edit(ST, r'"greedy_ids":\[257,2\]', '"greedy_ids":[257,2e0]'), "greedy id written as 2e0"),
        ("J03", S, text_edit(ST, r'\[\[257,9\.5\]', '[[2.57e2,9.5]'), "top-list id written as 2.57e2"),
        ("V01", S, text_edit(ST, r'"version":1', '"version":2'), "self-test version 2 (unchanged rule)"),
        ("P02", S, text_edit(CARD, r'"license": "Apache-2.0"', '"license": ""'), "empty license (unchanged rule)"),
        # kit 4, rebuilt 17 Dec 2026: A3 (R02), A4 (R05), A5 (order of J01 against P01/V01)
        ("R02", plain3(compat_minor=2, profile=v2(eos_ids=[2], **YARN), provenance=card("conformance-v3-compat2-profile2")), None,
         "profile version 2 in a minor 3 file with compat_minor 2, which a 4.2 reader accepts (A3)"),
        ("R05", plain3(profile=v2(eos_ids=[2], yarn_beta_fast=-0.0)), None,
         "default RoPE with yarn_beta_fast -0.0 (bit pattern 0x80000000, not 0; A4)"),
        ("J01", S, text_edit(CARD, PAD_CARD, '"pad": "x" "y"', prefix=b"\xef\xbb\xbf"),
         "card with a byte order mark and a later syntax error: J01 (step 1 before step 2)"),
        ("J01", S, raw_edit(CARD, b'"pad": "x', b'"pad": "\xff\xfe" "x'),
         "card with invalid UTF-8 and a syntax error: J01"),
        ("J01", S, raw_edit(CARD, b'"pad": "x', b'"pad": "\xc3x'), "card with invalid UTF-8 only: J01, not P01"),
        ("J01", S, text_edit(CARD, PAD_CARD, '"pad": 1,, "q": NaN'), "card with a syntax error, then NaN: J01"),
        ("J01", S, text_edit(CARD, PAD_CARD, '"pad": 1e999 2'), "card with 1e999 and a syntax error: J01"),
        ("J01", S, text_edit(CARD, PAD_CARD, '"pad": "\\ud800" "x"'),
         "card with a lone surrogate escape and a syntax error: J01"),
        ("J01", S, text_edit(ST, PAD_ST, '"pad":[1 2],"q":NaN'), "self-test with a syntax error, then NaN: J01"),
        ("P01", S, text_edit(CARD, PAD_CARD, '"pad": {"a": 1, "a": 2}, "q": ]'),
         "card repeating a key in an inner object, with a syntax error after it: P01 (step 2 before step 3)"),
        ("V01", S, text_edit(ST, PAD_ST, '"pad":{"a":1,"a":2},"q":]'),
         "self-test repeating a key in an inner object, with a syntax error after it: V01 (step 2 before step 3)"),
        # kit 4, v3 of 17 Dec 2026 (second reader's item 2)
        ("J01", signed3_big(), text_edit(CARD, r'"big": "y+"', '"big": ' + "9" * 400),
         "card with a 400-digit integer, infinite as an IEEE-754 double: J01 (integer or not)"),
    ]


def build_one(kw, mut, vid):
    main, shards = K.build_kisi_set(**kw, shard_stem=vid)
    if mut is not None and mut(main, shards):
        K.rehash(main, V42.TEST_KEY)
    return main, shards


def check(path, valid, rule, mode="check"):
    """Run the 4.3 reference reader. Returns (accepted, rule or None, dump or None)."""
    try:
        k = K.Kisi(path, reader_minor=3)
        if mode == "verify":
            k.verify_payload()
        d = k.dump()
        if k.minor >= 2 and k.hash_alg == 1:
            k.verify_payload()
        k.close()
        return True, None, d
    except K.Rejected as r:
        return False, r.rule, None


def overrides_kit3(kit3):
    man = json.load(open(os.path.join(kit3, "MANIFEST.json")))
    out = {}
    for v in man["vectors"]:
        ok, rule, dump = check(os.path.join(kit3, v["file"]), v["valid"], v["rule"], v.get("mode", "check"))
        if ok != v["valid"]:
            if v["id"] not in EXPECTED_FLIPS:
                raise SystemExit("kit-3 vector %s changes verdict under 4.3 (%s): not expected" % (v["id"], rule))
            out[v["id"]] = {"valid": ok, "rule": rule, "why": EXPECTED_FLIPS[v["id"]]}
        elif not ok and rule != v["rule"]:
            out[v["id"]] = {"valid": False, "rule": rule, "why": "still rejected, by another rule under 4.3"}
        if ok:
            out.setdefault(v["id"], {"valid": True, "rule": None})["expect"] = dump
    flipped = {k for k, x in out.items() if x.get("why") in EXPECTED_FLIPS.values()}
    if flipped != set(EXPECTED_FLIPS):
        raise SystemExit("expected verdict changes missing: %s" % sorted(set(EXPECTED_FLIPS) - flipped))
    return {"kit_version": man["kit_version"], "spec": man["spec"], "vectors": out}


def main(out, kit3=None):
    os.makedirs(out, exist_ok=True)
    vectors = []
    for vid, fn, desc, *mut in VALID:
        kw = fn()
        buf, shards = build_one(kw, mut[0] if mut else None, vid)
        vectors.append((vid, buf, shards, True, None, desc, kw["minor"]))
    counts = {}
    for rule, kw, mut, desc in negatives():
        counts[rule] = counts.get(rule, 0) + 1
        vid = "n3_%s_%d" % (rule, counts[rule])
        buf, shards = build_one(kw, mut, vid)
        vectors.append((vid, buf, shards, False, rule, desc, kw["minor"]))
    manifest = {"kit": "KISI-CONFORMANCE", "spec": K.SPEC_43, "kit_version": KIT, "reader_minor": 3,
                "note": "KISI 4.3.0 final, 17 Dec 2026", "vectors": []}
    vectors.sort(key=lambda v: (not v[3], v[0]))
    for vid, buf, shards, valid, rule, desc, minor in vectors:
        path = os.path.join(out, vid + ".kisi4")
        with open(path, "wb") as f:
            f.write(buf)
        for sname, sbuf in shards:
            with open(os.path.join(out, sname), "wb") as f:
                f.write(sbuf)
        ok, got, dump = check(path, valid, rule)
        if ok != valid or got != rule:
            raise SystemExit("vector %s: expected %s, reference reader says %s"
                             % (vid, rule or "valid", got or "valid"))
        e = {"id": vid, "file": vid + ".kisi4", "valid": valid, "rule": rule, "desc": desc, "minor": 3,
             "format_minor": minor,
             "fnv1a64_file": "%016x" % K.fnv1a64(bytes(buf)), "bytes": len(buf)}
        if shards:
            e["shards"] = [x[0] for x in shards]
        if valid:
            e["expect"] = dump
        manifest["vectors"].append(e)
    if kit3:
        manifest["overrides_kit3"] = overrides_kit3(kit3)
    with open(os.path.join(out, "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True, ensure_ascii=False)
    nv = sum(1 for v in vectors if v[3])
    print("OK %d vectors (%d valid, %d invalid) in %s%s" % (len(vectors), nv, len(vectors) - nv, out,
          ", with %d kit-3 overrides" % len(manifest["overrides_kit3"]["vectors"]) if kit3 else ""))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "vektor43", sys.argv[2] if len(sys.argv) > 2 else None)
