#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh
"""Build the KISI conformance vectors (KISI Format Specification 4.1.0, Level 1 and Level 2).

    python3 -I buat_vektor.py OUT_DIR

Writes OUT_DIR/<id>.kisi4 and OUT_DIR/MANIFEST.json. Every vector is built by the reference writer from
fixed inputs (no randomness), so the output is byte-identical on every machine. Negative vectors start from a
valid file and break exactly one rule of spec section 9; when the broken byte lies in the meta zone the meta
hash is recomputed, so that the hash check (H11) is not what catches it.
"""
import json
import math
import os
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ref"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kisi_ref as K  # noqa: E402
import vektor42 as V42  # noqa: E402


def f32(vals):
    return struct.pack("<%df" % len(vals), *vals)


def f16(vals):
    return struct.pack("<%de" % len(vals), *vals)


def bf16(vals):
    return b"".join(struct.pack("<H", struct.unpack("<I", struct.pack("<f", v))[0] >> 16) for v in vals)


def seq(n, scale=1.0, off=0.0):
    # deterministic, exactly representable in f16 for small n: multiples of 1/64
    return [((i * 37 + 11) % 129 - 64) / 64.0 * scale + off for i in range(n)]


def q8(rows, cols):
    out = b""
    for r in range(rows):
        for g in range(cols // 32):
            s = 2.0 ** -(r + g + 3)
            qs = [((r * 7 + g * 13 + j * 5) % 255) - 127 for j in range(32)]
            out += struct.pack("<e", s) + struct.pack("<32b", *qs)
    return out


def q4(rows, cols):
    qs, sc = b"", b""
    for r in range(rows):
        for g in range(cols // 32):
            sc += struct.pack("<e", 0.125 * (1 + ((r + g) % 5)) * (-1 if (r + g) % 3 == 0 else 1))
            qs += bytes(((r * 3 + g * 5 + j * 7) % 256) for j in range(16))
    return qs, sc


SPECIALS = [("bos", 1, "<s>"), ("eos", 2, "</s>"), ("turn_user", -1, "<|im_start|>user\n"),
            ("turn_end", -1, "<|im_end|>"), ("tool_call_begin", -1, "<tool_call>"), ("think_begin", -1, "<think>")]


def base_minor0(**over):
    D = 64
    t = [
        ("tok_emb", "F32", [256, D], f32(seq(256 * D, 0.5)), -1),
        ("blk.0.norm1.g", "F16", [D], f16([1.0] * D), 0),
        ("blk.0.delta.qkv.W", "BF16", [3 * D, D], bf16(seq(3 * D * D)), 0),
        ("out.W", "Q8_0", [256, D], q8(256, D), -1),
    ]
    kw = dict(dim=D, heads=4, vocab=256, tensors=t, layers=[{"kind": 2}], tokenizer=K.byte_tokenizer(),
              special_tokens=SPECIALS, provenance={"license": "Apache-2.0", "name": "conformance-minimal"})
    kw.update(over)
    return kw


def all_dtypes():
    D = 64
    qs, sc = q4(8, 64)
    special = [0.0, -0.0, 1.0, -2.5, 65504.0, -65504.0, 6.103515625e-05, 5.960464477539063e-08, math.inf, -math.inf]
    t = [
        ("f32.special", "F32", [10], f32([0.0, -0.0, 1e-45, -3.4028234663852886e38, math.inf, -math.inf, 1.0, 0.1,
                                          -7.5, 3.0]), -1),
        ("f16.special", "F16", [10], f16(special), -1),
        ("bf16.special", "BF16", [2, 5], bf16([0.0, -0.0, 1.0, -2.0, 3.0e38, -3.0e38, 1.0e-38, math.inf, -math.inf,
                                               0.15625]), -1),
        ("q8.mat", "Q8_0", [4, 64], q8(4, 64), -1),
        ("q4.mat.qs", "Q4_0_QS", [8, 64], qs, -1),
        ("q4.mat.sc", "Q4_0_SC", [8, 2], sc, -1),
        ("i32.ids", "I32", [6], struct.pack("<6i", 0, 1, -1, 2147483647, -2147483648, 42), -1),
        ("u8.mask", "U8", [3, 5], bytes(range(0, 255, 17)), -1),
        ("f16.rank3", "F16", [2, 3, 4], f16(seq(24)), -1),
        ("f32.rank4", "F32", [2, 1, 3, 2], f32(seq(12)), -1),
        ("tok_emb", "F16", [256, D], f16(seq(256 * D, 0.25)), -1),
    ]
    return base_minor0(tensors=t, provenance={"license": "Apache-2.0", "name": "conformance-all-dtypes"})


def bpe_multimodal():
    vocab = 300
    entries = [(bytes([i]), 0.0) for i in range(256)]
    merges = []
    for i in range(44):
        a, b = 97 + i % 26, 97 + (i * 7) % 26
        entries.append((bytes([a, b]), -float(i)))
        merges.append((a, b))
    t = [("tok_emb", "F16", [vocab, 64], f16(seq(vocab * 64, 0.5)), -1),
         ("vis.W", "F16", [64, 3 * 8 * 8 + 2], f16(seq(64 * 194, 0.125)), -1),
         ("aud.W", "F16", [64, 320], f16(seq(64 * 320, 0.125)), -1),
         ("blk.0.attn.q.W", "F32", [64, 64], f32(seq(4096)), 0),
         ("blk.1.delta.qkv.W", "F32", [192, 64], f32(seq(192 * 64)), 1)]
    sp = [("bos", 256, ""), ("eos", 257, "</s>"), ("image_begin", 258, "<|vision_start|>"),
          ("audio_begin", 259, "<|audio_start|>"), ("interrupt", -1, "<|sela|>")]
    mod = {"vis_channels": 3, "vis_patch": 8, "vis_grid_max": 32, "vis_in_dim": 194, "ao_kind": 2,
           "ao_sample_rate": 24000, "ao_n_codebook": 16, "ao_codebook": 2048, "ao_frame_rate": 12}
    return dict(dim=64, heads=4, vocab=vocab, tensors=t, layers=[{"kind": 3, "window": 128}, {"kind": 2}],
                tokenizer={"kind": 1, "entries": entries, "merges": merges, "byte_fallback": 1, "teacher": "uji",
                           "teacher_hash64": 0x0123456789ABCDEF},
                special_tokens=sp, modality=mod, modal_mask=15,
                provenance={"license": "Apache-2.0", "name": "conformance-bpe-multimodal",
                            "sumber_data": [{"nama": "sintetis", "lisensi": "CC0-1.0"}]})


def profile(**p):
    d = dict.fromkeys(K.PROFILE_KEYS, 0)
    d.update(p)
    b = K._PROFILE.pack(*[d[k] for k in K.PROFILE_KEYS])
    return b + b"\0" * (K.PROFILE_BYTES - len(b))


def qwen35_minor1():
    D, F, V, H, KV, hd, nk, nv, dk, dv = 64, 96, 128, 4, 2, 16, 2, 2, 16, 16
    C = 2 * nk * dk + nv * dv
    p = profile(family=1, version=1, n_layers=2, dim=D, ffn=F, vocab=V, heads=H, kv_heads=KV, head_dim=hd, rot_dim=4,
                nk=nk, nv=nv, dk=dk, dv=dv, conv_k=4, tie=1, norm_plus_one=1, angle_f32=1, has_tokenizer=0,
                max_context=4096, bos_id=0xFFFFFFFF, eos_id=0xFFFFFFFF, eps=1e-6, eps_l2=1e-6, rope_theta=1e7)
    t = [("emb", "BF16", [V, D], bf16(seq(V * D)), -1), ("norm_akhir", "F32", [D], f32(seq(D)), -1),
         ("rope.inv_freq", "F32", [2], f32([1.0, 0.0031622776]), -1)]
    for l, kind in enumerate((5, 6)):
        t += [("L%d.n1" % l, "F32", [D], f32(seq(D)), l), ("L%d.n2" % l, "F32", [D], f32(seq(D)), l),
              ("L%d.ffn_gate" % l, "BF16", [F, D], bf16(seq(F * D)), l),
              ("L%d.ffn_up" % l, "BF16", [F, D], bf16(seq(F * D)), l),
              ("L%d.ffn_down" % l, "BF16", [D, F], bf16(seq(F * D)), l)]
        if kind == 5:
            t += [("L0.qkv", "BF16", [C, D], bf16(seq(C * D)), 0), ("L0.konv", "F32", [C, 4], f32(seq(C * 4)), 0)]
        else:
            t += [("L1.q", "Q8_0", [2 * H * hd, D], q8(2 * H * hd, D), 1)]
    return dict(dim=D, heads=H, vocab=V, tensors=t, layers=[{"kind": 5, "heads": nv}, {"kind": 6, "heads": H}],
                tokenizer=None, minor=1, profile=p, provenance={"license": "Apache-2.0", "name": "conformance-qwen35"})


def qwen3_minor1():
    kw = qwen35_minor1()
    p = profile(family=2, version=1, n_layers=2, dim=64, ffn=96, vocab=128, heads=4, kv_heads=2, head_dim=16,
                rot_dim=16, tie=1, angle_f32=1, has_tokenizer=1, max_context=4096, bos_id=0xFFFFFFFF, eos_id=1,
                attn_plain=1, eps=1e-6, eps_l2=1e-6, rope_theta=1e6)
    ent = [(bytes([i]), 0.0) for i in range(128)]
    kw.update(profile=p, layers=[{"kind": 6}, {"kind": 6}], tokenizer={"kind": 1, "entries": ent, "merges": [(97, 98)]},
              provenance={"license": "Apache-2.0", "name": "conformance-qwen3"})
    return kw


def build(kw):
    return K.build_kisi(**kw)


# ---------------------------------------------------------------- mutation helpers
def sec(buf, slot):
    return struct.unpack_from("<QQ", buf, 120 + 16 * slot)


def tdir(buf, i):
    return sec(buf, 0)[0] + 160 * i


def set_u32(off, v, meta=True):
    def f(b):
        struct.pack_into("<I", b, off(b) if callable(off) else off, v)
        return meta
    return f


def set_u64(off, v, meta=True):
    def f(b):
        struct.pack_into("<Q", b, off(b) if callable(off) else off, v)
        return meta
    return f


def set_i32(off, v):
    def f(b):
        struct.pack_into("<i", b, off(b), v)
        return True
    return f


def set_bytes(off, data, meta=True):
    def f(b):
        o = off(b) if callable(off) else off
        b[o:o + len(data)] = data
        return meta
    return f


def payload_end_grow(b):
    b += b"\0"          # file one byte longer than file_size
    return False


def shrink(b):
    del b[-1]
    return False


def replace_card(text):
    """Rebuild with a different provenance card (the card is length-checked, so mutate by rebuilding)."""
    def f(kw):
        kw = dict(kw)
        kw["provenance"] = None
        buf = K.build_kisi(**kw)
        o, n = sec(buf, 4)
        new = text
        if len(new) > n:
            raise ValueError("card replacement longer than original")
        buf[o:o + n] = new + b" " * (n - len(new))      # pad with spaces: JSON stays the only issue
        return K.rehash(buf)
    return f


def name_at(i):
    return lambda b: tdir(b, i)


def main(out):
    os.makedirs(out, exist_ok=True)
    vectors = []
    bases = {"v0_minimal": base_minor0(), "v0_all_dtypes": all_dtypes(), "v0_bpe_multimodal": bpe_multimodal(),
             "v1_qwen35": qwen35_minor1(), "v1_qwen3": qwen3_minor1()}
    # extra valid variants
    unknown = base_minor0()
    unknown["tensors"] = unknown["tensors"] + [("vendor.x.extra_data_named_freely", "U8", [16], bytes(range(16)), -1)]
    bases["v0_unknown_tensor_name"] = unknown
    longname = base_minor0()
    longname["tensors"] = longname["tensors"] + [("n" * 95, "F32", [1], f32([1.0]), -1)]
    bases["v0_name_95_chars"] = longname
    fam = qwen35_minor1()
    fam["profile"] = struct.pack("<II", 99, 3) + b"vendor-profile-bytes"
    bases["v1_unknown_profile_family"] = fam
    noprof = base_minor0(minor=1)
    bases["v1_no_profile"] = noprof

    valid_desc = {
        "v0_minimal": "minor 0: one delta layer, byte tokenizer, F32/F16/BF16/Q8_0",
        "v0_all_dtypes": "every dtype incl. Q4_0 pair, I32, U8, rank 3 and 4, f16/bf16 special values (inf, -0, subnormal)",
        "v0_bpe_multimodal": "BPE tokenizer with merges, image RGB + audio in + audio out (codec), attention window",
        "v1_qwen35": "minor 1, profile family 1 (Qwen3.5), no tokenizer section",
        "v1_qwen3": "minor 1, profile family 2 (Qwen3 dense), BPE tokenizer",
        "v0_unknown_tensor_name": "tensor with a name no profile defines: readers MUST accept and MAY ignore",
        "v0_name_95_chars": "longest legal tensor name (95 bytes + NUL)",
        "v1_unknown_profile_family": "minor 1, profile family 99: container valid, profile opaque",
        "v1_no_profile": "minor 1 without a profile section (slot 6 empty)",
    }
    for vid, kw in bases.items():
        buf = build(kw)
        vectors.append((vid, buf, True, None, valid_desc[vid], kw.get("minor", 0), [], "check"))

    m0 = bases["v0_minimal"]
    m1 = bases["v1_qwen35"]
    mm = bases["v0_bpe_multimodal"]
    neg = [
        # header (spec 4)
        ("H01", m0, lambda b: (b.__delitem__(slice(16000, None)), False)[1], "file shorter than the header"),
        ("H02", m0, set_bytes(0, b"KISI0005", False), "wrong magic"),
        ("H03", m0, set_u32(8, 5, False), "version 5"),
        ("H04", m0, set_u32(12, 3, False), "format_minor 3 (newer than the spec)"),
        ("H05", m0, payload_end_grow, "file longer than file_size"),
        ("H05", m0, shrink, "file shorter than file_size (truncated download)"),
        ("H06", m0, set_u32(20, 33, False), "dim not a multiple of 32"),
        ("H06", m0, set_u32(24, 5, False), "heads does not divide dim"),
        ("H06", m0, set_u32(36, 1, False), "top_k > num_experts"),
        ("H06", m0, set_u32(52, 2, False), "modal_mask without the text bit"),
        ("H06", m0, set_u32(16, 0, False), "n_layers 0"),
        ("H07", m0, set_bytes(1000, b"\x01", False), "reserved header byte not zero"),
        ("H07", m0, set_u32(56, 1, False), "header padding not zero"),
        ("H08", m0, set_u64(72, 8192, False), "meta_offset not 16384"),
        ("H09", m0, set_u64(96, 16384 * 2 + 64, False), "payload_offset not 16384-aligned"),
        ("H10", m0, set_u64(120 + 16 * 7, 16384, False), "unused section slot 7 not zero"),
        ("H10", m0, set_u64(120 + 16 * 6, 16384, False), "slot 6 used in a minor 0 file"),
        ("H10", m0, lambda b: (struct.pack_into("<Q", b, 120 + 16 * 4, sec(b, 4)[0] + 3), False)[1],
         "section offset not a multiple of 8"),
        ("H10", m0, lambda b: (struct.pack_into("<Q", b, 120 + 16 * 4 + 8, 1 << 40), False)[1],
         "section length past the meta zone"),
        ("H11", m0, lambda b: (b.__setitem__(sec(b, 4)[0] + 1, b[sec(b, 4)[0] + 1] ^ 0x20), False)[1],
         "one bit flipped in the provenance card, hash not updated (silent corruption)"),
        # tensor directory (spec 5)
        ("T01", m0, set_u32(44, 3, False), "n_tensors disagrees with the directory size"),
        ("T02", m0, set_bytes(name_at(0), b"x" * 96), "name without NUL"),
        ("T02", m0, set_bytes(name_at(0), b"tok emb\0"), "name with a space"),
        ("T02", m0, set_bytes(lambda b: tdir(b, 0) + 50, b"Z"), "garbage after the name's NUL"),
        ("T02", m0, set_bytes(name_at(0), b"\0"), "empty name"),
        ("T03", m0, set_bytes(name_at(1), b"tok_emb\0" + b"\0" * 88), "duplicate name"),
        ("T04", m0, set_u32(lambda b: tdir(b, 0) + 96, 8), "unknown dtype 8"),
        ("T05", m0, set_u32(lambda b: tdir(b, 1) + 100, 0), "ndim 0"),
        ("T05", m0, set_u32(lambda b: tdir(b, 1) + 100, 5), "ndim 5"),
        ("T05", m0, set_u64(lambda b: tdir(b, 1) + 112, 1), "unused dimension not zero"),
        ("T06", m0, set_u64(lambda b: tdir(b, 0) + 144, 4), "bytes disagree with shape"),
        ("T06", m0, set_u64(lambda b: tdir(b, 3) + 112, 48), "Q8_0 with columns not a multiple of 32"),
        ("T06", m0, set_u64(lambda b: tdir(b, 1) + 104, (1 << 40) + 1), "dimension above 2^40 (overflow guard)"),
        ("T07", m0, lambda b: (struct.pack_into("<Q", b, tdir(b, 1) + 136,
                                                struct.unpack_from("<Q", b, tdir(b, 1) + 136)[0] + 32), True)[1],
         "tensor offset not 64-aligned"),
        ("T07", m0, set_u64(lambda b: tdir(b, 1) + 136, 16384), "tensor inside the meta zone"),
        ("T07", m0, lambda b: (struct.pack_into("<Q", b, tdir(b, 0) + 136, len(b) - 64), True)[1],
         "tensor runs past the end of the file"),
        ("T08", m0, set_i32(lambda b: tdir(b, 1) + 152, 1), "layer index == n_layers"),
        ("T08", m0, set_i32(lambda b: tdir(b, 1) + 152, -2), "layer index -2"),
        ("T09", bases["v0_all_dtypes"], set_bytes(lambda b: tdir(b, 5), b"q4.lain.sc\0"), "Q4_0 .sc sibling missing"),
        # layers (spec 6)
        ("L01", m0, set_u32(16, 2, False), "n_layers disagrees with the layer table"),
        ("L02", m0, set_u32(lambda b: sec(b, 1)[0], 7), "layer kind 7"),
        ("L02", m0, set_u32(lambda b: sec(b, 1)[0], 5), "layer kind 5 (qdelta) in a minor 0 file"),
        ("L03", m0, set_u32(lambda b: sec(b, 1)[0] + 4, 128), "layer dim differs from header dim"),
        ("L04", m0, set_u64(lambda b: sec(b, 1)[0] + 32, 16384 * 4), "block offset on a non-kisi3 layer"),
        # tokenizer (spec 7)
        ("K01", m0, lambda b: (struct.pack_into("<Q", b, 120 + 16 * 2 + 8, 0), True)[1],
         "empty tokenizer section in a minor 0 file"),
        ("K02", m0, set_u32(lambda b: sec(b, 2)[0] + 4, 255), "n_entries != vocab"),
        ("K02", m0, set_u32(lambda b: sec(b, 2)[0] + 12, 2), "byte_fallback 2"),
        ("K03", m0, set_bytes(lambda b: sec(b, 2)[0] + 88 + 6, b"\x07"), "byte tokenizer entry 0 is not byte 0"),
        ("K04", mm, lambda b: (struct.pack_into("<I", b, sec(b, 2)[0] + sec(b, 2)[1] - 4, 300), True)[1],
         "merge refers to token 300 >= vocab"),
        # special tokens
        ("S01", m0, lambda b: (struct.pack_into("<Q", b, 120 + 16 * 3 + 8, sec(b, 3)[1] - 8), True)[1],
         "special token section not a multiple of 64"),
        ("S02", m0, set_u32(lambda b: sec(b, 3)[0], 0), "special token role 0"),
        ("S02", m0, set_i32(lambda b: sec(b, 3)[0] + 4, 256), "special token id >= vocab"),
        # provenance
        ("P01", m0, "card:" + "[1,2]", "provenance card is a JSON array"),
        ("P01", m0, "card:" + '{"license": "Apache-2.0",', "provenance card is truncated JSON"),
        # modality
        ("M01", m0, set_u32(lambda b: sec(b, 5)[0] + 64, 1), "modality reserved word not zero"),
        ("M02", mm, set_u32(lambda b: sec(b, 5)[0], 2), "image slot with 2 channels"),
        ("M03", mm, set_u32(lambda b: sec(b, 5)[0] + 20, 10), "audio-in with 10 mel bands"),
        ("M04", mm, set_u32(lambda b: sec(b, 5)[0] + 40, 3), "audio-out kind 3"),
        # profile (minor 1)
        ("L02", m1, set_u32(lambda b: sec(b, 1)[0], 8), "layer kind 8 in a minor 1 file"),
        ("R01", m1, set_u64(120 + 16 * 6 + 8, 4, False), "profile section of 4 bytes"),
        ("R02", m1, set_u32(lambda b: sec(b, 6)[0] + 4, 2), "profile version 2 for family 1"),
        ("R03", m1, set_u32(lambda b: sec(b, 6)[0] + 12, 128), "profile dim differs from the header"),
        ("R03", m1, set_u32(lambda b: sec(b, 6)[0] + 4 * 18, 1), "has_tokenizer=1 but no tokenizer section"),
    ]
    for vid, fn, desc, *mut in V42.VALID:
        kw = fn()
        main_buf, shards = K.build_kisi_set(**kw, shard_stem=vid)
        if mut and mut[0](main_buf, shards):
            K.rehash(main_buf, V42.TEST_KEY)
        vectors.append((vid, main_buf, True, None, desc, 2, shards, "check"))
    counts = {}
    for rule, kw, mut, desc in V42.negatives():
        counts[rule] = counts.get(rule, 0) + 1
        vid = "n2_%s_%d" % (rule, counts[rule])
        main_buf, shards = K.build_kisi_set(**kw, shard_stem=vid)
        if mut is not None and mut(main_buf, shards):
            K.rehash(main_buf, V42.TEST_KEY)
        vectors.append((vid, main_buf, False, rule, desc, kw.get("compat_minor") or kw.get("minor", 0), shards,
                        "verify" if rule == "D03" else "check"))
    counts = {}
    for rule, kw, mut, desc in neg:
        counts[rule] = counts.get(rule, 0) + 1
        vid = "n_%s_%d" % (rule, counts[rule])
        if isinstance(mut, str):
            buf = replace_card(mut[5:].encode())(kw)
        else:
            buf = build(kw)
            if mut(buf):
                K.rehash(buf)
        vectors.append((vid, buf, False, rule, desc, kw.get("minor", 0), [], "check"))

    manifest = {"kit": "KISI-CONFORMANCE", "spec": K.SPEC, "kit_version": 3, "vectors": []}
    vectors.sort(key=lambda v: (v[5], not v[2], v[0]))
    for vid, buf, ok, rule, desc, minor, shards, mode in vectors:
        path = os.path.join(out, vid + ".kisi4")
        with open(path, "wb") as f:
            f.write(buf)
        for sname, sbuf in shards:
            with open(os.path.join(out, sname), "wb") as f:
                f.write(sbuf)
        e = {"id": vid, "file": vid + ".kisi4", "valid": ok, "rule": rule, "desc": desc, "minor": minor,
             "fnv1a64_file": "%016x" % K.fnv1a64(bytes(buf)) if len(buf) < 4 << 20 else None, "bytes": len(buf)}
        if shards:
            e["shards"] = [x[0] for x in shards]
        if mode != "check":
            e["mode"] = mode
        if ok:
            k = K.Kisi(path)
            e["expect"] = k.dump()
            if minor >= 2 and k.hash_alg == 1:
                k.verify_payload()
            k.close()
        else:
            try:
                k = K.Kisi(path)
                if mode == "verify":
                    k.verify_payload()
                k.close()
                raise SystemExit("negative vector %s was ACCEPTED by the reference reader" % vid)
            except K.Rejected as r:
                if r.rule != rule:
                    raise SystemExit("vector %s: reference rejected with %s, expected %s (%s)" % (vid, r.rule, rule, r))
        manifest["vectors"].append(e)
    with open(os.path.join(out, "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True, ensure_ascii=False)
    nv = sum(1 for v in vectors if v[2])
    print("OK %d vectors (%d valid, %d invalid) in %s" % (len(vectors), nv, len(vectors) - nv, out))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "vektor")
