#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh
"""Build the 4.4 conformance vectors (kit version 5): format_minor 4, QPACK float modes, affine 1-bit,
layer kind 7 and profile family 4.

    python3 -I buat_vektor44.py OUT_DIR [KIT4_DIR]

Writes OUT_DIR/<id>.kisi4 and OUT_DIR/MANIFEST.json. Every vector comes from fixed inputs (byte-identical on every
machine) and every negative vector breaks exactly one rule. The reference reader checks each vector as a 4.4 reader
(kisi_ref.Kisi(..., reader_minor=4)). The values of every float-mode tensor are computed twice, by the numpy path and
by the pure-Python path of the reference reader, and must be equal bit for bit.

With KIT4_DIR, the 4.4 reader runs every kit-4 vector and the differences go to MANIFEST.json "overrides_kit4"
(jalankan.py --override). The script stops if any kit-4 vector other than those in EXPECTED_FLIPS changes its verdict.

KISI 4.4.0 (spek/KISI-FORMAT-4.4.md) is final since 27 Dec 2026; the vectors are those of draft 2, byte-identical.
"""
import json
import os
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ref"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kisi_ref as K  # noqa: E402
import vektor42 as V42  # noqa: E402

KIT = 5
PAD = "x" * 96

EXPECTED_FLIPS = {
    "n3_H04_1": "format_minor 4 is no longer newer than the reader: a plain minor 4 file is valid",
    "n3_H04_2": "format_minor 5 with compat_minor 4 is read as minor 4 by a 4.4 reader",
    "v3_compat4": "a minor 4 file is read natively, so flags, pad and header bytes past 492 must be zero",
}


def card(name):
    return {"license": "Apache-2.0", "name": name, "pad": PAD}


def _u8(vals):
    return bytes(vals)


def fp(name, shape, mode, layer=-1, seed=0, glob=None, sc_bad=None):
    """A QPACK float-mode tensor (mode 2 nvfp4, 3 mxfp4, 4 mxfp8) plus its U8 scales and, for nvfp4, an optional
    F32 global scale tensor (glob: list of factors). Codes and scale bytes avoid the NaN patterns."""
    bits, group = K.QMODE_FIXED[mode]
    rows = 1
    for d in shape[:-1]:
        rows *= d
    cols = shape[-1]
    if bits == 4:
        code = lambda r, j: (r * 5 + j * 3 + seed) % 16
    else:
        code = lambda r, j: [c for c in range(256) if c & 0x7F != 0x7F][(r * 37 + j * 11 + seed) % 254]
    data = V42.pack_rows(rows, cols, bits, code)
    ng = rows * (cols // group)
    if mode == 2:     # E4M3FN scale bytes: positive, normal and subnormal, never 0x7f
        sb = [[0x38, 0x30, 0x40, 0x04, 0x2A, 0x51, 0x3F, 0x01][(g * 3 + seed) % 8] for g in range(ng)]
    else:             # E8M0: 2^(e-127) around 1, never 0xff
        sb = [120 + (g * 7 + seed) % 15 for g in range(ng)]
    if sc_bad is not None:
        sb[0] = sc_bad
    q = {"mode": mode, "bits": bits, "group": group, "scales": name + ".scales", "biases": None}
    out = [(name, "QPACK", list(shape), data, layer, q),
           (name + ".scales", "U8", list(shape[:-1]) + [cols // group], _u8(sb), layer)]
    if glob is not None:
        q["biases"] = name + ".weight_scale_2"
        gshape = list(shape[:-2]) or [1]
        out.append((name + ".weight_scale_2", "F32", gshape, struct.pack("<%df" % len(glob), *glob), layer))
    return out


def fp_all():
    t = V42.base_tensors()
    t += fp("experts.gate_proj", [3, 16, 64], 2, seed=1, glob=[4.5e-05, 5.75e-05, 0.25])
    t += fp("nv.plain", [8, 32], 2, seed=2)
    t += fp("nv.global1", [8, 32], 2, seed=3, glob=[0.125])
    t += fp("mx4.w", [8, 64], 3, seed=4)
    t += fp("mx8.w", [8, 64], 4, seed=5)
    t += V42.qpack("a1.g32", [4, 64], 1, 32, "BF16", seed=6)
    t += V42.qpack("a1.g128", [2, 128], 1, 128, "F16", seed=7)
    return t


def plain4(**over):
    kw = dict(dim=64, heads=4, vocab=320, tensors=fp_all(), layers=[{"kind": 2}], tokenizer=V42.bpe_small(320), minor=4,
              digests=True, provenance=card("conformance-v4-fp"))
    kw.update(over)
    return kw


FAM4 = dict(n_layers=3, dim=64, ffn=32, vocab=320, heads=4, kv_heads=2, head_dim=16, conv_k=4, has_tokenizer=1,
            max_context=4096, eos_id=2, eps=1e-6, num_experts=4, top_k=2, window=16, local_layers=[0, 2],
            loop_start=1, loop_end=2, loop_passes=3, loop_gate_rank=8, d_rel=4, rel_extent=16, attn_res_block=2,
            attn_res_norm=1, vocab_unpadded=300, log_n_floor=8192, flags=3, final_softcap=30.0, gate_softcap=4.0,
            up_softcap=25.0, route_scale=8.0, log_alpha=0.1, qk_clip=22.627416997969522, rel_clip=8.0)


def prof4(v2=True, **over):
    f = dict(FAM4)
    f.update({k: x for k, x in over.items() if k not in K.PROFILE_V2_KEYS})
    p = K.profile_family4(**f)
    if not v2:
        return p
    vk = {k: x for k, x in over.items() if k in K.PROFILE_V2_KEYS}
    return K.profile_v2(p, eos_ids=[2], **vk)


def fam4_layers(windows=(16, 0, 16), kinds=(7, 7, 7)):
    return [{"kind": k, "num_experts": 4, "top_k": 2, "expert_dim": 32, "window": w} for k, w in zip(kinds, windows)]


def fam4_tensors(extra=()):
    t = V42.base_tensors() + [("kepala", "BF16", [320, 64], V42._bf16([((i * 11) % 61 - 30) / 64.0
                                                                       for i in range(320 * 64)]), -1)]
    for i in range(3):
        t += fp("L%d.mlp.switch_mlp.gate_proj" % i, [4, 32, 64], 2, layer=i, seed=10 + i, glob=[0.5, 0.25, 0.125, 2.0])
        t += V42.qpack("L%d.self_attn.q_proj" % i, [64, 64], 8, 64, "BF16", layer=i, seed=20 + i)
    return t + list(extra)


def family4(**over):
    kw = dict(dim=64, heads=4, vocab=320, tensors=fam4_tensors(), layers=fam4_layers(), tokenizer=V42.bpe_small(320),
              minor=4, digests=True, num_experts=4, expert_dim=32, top_k=2, profile=prof4(),
              provenance=card("conformance-v4-family4"))
    kw.update(over)
    return kw


def plain_affine4(**over):
    t = V42.base_tensors() + V42.qpack("L0.ffn_up", [96, 64], 4, 64, "BF16", layer=0)
    kw = dict(dim=64, heads=4, vocab=320, tensors=t, layers=[{"kind": 2}], tokenizer=V42.bpe_small(320), minor=4,
              digests=True, provenance=card("conformance-v4-plain"))
    kw.update(over)
    return kw


VALID = [
    ("v4_fp_all", plain4, "minor 4: nvfp4 (expert stack with global scales, plain, with a [1] global scale), mxfp4, "
                          "mxfp8 and affine 1-bit (groups 32 and 128)"),
    ("v4_family4", family4, "minor 4: profile family 4 (version 2), three layers of kind 7 (local, global, local), "
                            "nvfp4 experts with global scales"),
    ("v4_plain", plain_affine4, "minor 4 without any 4.4 addition, compat_minor 0"),
    ("v4_compat3", lambda: plain_affine4(compat_minor=3), "minor 4 without any 4.4 addition, compat_minor 3"),
]


def sec(b, slot):
    return struct.unpack_from("<QQ", b, 120 + 16 * slot)


def u32(off, v, meta=True):
    def f(b, sh):
        struct.pack_into("<I", b, off(b) if callable(off) else off, v)
        return meta
    return f


def ext_field(name, field_off, size="<I"):
    """Offset of a tensor_ext field of tensor `name` (record: shard u32, qmode u8, qbits u8, qgroup u16, scales u32,
    biases u32, sha 32)."""
    def off(b):
        o, n = sec(b, 0)
        for i in range(n // 160):
            raw = bytes(b[o + 160 * i:o + 160 * i + 96]).rstrip(b"\0").decode()
            if raw == name:
                return sec(b, 7)[0] + 48 * i + field_off
        raise KeyError(name)
    return off


def u8(off, v):
    def f(b, sh):
        b[off(b)] = v
        return True
    return f


def u16(off, v):
    def f(b, sh):
        struct.pack_into("<H", b, off(b), v)
        return True
    return f


def swap_tensor(t, name, **q):
    out = []
    for x in t:
        if x[0] == name and len(x) > 5:
            x = x[:5] + (dict(x[5], **q),)
        out.append(x)
    return out


def replace_tensor(t, name, dtype=None, shape=None, data=None):
    out = []
    for x in t:
        if x[0] == name:
            x = (x[0], dtype or x[1], shape or x[2], x[3] if data is None else data, x[4]) + tuple(x[5:])
        out.append(x)
    return out


def negatives():
    P = plain4()
    t = fp_all()
    nan = float("nan")
    prof_off = lambda at: (lambda b: sec(b, 6)[0] + at)
    return [
        # QPACK float modes (Q01, Q03, Q05)
        ("Q01", P, u16(ext_field("nv.plain", 6), 32), "nvfp4 with qgroup 32"),
        ("Q01", P, u8(ext_field("nv.plain", 4), 5), "qmode 5"),
        ("Q01", P, u8(ext_field("mx8.w", 5), 4), "mxfp8 with qbits 4"),
        ("Q01", plain4(minor=3, tensors=V42.base_tensors() + fp("nv.plain", [8, 32], 2, seed=2)), None,
         "nvfp4 in a minor 3 file"),
        ("Q01", plain4(minor=3, tensors=V42.base_tensors() + V42.qpack("a1.g32", [4, 64], 1, 32, "BF16", seed=6)), None,
         "affine 1-bit in a minor 3 file"),
        ("Q03", plain4(tensors=replace_tensor(t, "mx4.w.scales", dtype="BF16", data=bytes(8 * 2 * 2))), None,
         "mxfp4 scales stored as BF16"),
        ("Q03", plain4(tensors=swap_tensor(t, "mx8.w", biases="mx4.w.scales")), None, "mxfp8 with a biases index"),
        ("Q03", plain4(tensors=replace_tensor(t, "nv.plain.scales", shape=[16, 8], data=bytes(128))), None,
         "nvfp4 scales of the wrong shape"),
        ("Q05", plain4(tensors=replace_tensor(t, "experts.gate_proj.weight_scale_2", shape=[2, 1],
                                              data=struct.pack("<2f", 1.0, 1.0))), None,
         "global scale of shape [2, 1] for a [3][16][64] expert stack"),
        ("Q05", plain4(tensors=replace_tensor(t, "nv.global1.weight_scale_2", dtype="BF16", shape=[2],
                                              data=bytes(4))), None, "global scale stored as BF16"),
        ("Q05", plain4(tensors=swap_tensor(t, "nv.plain", biases="nv.plain.scales")), None,
         "global scale index pointing at the tensor's own scales"),
        ("Q05", plain4(tensors=replace_tensor(t, "nv.global1.weight_scale_2", data=struct.pack("<f", 0.0))), None,
         "global scale 0"),
        ("Q05", plain4(tensors=replace_tensor(t, "experts.gate_proj.weight_scale_2",
                                              data=struct.pack("<3f", 1.0, nan, 1.0))), None, "global scale NaN"),
        ("Q05", plain4(tensors=replace_tensor(t, "experts.gate_proj.weight_scale_2",
                                              data=struct.pack("<3f", 1.0, -1.0, 1.0))), None, "global scale negative"),
        # header and layers
        ("H07", plain4(compat_minor=3), None, "nvfp4 in a minor 4 file with compat_minor 3"),
        ("H07", family4(compat_minor=3), None, "family 4 in a minor 4 file with compat_minor 3"),
        ("H07", plain_affine4(), u32(488, 1, meta=False), "compat_minor 1 in a minor 4 file"),
        ("L02", plain_affine4(minor=3, layers=[{"kind": 7}]), None, "layer kind 7 in a minor 3 file"),
        ("L05", plain_affine4(layers=[{"kind": 7}]), None, "layer kind 7 without profile family 4"),
        ("L05", family4(layers=fam4_layers(kinds=(7, 6, 7))), None, "family 4 with a layer of kind 6"),
        # profile family 4 (R02, R06)
        ("R02", family4(profile=prof4(v2=False)), None, "family 4 with a version 1 profile"),
        ("R02", family4(), u32(prof_off(400), 1), "family 4: byte 400 (reserved) not zero"),
        ("R02", family4(), u32(prof_off(124), 1), "family 4: byte between the common part and the extension not zero"),
        ("R06", family4(layers=fam4_layers(windows=(16, 16, 16))), None, "global layer with a window in the layer table"),
        ("R06", family4(layers=fam4_layers(windows=(8, 0, 8))), None, "layer-table window differs from the profile"),
        ("R06", family4(profile=prof4(loop_end=4)), None, "loop_end past n_layers"),
        ("R06", family4(profile=prof4(loop_start=2, loop_end=2)), None, "empty loop (loop_start == loop_end)"),
        ("R06", family4(profile=prof4(loop_passes=0)), None, "loop_passes 0"),
        ("R06", family4(profile=prof4(shared_experts=1)), None, "shared_experts 1"),
        ("R06", family4(profile=prof4(num_experts=8)), None, "num_experts differs from the header"),
        ("R06", family4(profile=prof4(rot_dim=8, rope_theta=1e6)), None, "rot_dim and rope_theta set"),
        ("R06", family4(profile=prof4(tie=1)), None, "tie 1"),
        ("R06", family4(profile=prof4(local_layers=[0, 2, 3])), None, "local_layers bit at n_layers"),
        ("R06", family4(profile=prof4(vocab_unpadded=321)), None, "vocab_unpadded larger than vocab"),
        ("R06", family4(profile=prof4(flags=4)), None, "flags bit 2"),
        ("R06", family4(profile=prof4(final_softcap=nan)), None, "final_softcap NaN"),
        ("R06", family4(profile=prof4(route_scale=0.0)), None, "route_scale 0"),
        ("R06", family4(profile=prof4(d_rel=0)), None, "d_rel 0"),
        ("R06", family4(profile=prof4(attn_res_norm=2)), None, "attn_res_norm 2"),
        ("R06", family4(tensors=fam4_tensors([("mtp.layers.0.norm.weight", "F32", [64], V42._f32([1.0] * 64), -1)]),
                        profile=prof4(mtp_layers=1)), None, "family 4 with mtp_layers 1 (no drafter in 4.4)"),
    ]


def build_one(kw, mut, vid):
    main, shards = K.build_kisi_set(**kw, shard_stem=vid)
    if mut is not None and mut(main, shards):
        K.rehash(main, V42.TEST_KEY)
    return main, shards


def check(path, rmin=4):
    try:
        k = K.Kisi(path, reader_minor=rmin)
        d = k.dump()
        if k.minor >= 2 and k.hash_alg == 1:
            k.verify_payload()
        for name, t in k.tensors.items():         # numpy path == pure-Python path for the float modes
            if t["dtype"] == "QPACK" and t["qmode"] != 1:
                a = k.values(name).astype("<f4").tobytes()
                b = struct.pack("<%df" % (len(a) // 4), *k._values_py(name, t, k.raw(name)))
                if a != b:
                    raise SystemExit("%s: %s numpy and Python values differ" % (path, name))
        k.close()
        return True, None, d
    except K.Rejected as r:
        return False, r.rule, None


def overrides_kit4(kit4):
    man = json.load(open(os.path.join(kit4, "MANIFEST.json")))
    out = {}
    for v in man["vectors"]:
        ok, rule, dump = check(os.path.join(kit4, v["file"]))
        if ok != v["valid"]:
            if v["id"] not in EXPECTED_FLIPS:
                raise SystemExit("kit-4 vector %s changes verdict under 4.4 (%s): not expected" % (v["id"], rule))
            out[v["id"]] = {"valid": ok, "rule": rule, "why": EXPECTED_FLIPS[v["id"]]}
        elif not ok and rule != v["rule"]:
            out[v["id"]] = {"valid": False, "rule": rule, "why": "still rejected, by another rule under 4.4"}
        if ok:
            exp = v.get("expect")
            if exp != dump:
                out.setdefault(v["id"], {"valid": True, "rule": None})["expect"] = dump
    flipped = {k for k, x in out.items() if x.get("why") in EXPECTED_FLIPS.values()}
    if flipped != set(EXPECTED_FLIPS):
        raise SystemExit("expected verdict changes missing: %s" % sorted(set(EXPECTED_FLIPS) - flipped))
    return {"kit_version": man["kit_version"], "spec": man["spec"], "vectors": out}


def main(out, kit4=None):
    os.makedirs(out, exist_ok=True)
    vectors = []
    for vid, fn, desc in VALID:
        kw = fn()
        buf, shards = build_one(kw, None, vid)
        vectors.append((vid, buf, shards, True, None, desc, kw["minor"]))
    counts = {}
    for rule, kw, mut, desc in negatives():
        counts[rule] = counts.get(rule, 0) + 1
        vid = "n4_%s_%d" % (rule, counts[rule])
        buf, shards = build_one(kw, mut, vid)
        vectors.append((vid, buf, shards, False, rule, desc, kw["minor"]))
    manifest = {"kit": "KISI-CONFORMANCE", "spec": K.SPEC_44, "kit_version": KIT, "reader_minor": 4,
                "note": "KISI 4.4.0, final 27 Dec 2026", "vectors": []}
    vectors.sort(key=lambda v: (not v[3], v[0]))
    for vid, buf, shards, valid, rule, desc, minor in vectors:
        path = os.path.join(out, vid + ".kisi4")
        with open(path, "wb") as f:
            f.write(buf)
        ok, got, dump = check(path)
        if ok != valid or got != rule:
            raise SystemExit("vector %s: expected %s, reference reader says %s" % (vid, rule or "valid", got or "valid"))
        e = {"id": vid, "file": vid + ".kisi4", "valid": valid, "rule": rule, "desc": desc, "minor": 4,
             "format_minor": minor, "fnv1a64_file": "%016x" % K.fnv1a64(bytes(buf)), "bytes": len(buf)}
        if valid:
            e["expect"] = dump
        manifest["vectors"].append(e)
    if kit4:
        manifest["overrides_kit4"] = overrides_kit4(kit4)
    with open(os.path.join(out, "MANIFEST.json"), "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True, ensure_ascii=False)
    nv = sum(1 for v in vectors if v[3])
    print("OK %d vectors (%d valid, %d invalid) in %s%s" % (len(vectors), nv, len(vectors) - nv, out,
          ", with %d kit-4 overrides" % len(manifest["overrides_kit4"]["vectors"]) if kit4 else ""))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "vektor44", sys.argv[2] if len(sys.argv) > 2 else None)
