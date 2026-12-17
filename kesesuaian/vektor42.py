# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh
"""Minor 2 (spec 4.2) conformance vectors. Imported by buat_vektor.py. Standard library only."""
import hashlib
import json
import struct

import kisi_ref as K

# Public test key. Anyone can sign with it: a file signed by it proves nothing about who made it.
TEST_KEY = hashlib.sha256(b"KISI conformance test key, public, never trust").digest()
OTHER_KEY = hashlib.sha256(b"KISI conformance other key").digest()


def _f16(vals):
    return struct.pack("<%de" % len(vals), *vals)


def _bf16(vals):
    return b"".join(struct.pack("<H", struct.unpack("<I", struct.pack("<f", v))[0] >> 16) for v in vals)


def _f32(vals):
    return struct.pack("<%df" % len(vals), *vals)


def pack_rows(rows, cols, bits, fn):
    """QPACK bytes: per row a little-endian bit stream of cols values of `bits` bits (pure Python)."""
    out = b""
    for r in range(rows):
        acc = 0
        for j in range(cols):
            acc |= (fn(r, j) & ((1 << bits) - 1)) << (j * bits)
        out += acc.to_bytes(cols * bits // 8, "little")
    return out


def qpack(name, shape, bits, group, sdtype, layer=-1, seed=0):
    """A QPACK tensor plus its scales and biases (3 tensor tuples)."""
    rows = 1
    for d in shape[:-1]:
        rows *= d
    cols = shape[-1]
    data = pack_rows(rows, cols, bits, lambda r, j: (r * 31 + j * 7 + seed) % (1 << bits))
    ng = rows * (cols // group)
    sc = [((g * 13 + seed) % 17 - 8) / 64.0 or 0.03125 for g in range(ng)]
    bi = [((g * 5 + seed) % 11 - 5) / 8.0 for g in range(ng)]
    enc = {"F16": _f16, "BF16": _bf16, "F32": _f32}[sdtype]
    gshape = list(shape[:-1]) + [cols // group]
    return [(name, "QPACK", list(shape), data, layer, {"bits": bits, "group": group,
                                                       "scales": name + ".scales", "biases": name + ".biases"}),
            (name + ".scales", sdtype, gshape, enc(sc), layer),
            (name + ".biases", sdtype, gshape, enc(bi), layer)]


def bpe_small(vocab_rows):
    ent = [(bytes([i]), 0.0) for i in range(256)] + [(b"ab", -1.0), (b"abc", -2.0)]
    return {"kind": 1, "entries": ent, "merges": [(97, 98), (256, 99)], "teacher": "conformance"}


CONFIG = json.dumps({"architectures": ["Conformance"], "hidden_size": 64, "vocab_size": 320}, sort_keys=True).encode()
GEN = json.dumps({"do_sample": False, "eos_token_id": 2}).encode()
TOKJ = json.dumps({"version": "1.0", "model": {"type": "BPE", "vocab": {"a": 97, "b": 98, "ab": 256}}}).encode()
TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}").encode()
FILES = [("config.json", CONFIG), ("generation_config.json", GEN), ("tokenizer.json", TOKJ),
         ("chat_template.jinja", TEMPLATE)]
SELFTEST = {
    "version": 1,
    "tokenize": [{"text": "abc", "ids": [257]}, {"text": "ba", "ids": [98, 97]}],
    "chat": [{"messages": [{"role": "user", "content": "hai"}], "add_generation_prompt": True,
              "text": "<|im_start|>user\nhai<|im_end|>\n<|im_start|>assistant\n"}],
    "generate": [{"input_ids": [1, 97, 98], "greedy_ids": [257, 2],
                  "top": [[[257, 9.5], [99, 7.25], [3, 1.0]], [[2, 4.0], [256, 3.5]]],
                  "min_margin": 0.5, "atol": 0.05}],
}


def base_tensors(D=64, V=320):
    t = [("emb", "BF16", [V, D], _bf16([((i * 37) % 129 - 64) / 64.0 for i in range(V * D)]), -1),
         ("norm_akhir", "F32", [D], _f32([1.0] * D), -1)]
    return t


def plain():
    """Minor 2 with nothing optional: no digests, no files, no shards."""
    t = base_tensors() + qpack("L0.ffn_up", [96, 64], 4, 64, "BF16", layer=0)
    return dict(dim=64, heads=4, vocab=320, tensors=t, layers=[{"kind": 2}], tokenizer=bpe_small(320), minor=2,
                provenance={"license": "Apache-2.0", "name": "conformance-v2-plain"})


def qpack_all():
    t = base_tensors()
    combos = [(2, 32, "F16"), (3, 32, "BF16"), (4, 64, "BF16"), (5, 128, "F32"), (6, 32, "F16"), (8, 64, "BF16"),
              (4, 128, "F16"), (8, 32, "F32"), (3, 128, "BF16"), (6, 64, "BF16"), (2, 128, "BF16"), (5, 32, "F16")]
    for i, (bits, grp, sd) in enumerate(combos):
        t += qpack("q.b%d.g%d.%s" % (bits, grp, sd.lower()), [3, 128], bits, grp, sd, seed=i)
    t += qpack("moe.switch_mlp.up_proj", [4, 8, 64], 4, 64, "BF16", seed=99)       # [experts, out, in]
    return dict(dim=64, heads=4, vocab=320, tensors=t, layers=[{"kind": 2}], tokenizer=bpe_small(320), minor=2,
                digests=True, provenance={"license": "Apache-2.0", "name": "conformance-v2-qpack"})


def signed():
    kw = plain()
    kw.update(digests=True, sign_key=TEST_KEY, files=FILES, selftest=SELFTEST,
              provenance={"license": "Apache-2.0", "name": "conformance-v2-signed", "creator": "KISI conformance kit",
                          "data": [{"name": "synthetic", "license": "CC0-1.0"}],
                          "signing": {"signer": "KISI conformance kit (public test key)"}})
    return kw


def sharded():
    t = base_tensors()
    for i in range(6):
        t += qpack("L0.blk%d" % i, [32, 64], 4, 32, "BF16", layer=0, seed=i)
    return dict(dim=64, heads=4, vocab=320, tensors=t, layers=[{"kind": 2}], tokenizer=bpe_small(320), minor=2,
                digests=True, shard_bytes=4096, provenance={"license": "Apache-2.0", "name": "conformance-v2-sharded"})


def family3_profile(**over):
    d = dict.fromkeys(K.PROFILE_KEYS, 0)
    d.update(family=3, version=1, n_layers=2, dim=64, ffn=0, vocab=320, heads=4, kv_heads=2, head_dim=16, rot_dim=4,
             nk=2, nv=4, dk=16, dv=16, conv_k=4, has_tokenizer=1, max_context=1048576, bos_id=0xFFFFFFFF, eos_id=2,
             eps=1e-6, eps_l2=1e-6, rope_theta=1e7)
    e = dict(num_experts=4, top_k=2, moe_ffn=8, shared_ffn=8, norm_topk=1, hc_count=4, hc_lowrank=16, ple_dim=64,
             ple_conv_k=4, ngram_size=3, heads_per_ngram=8, ix_heads=4, ix_kv_heads=1, ix_head_dim=16, ix_budget=64,
             ix_compress=4, ngram_vocab_base=10000000, output_gate=1, pad1=0, ple_layers=(1 << 1).to_bytes(32, "little"),
             mrope0=11, mrope1=11, mrope2=10)
    for k in list(over):
        if k in d:
            d[k] = over.pop(k)
    e.update(over)
    b = K._PROFILE.pack(*[d[k] for k in K.PROFILE_KEYS])
    b += bytes(128 - len(b)) + K._PROFILE3.pack(*[e[k] for k in K.PROFILE3_KEYS])
    return b + bytes(K.PROFILE3_BYTES - len(b))


def family3():
    t = base_tensors()
    for l in range(2):
        t += qpack("model.layers.%d.mlp.switch_mlp.gate_proj" % l, [4, 8, 64], 4, 64, "BF16", layer=l, seed=l)
        t += qpack("model.layers.%d.mlp.switch_mlp.down_proj" % l, [4, 64, 32], 8, 32, "BF16", layer=l, seed=l)
        t += qpack("model.layers.%d.mlp.shared_expert.up_proj" % l, [8, 64], 8, 32, "BF16", layer=l, seed=l)
    return dict(dim=64, heads=4, vocab=320, tensors=t, num_experts=4, top_k=2, expert_dim=8,
                layers=[{"kind": 5, "heads": 4, "num_experts": 4, "top_k": 2, "expert_dim": 8},
                        {"kind": 6, "heads": 4, "num_experts": 4, "top_k": 2, "expert_dim": 8}],
                tokenizer=bpe_small(320), minor=2, profile=family3_profile(), digests=True,
                files=[("config.json", CONFIG)],
                provenance={"license": "Apache-2.0", "name": "conformance-v2-family3"})


def compat3():
    """Spec 4.5: a file of a newer minor (3) that declares compat_minor 2. It carries two sections in slots 11 and 15
    that a 4.2 reader does not know; build_kisi_set puts them in the meta zone, so the meta hash and the root still
    cover them. COMPAT_EXTRA (below) also sets flags and a header byte past 492, which a 4.2 reader ignores here."""
    t = base_tensors() + qpack("L0.ffn_up", [96, 64], 4, 64, "BF16", layer=0)
    return dict(dim=64, heads=4, vocab=320, tensors=t, layers=[{"kind": 2}], tokenizer=bpe_small(320), minor=3,
                compat_minor=2, digests=True,
                extra_sections={11: b"opaque section of a newer minor\0", 15: bytes(range(40))},
                provenance={"license": "Apache-2.0", "name": "conformance-v2-compat3"})


def compat_extra(b, sh):
    """Header fields that belong to the newer minor: flags and one byte past 492. Root recomputed afterwards."""
    struct.pack_into("<I", b, 380, 0x5)
    struct.pack_into("<I", b, 420, 0x9)
    b[1000] = 0x2A
    return True


# ---------------------------------------------------------------- negative vectors
def _sec(b, slot):
    return struct.unpack_from("<QQ", b, 120 + 16 * slot)


def _td(b, i):
    return _sec(b, 0)[0] + 160 * i


def _ext(b, i):
    return _sec(b, 7)[0] + 48 * i


def _u32(off, v, meta=True):
    def f(b, sh):
        struct.pack_into("<I", b, off(b) if callable(off) else off, v)
        return meta
    return f


def _u64(off, v, meta=True):
    def f(b, sh):
        struct.pack_into("<Q", b, off(b) if callable(off) else off, v)
        return meta
    return f


def _bytes(off, data, meta=True):
    def f(b, sh):
        o = off(b) if callable(off) else off
        b[o:o + len(data)] = data
        return meta
    return f


def _xor(off, meta=True):
    def f(b, sh):
        o = off(b) if callable(off) else off
        b[o] ^= 0x01
        return meta
    return f


def _card(b, text):
    o, n = _sec(b, 4)
    raw = bytes(b[o:o + n]).decode()
    new = text(raw).encode()
    assert len(new) <= n, "card replacement longer"
    b[o:o + n] = new + b" " * (n - len(new))


def card_edit(fn):
    def f(b, sh):
        _card(b, fn)
        return True
    return f


def _st(b, fn):
    o, n = _sec(b, 10)
    st = json.loads(bytes(b[o:o + n]))
    fn(st)
    new = json.dumps(st, sort_keys=True, separators=(",", ":")).encode()
    assert len(new) <= n
    b[o:o + n] = new + b" " * (n - len(new))


def st_edit(fn):
    def f(b, sh):
        _st(b, fn)
        return True
    return f


def file_rec(b, k):
    return _sec(b, 8)[0] + 8 + 144 * k


def shard_rec(b, k):
    return _sec(b, 9)[0] + 32 + 160 * k


def drop_shard(k):
    def f(b, sh):
        sh.pop(k)
        return False
    return f


def shard_edit(k, fn):
    def f(b, sh):
        name, buf = sh[k]
        fn(buf)
        return False
    return f


def set_qtensor_cols(b, sh):
    i = 2                                   # first QPACK tensor in plain(): index 2
    struct.pack_into("<Q", b, _td(b, i) + 104 + 8, 48)    # cols 64 -> 48 (not a multiple of the group 64)
    return True


def negatives():
    P, Q, S, H, F, C = plain(), qpack_all(), signed(), sharded(), family3(), compat3()
    q0 = 2                                 # index of the first QPACK tensor in plain()/qpack_all()
    m1_qpack = plain()
    m1_qpack.update(minor=1)
    return [
        # header (minor 2)
        ("H04", P, _u32(12, 3, False), "format_minor 3 (newer than this spec)"),
        ("H07", P, _u32(380, 1, False), "hash flags not zero"),
        ("H07", P, _bytes(1000, b"\x01", False), "reserved header byte past offset 488 not zero"),
        ("H10", P, _u64(120 + 16 * 11, 16384, False), "section slot 11 not zero in a minor 2 file"),
        ("H10", P, _u64(120 + 16 * 7, 0, False), "tensor_ext slot empty (required in minor 2)"),
        # digests and root
        ("D01", P, _u32(376, 2, False), "hash_alg 2"),
        ("D01", P, _bytes(384, b"\x01", False), "root set while hash_alg is 0"),
        ("D01", Q, _bytes(lambda b: _ext(b, 1) + 16, bytes(32)), "hash_alg 1 but one tensor has no SHA-256"),
        ("D01", Q, lambda b, sh: (struct.pack_into("<I", b, 376, 0), b.__setitem__(slice(384, 416), bytes(32)), False)[2],
         "hash_alg 0 but tensors carry SHA-256 digests"),
        ("D02", Q, _xor(400, False), "root hash flipped"),
        ("D02", Q, _u32(52, 3, False), "header changed after the root was computed (modal_mask)"),
        ("D03", Q, _xor(lambda b: len(b) - 1, False), "one weight byte flipped (verify mode)"),
        # signature
        ("G01", S, _u32(416, 2, False), "sig_alg 2"),
        ("G01", Q, lambda b, sh: (struct.pack_into("<I", b, 416, 1), b.__setitem__(slice(424, 488), bytes(range(64))), False)[2],
         "sig_alg 1 but the provenance card has no signing key"),
        ("G01", P, _bytes(424, b"\x01", False), "signature bytes while sig_alg is 0"),
        ("G01", P, _u32(416, 1, False), "sig_alg 1 without hash_alg 1"),
        ("G02", S, _xor(440, False), "signature flipped"),
        ("G02", S, card_edit(lambda c: c.replace('"public_key":"', '"public_key":"').replace(
            json.loads(c)["signing"]["public_key"], K._ed.public_key(OTHER_KEY).hex())),
         "card names another public key (file signed by the test key)"),
        # tensor_ext and QPACK
        ("X01", P, lambda b, sh: (struct.pack_into("<Q", b, 120 + 16 * 7 + 8, _sec(b, 7)[1] - 48), True)[1],
         "tensor_ext shorter than n_tensors * 48"),
        ("T04", m1_qpack, None, "QPACK dtype in a minor 1 file"),
        ("Q01", P, _bytes(lambda b: _ext(b, q0) + 5, b"\x07"), "qbits 7"),
        ("Q01", P, _bytes(lambda b: _ext(b, q0) + 6, struct.pack("<H", 16)), "qgroup 16"),
        ("Q01", P, _bytes(lambda b: _ext(b, q0) + 4, b"\x02"), "qmode 2 (mxfp4, reserved)"),
        ("Q02", P, set_qtensor_cols, "QPACK columns not a multiple of the group"),
        ("Q02", P, lambda b, sh: (struct.pack_into("<Q", b, _td(b, q0) + 144, struct.unpack_from("<Q", b, _td(b, q0) + 144)[0] - 32), True)[1],
         "QPACK bytes do not match shape and bits"),
        ("Q03", P, _u32(lambda b: _ext(b, q0) + 8, 99), "scales index past n_tensors"),
        ("Q03", P, _u32(lambda b: _ext(b, q0) + 8, 0), "scales point at the embedding (wrong shape)"),
        ("Q03", P, _u32(lambda b: _ext(b, q0) + 12, q0 + 1), "scales and biases are the same tensor"),
        ("Q04", P, _bytes(lambda b: _ext(b, 0) + 4, b"\x01\x04\x40\x00"), "quantisation fields on a BF16 tensor"),
        # shards
        ("F01", H, _bytes(lambda b: shard_rec(b, 0), b"sub/x.kisi4s\0"), "shard name with a slash"),
        ("F01", H, _u32(lambda b: _sec(b, 9)[0], 9), "shard count disagrees with the section size"),
        ("F02", H, drop_shard(1), "second shard file missing"),
        ("F02", H, shard_edit(0, lambda s: s.__setitem__(48, s[48] ^ 1)), "shard header changed (set_id)"),
        ("F02", H, shard_edit(1, lambda s: s.__delitem__(slice(-64, None))), "shard truncated"),
        ("F03", H, _u32(lambda b: _ext(b, 2), 99), "tensor in shard 99"),
        ("F03", H, _u64(lambda b: _td(b, 2) + 136, 1 << 30), "tensor offset past the end of its shard"),
        # embedded files
        ("C01", S, _bytes(lambda b: file_rec(b, 0), b"../config.json\0"), "file name escapes with .."),
        ("C01", S, _u64(lambda b: file_rec(b, 1) + 104, 1 << 20), "file runs past the section"),
        ("C02", S, lambda b, sh: (b.__setitem__(_sec(b, 8)[0] + struct.unpack_from("<Q", b, file_rec(b, 0) + 96)[0],
                                                b[_sec(b, 8)[0] + struct.unpack_from("<Q", b, file_rec(b, 0) + 96)[0]] ^ 1), True)[1],
         "config.json changed after its SHA-256 was taken"),
        ("C03", S, lambda b, sh: (_fix_file(b, 0, b"[1,2,3]"), True)[1], "config.json is a JSON array"),
        # self-test
        ("V01", S, st_edit(lambda st: st.update(version=2)), "selftest version 2"),
        ("V01", S, st_edit(lambda st: st["generate"][0].pop("atol")), "generate case without atol"),
        ("V02", S, st_edit(lambda st: st["generate"][0].update(greedy_ids=[99, 2])), "greedy token not first in its top list"),
        ("V02", S, st_edit(lambda st: st["tokenize"][0].update(ids=[320])), "token id >= vocab"),
        # provenance, tokenizer, profile
        ("P02", P, card_edit(lambda c: c.replace('"license"', '"lisensi"')), "card without license"),
        ("P02", S, card_edit(lambda c: c.replace('"ed25519"', '"rsa2048"')), "signing alg not ed25519"),
        ("K02", P, _u32(lambda b: _sec(b, 2)[0] + 4, 321), "tokenizer n_entries > vocab"),
        ("R02", F, lambda b, sh: (struct.pack_into("<Q", b, 120 + 16 * 6 + 8, 256), True)[1], "family 3 profile of 256 bytes"),
        ("R04", F, _u32(lambda b: _sec(b, 6)[0] + 128 + 4, 3), "family 3 top_k differs from the header"),
        ("R04", F, _bytes(lambda b: _sec(b, 6)[0] + 128 + 80 + 31, b"\x80"), "PLE layer bit past n_layers"),
        # forward compatibility (spec 4.5); kept last so that earlier vector ids stay the same
        ("H04", C, _u32(488, 0, False), "format_minor 3 with compat_minor 0"),
        ("H04", C, _u32(488, 3, False), "format_minor 3 with compat_minor 3 (needs a minor-3 reader)"),
        ("H04", C, _u32(488, 1, False), "format_minor 3 with compat_minor 1 (minor 1 has no compat rule)"),
        ("H07", P, _u32(488, 2, False), "compat_minor 2 in a minor 2 file"),
        ("T04", C, _u32(lambda b: _td(b, 0) + 96, 9), "compat file uses dtype code 9, unknown to minor 2"),
        ("H11", C, _xor(lambda b: _sec(b, 11)[0] + 3, False), "ignored slot-11 section changed: meta hash still checked"),
        ("D02", C, _bytes(2000, b"\x01", False), "ignored header byte changed after the root was computed"),
    ]


def _fix_file(b, k, new):
    """Replace embedded file k with `new` (not longer than the original), keeping its SHA-256 consistent."""
    o = _sec(b, 8)[0]
    rec = file_rec(b, k)
    off, n = struct.unpack_from("<QQ", b, rec + 96)
    assert len(new) <= n
    b[o + off:o + off + n] = new + b" " * (n - len(new))
    b[rec + 112:rec + 144] = hashlib.sha256(bytes(b[o + off:o + off + n])).digest()


VALID = [
    ("v2_plain", plain, "minor 2, nothing optional: QPACK 4-bit g64 with BF16 scales, tokenizer with fewer entries than vocab rows"),
    ("v2_qpack_all", qpack_all, "QPACK 2/3/4/5/6/8 bits x groups 32/64/128 x F16/BF16/F32 scales, rank-3 experts, SHA-256 digests"),
    ("v2_signed", signed, "digests, root, Ed25519 signature (public test key), embedded files, self-test vectors"),
    ("v2_sharded", sharded, "all tensors in 3 shard files, digests"),
    ("v2_family3", family3, "profile family 3 (Qwen MoE hybrid, provisional), MoE layers, switch_mlp experts"),
    ("v2_compat3", compat3, "format_minor 3 with compat_minor 2: sections in slots 11 and 15, flags, pad and a header "
     "byte past 492 set; a 4.2 reader opens it as minor 2 and ignores them (spec 4.5)", compat_extra),
]
