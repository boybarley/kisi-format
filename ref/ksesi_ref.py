#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh
"""KSESI003 reference reader, writer and converter (KISI session format, spec KSESI-003.md).

Python standard library only. Session files are UNTRUSTED: every rule is checked before a byte is used.

CLI:
    ksesi_ref.py check  SESSION [--model MODEL.kisi4] [--verify]   exit 0 valid, 1 rejected ("RULE: message")
    ksesi_ref.py dump   SESSION                                    JSON summary
    ksesi_ref.py from-kq KQSESI01_FILE MODEL.kisi4 OUT.ksesi       convert the Qwen engine's session file
    ksesi_ref.py to-kq   SESSION MODEL.kisi4 OUT.kqsesi --sidik HEX  convert back (sidik = engine model fingerprint)
"""
import hashlib
import json
import math
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kisi_ref  # noqa: E402

MAGIC = b"KSESI003"
VERSION = 1
ALIGN = 16384
HDR = struct.Struct("<8sIIIIQQQQQQQQ32s32sQ")      # 160 bytes used of 16384
BLK = struct.Struct("<4I4IQQ16s")                   # 64 bytes
KINDS = {1: "delta_state", 2: "conv_state", 3: "attn_k", 4: "attn_v",
         5: "index_keys", 6: "index_tail", 7: "ple_conv"}          # 5-7 provisional (profile family 3)
DTYPES = {0: ("F32", 4, "f"), 1: ("F16", 2, "e"), 2: ("BF16", 2, None), 16: ("F64", 8, "d")}
MAX_POS = 1 << 24
MAX_BLOCKS = 4096


class Rejected(ValueError):
    def __init__(self, rule, msg):
        super().__init__("%s: %s" % (rule, msg))
        self.rule = rule


def _need(c, rule, msg):
    if not c:
        raise Rejected(rule, msg)


def _align(x, a):
    return (x + a - 1) // a * a


def content_sha256(buf):
    h = hashlib.sha256()
    hdr = bytearray(buf[:ALIGN])
    hdr[120:152] = bytes(32)
    h.update(hdr)
    h.update(buf[ALIGN:])
    return h.digest()


def model_shapes(model):
    """Expected blocks per layer for a profile family 1/2 model: {layer: {kind: (dtype-free shape)}}."""
    p = model.profile
    _need(p is not None and p.get("family") in ("qwen35", "qwen3"), "E09", "model profile family not supported here")
    c = 2 * p["nk"] * p["dk"] + p["nv"] * p["dv"]
    out = []
    for i, L in enumerate(model.layers):
        if L["kind"] == "qdelta":
            out.append({1: [p["nv"], p["dk"], p["dv"]], 2: [c, p["conv_k"] - 1]})
        elif L["kind"] == "qattn":
            out.append({3: ["n", p["kv_heads"], p["head_dim"]], 4: ["n", p["kv_heads"], p["head_dim"]]})
        else:
            out.append({})
    return out


def model_binding(model):
    return model.meta_hash64, (model.root if getattr(model, "hash_alg", 0) == 1 else bytes(32))


class Session:
    def __init__(self, buf, model=None, verify=False):
        self.buf = buf = bytes(buf)
        _need(len(buf) >= ALIGN, "E01", "file smaller than the 16384-byte header")
        (mg, ver, flags, nb, nl, pos, nids, ids_off, tab_off, tab_bytes, data_off, fsize, mh64, root, sha,
         cap) = HDR.unpack_from(buf, 0)
        _need(mg == MAGIC and ver == VERSION, "E01", "not a KSESI003 version 1 file")
        _need(flags == 0 and not any(buf[HDR.size:ALIGN]), "E02", "header flags or reserved bytes not zero")
        _need(fsize == len(buf), "E03", "file_size %d, actual %d" % (fsize, len(buf)))
        _need(1 <= nl <= 256 and 1 <= nb <= MAX_BLOCKS and pos <= MAX_POS and nids == pos, "E04",
              "header counts out of range (n_ids must equal pos)")
        _need(ids_off == ALIGN and tab_off == _align(ids_off + 4 * nids, 8) and tab_bytes == 64 * nb and
              data_off % ALIGN == 0 and data_off >= tab_off + tab_bytes and data_off <= fsize, "E04",
              "ids, block table or data zone misplaced")
        self.pos, self.n_layers, self.meta_hash64, self.root, self.cap_hint = pos, nl, mh64, root, cap
        _need(content_sha256(buf) == sha, "E05", "content SHA-256 mismatch")
        self.ids = list(struct.unpack_from("<%dI" % nids, buf, ids_off))
        self.blocks = []
        seen = set()
        ranges = []
        for k in range(nb):
            layer, kind, dt, ndim, s0, s1, s2, s3, off, nbytes, resv = BLK.unpack_from(buf, tab_off + 64 * k)
            shape = [s0, s1, s2, s3]
            _need(layer < nl and kind in KINDS and dt in DTYPES and 1 <= ndim <= 4 and not any(resv) and
                  not any(shape[ndim:]) and all(shape[:ndim]), "E06", "block %d: fields invalid" % k)
            _need((layer, kind) not in seen, "E06", "block %d: duplicate (layer, kind)" % k)
            seen.add((layer, kind))
            n = 1
            for d in shape[:ndim]:
                n *= d
            _need(nbytes == n * DTYPES[dt][1] and off % ALIGN == 0 and off >= data_off and off + nbytes <= fsize,
                  "E07", "block %d: size or offset invalid" % k)
            if kind in (3, 4):
                _need(shape[0] == pos, "E07", "block %d: KV rows %d != pos %d" % (k, shape[0], pos))
            ranges.append((off, off + nbytes))
            self.blocks.append({"layer": layer, "kind": KINDS[kind], "kind_id": kind, "dtype": DTYPES[dt][0],
                                "dtype_id": dt, "shape": shape[:ndim], "offset": off, "bytes": nbytes})
        ranges.sort()
        _need(all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:])), "E07", "blocks overlap")
        if model is not None:
            self.check_model(model)
        if verify:
            self.verify_values()

    def check_model(self, model):
        mh, root = model_binding(model)
        _need(self.meta_hash64 == mh and self.root == root, "E08", "session belongs to another model")
        _need(self.n_layers == model.n_layers and all(i < model.vocab for i in self.ids), "E08",
              "layer count or token ids do not fit the model")
        want = model_shapes(model)
        have = {(b["layer"], b["kind_id"]): b for b in self.blocks}
        for li, kinds in enumerate(want):
            for kind, shp in kinds.items():
                b = have.pop((li, kind), None)
                if kind in (3, 4) and self.pos == 0:
                    continue
                _need(b is not None, "E09", "layer %d: block %s missing" % (li, KINDS[kind]))
                shp = [self.pos if d == "n" else d for d in shp]
                _need(b["shape"] == shp, "E09", "layer %d %s: shape %s, model needs %s" % (li, KINDS[kind], b["shape"], shp))
                _need(kind not in (1, 2) or b["dtype"] in ("F32", "F64"), "E09",
                      "layer %d: recurrent state must be F32 or F64" % li)
        _need(not have, "E09", "blocks for layers or kinds the model does not have: %s" % sorted(have))

    def values(self, b):
        name, size, code = DTYPES[b["dtype_id"]]
        raw = self.buf[b["offset"]:b["offset"] + b["bytes"]]
        n = b["bytes"] // size
        if name == "BF16":
            return [struct.unpack("<f", struct.pack("<I", x << 16))[0] for x in struct.unpack("<%dH" % n, raw)]
        return list(struct.unpack("<%d%s" % (n, code), raw))

    def verify_values(self):
        for b in self.blocks:
            _need(all(math.isfinite(x) for x in self.values(b)), "E10",
                  "layer %d %s holds NaN or infinity" % (b["layer"], b["kind"]))

    def block_bytes(self, layer, kind_id):
        for b in self.blocks:
            if b["layer"] == layer and b["kind_id"] == kind_id:
                return self.buf[b["offset"]:b["offset"] + b["bytes"]]
        return None

    def dump(self):
        return {"pos": self.pos, "n_layers": self.n_layers, "meta_hash64": "%016x" % self.meta_hash64,
                "root": self.root.hex(), "kv_capacity_hint": self.cap_hint, "ids_head": self.ids[:16],
                "blocks": [{k: v for k, v in b.items() if k not in ("kind_id", "dtype_id")} for b in self.blocks]}


def write_session(ids, blocks, n_layers, meta_hash64, root, cap_hint=0):
    """blocks: list of (layer, kind_id, dtype_id, shape, raw bytes). Returns the file bytes."""
    nb = len(blocks)
    tab_off = _align(ALIGN + 4 * len(ids), 8)
    data_off = _align(tab_off + 64 * nb, ALIGN)
    table, data, off = bytearray(), bytearray(), data_off
    for layer, kind, dt, shape, raw in blocks:
        sh = list(shape) + [0] * (4 - len(shape))
        table += BLK.pack(layer, kind, dt, len(shape), *sh, off, len(raw), bytes(16))
        pad = _align(len(raw), ALIGN) - len(raw)
        data += raw + bytes(pad)
        off += len(raw) + pad
    size = data_off + len(data)
    buf = bytearray(size)
    buf[ALIGN:ALIGN + 4 * len(ids)] = struct.pack("<%dI" % len(ids), *ids)
    buf[tab_off:tab_off + len(table)] = table
    buf[data_off:] = data
    HDR.pack_into(buf, 0, MAGIC, VERSION, 0, nb, n_layers, len(ids), len(ids), ALIGN, tab_off, 64 * nb, data_off,
                  size, meta_hash64, root, bytes(32), cap_hint)
    buf[120:152] = content_sha256(buf)
    return bytes(buf)


def write_atomic(path, data):
    tmp = "%s.tmp%d" % (path, os.getpid())
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ---------------- KQSESI01 (kisi_qwen35.c) ----------------
KQ_HDR = struct.Struct("<8sIIQQQQ")
M64 = (1 << 64) - 1


def _campur(h, b):
    """The engine's non-cryptographic checksum (kisi_qwen35.c, campur)."""
    n8 = len(b) // 8 * 8
    for (x,) in struct.iter_unpack("<Q", b[:n8]):
        h = ((h ^ x) * 0x9E3779B97F4A7C15) & M64
        h ^= h >> 31
    for c in b[n8:]:
        h = ((h ^ c) * 0x100000001B3) & M64
    return h


def from_kq(kq, model):
    mg, ver, uk, sidik, pos, nids, cs = KQ_HDR.unpack_from(kq, 0)
    _need(mg == b"KQSESI01" and ver == 1 and uk in (4, 8) and pos == nids, "E01", "not a valid KQSESI01 file")
    dt = 0 if uk == 4 else 16
    want = model_shapes(model)
    p = KQ_HDR.size
    h = 0xC0FFEE
    ids_raw = kq[p:p + 4 * nids]
    h = _campur(h, ids_raw)
    p += 4 * nids
    blocks = []
    for li, kinds in enumerate(want):
        order = [2, 1] if 1 in kinds else ([3, 4] if pos else [])
        for kind in order:
            shp = [pos if d == "n" else d for d in kinds[kind]]
            n = uk
            for d in shp:
                n *= d
            raw = kq[p:p + n]
            _need(len(raw) == n, "E07", "KQSESI01 truncated")
            h = _campur(h, raw)
            p += n
            blocks.append((li, kind, dt, shp, raw))
    _need(p == len(kq) and h == cs, "E05", "KQSESI01 checksum mismatch or trailing bytes")
    ids = list(struct.unpack("<%dI" % nids, ids_raw))
    blocks.sort(key=lambda b: (b[0], b[1]))
    mh, root = model_binding(model)
    return write_session(ids, blocks, model.n_layers, mh, root), sidik


def to_kq(sess, model, sidik):
    sess.check_model(model)
    dts = {b["dtype_id"] for b in sess.blocks}
    _need(len(dts) <= 1 and dts <= {0, 16}, "E09", "KQSESI01 needs one working type, F32 or F64, for every block")
    uk = 8 if dts == {16} else 4
    # The engine mixes each write (ids, then every block) separately; a chunk's tail bytes are mixed bytewise.
    chunks = [struct.pack("<%dI" % len(sess.ids), *sess.ids)]
    for li, kinds in enumerate(model_shapes(model)):
        order = [2, 1] if 1 in kinds else ([3, 4] if sess.pos else [])
        for kind in order:
            chunks.append(sess.block_bytes(li, kind))
    cs = 0xC0FFEE
    for c in chunks:
        cs = _campur(cs, c)
    body = b"".join(chunks)
    return KQ_HDR.pack(b"KQSESI01", 1, uk, sidik, sess.pos, sess.pos, cs) + bytes(body)


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    cmd = argv[0]
    try:
        if cmd in ("check", "dump"):
            model = None
            if "--model" in argv:
                model = kisi_ref.Kisi(argv[argv.index("--model") + 1])
            with open(argv[1], "rb") as f:
                s = Session(f.read(), model, verify="--verify" in argv)
            if cmd == "dump":
                print(json.dumps(s.dump(), indent=1))
            return 0
        if cmd == "from-kq":
            model = kisi_ref.Kisi(argv[2])
            with open(argv[1], "rb") as f:
                out, sidik = from_kq(f.read(), model)
            write_atomic(argv[3], out)
            print("OK %s (%d bytes, engine sidik %016x)" % (argv[3], len(out), sidik))
            return 0
        if cmd == "to-kq":
            model = kisi_ref.Kisi(argv[2])
            with open(argv[1], "rb") as f:
                s = Session(f.read(), model)
            sidik = int(argv[argv.index("--sidik") + 1], 16)
            write_atomic(argv[3], to_kq(s, model, sidik))
            print("OK %s" % argv[3])
            return 0
    except (Rejected, kisi_ref.Rejected) as e:
        print(str(e), file=sys.stderr)
        return 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
