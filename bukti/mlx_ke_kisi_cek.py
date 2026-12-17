# SPDX-License-Identifier: Apache-2.0
"""Bukti T1: bobot MLX (mx.quantize) disimpan ke KISI QPACK tanpa diubah, lalu nilainya dibandingkan.

Untuk setiap bit 2/3/4/5/6/8 x grup 32/64/128 x dtype bobot bf16/f16/f32:
  A  byte w_q, scales, biases di KISI == byte array MLX (sha256 sama)
  B  nilai KISI (spek 5.6: fl32(s*q+b), satu pembulatan) == mx.dequantize dengan scales/biases float32
  B' selisih terhadap mx.dequantize di dtype asli (hasil dibulatkan ke bf16/f16) dicatat, bukan syarat.
Spek 5.6: nilai = fl32(fl32(s*q) + b), dua operasi f32 tanpa fusi, sama dengan MLX.
Pemakaian: python -I mlx_ke_kisi_cek.py REF_DIR OUT_DIR
"""
import hashlib
import sys

import mlx.core as mx
import numpy as np

sys.path.insert(0, sys.argv[1])
import kisi_ref as K  # noqa: E402

out = sys.argv[2]
mx.random.seed(7)
DT = {"bfloat16": (mx.bfloat16, "BF16"), "float16": (mx.float16, "F16"), "float32": (mx.float32, "F32")}
ok_a = ok_b = total = 0
beda_asli = []
gagal_b = []
for dname, (mdt, kdt) in DT.items():
    for bits in (2, 3, 4, 5, 6, 8):
        for grp in (32, 64, 128):
            w = (mx.random.normal((48, 256)) * 0.05).astype(mdt)
            wq, s, b = mx.quantize(w, group_size=grp, bits=bits)
            mx.eval(wq, s, b)
            wq_b = np.array(wq).astype("<u4").tobytes()
            raw16 = lambda a: np.array(a.astype(mx.float32)).astype("<f4").tobytes() if mdt == mx.float32 else \
                np.array(a.view(mx.uint16)).astype("<u2").tobytes()
            s_b, b_b = raw16(s), raw16(b)
            t = [("w", "QPACK", [48, 256], wq_b, -1, {"bits": bits, "group": grp, "scales": "w.scales", "biases": "w.biases"}),
                 ("w.scales", kdt, [48, 256 // grp], s_b, -1), ("w.biases", kdt, [48, 256 // grp], b_b, -1)]
            path = "%s/m_%s_%d_%d.kisi4" % (out, dname, bits, grp)
            K.write_kisi(path, dim=64, heads=4, vocab=1, tensors=t, layers=[{"kind": 2}], minor=2, digests=True,
                         provenance={"license": "Apache-2.0"})
            k = K.Kisi(path)
            k.verify_payload()
            a = all(hashlib.sha256(bytes(k.raw(n))).digest() == hashlib.sha256(x).digest()
                    for n, x in (("w", wq_b), ("w.scales", s_b), ("w.biases", b_b)))
            v = k.values("w")
            ref = np.array(mx.dequantize(wq, s.astype(mx.float32), b.astype(mx.float32), group_size=grp, bits=bits)).reshape(-1)
            asli = np.array(mx.dequantize(wq, s, b, group_size=grp, bits=bits).astype(mx.float32)).reshape(-1)
            bb = np.array_equal(v.view(np.uint32), ref.astype(np.float32).view(np.uint32))
            total += 1
            ok_a += a
            ok_b += bb
            if not bb:
                # skala float32: s*q tidak eksak di f32. MLX membulatkan dua kali: fl32(fl32(s*q) + b).
                qi = K.qpack_unpack(wq_b, 48, 256, bits).astype(np.float32)
                sr = np.repeat(np.frombuffer(s_b, "<f4").reshape(48, -1), grp, axis=1)
                br = np.repeat(np.frombuffer(b_b, "<f4").reshape(48, -1), grp, axis=1)
                dua = ((sr * qi).astype(np.float32) + br).astype(np.float32).reshape(-1)
                sama_dua = np.array_equal(dua.view(np.uint32), ref.astype(np.float32).view(np.uint32))
                nb = int(np.sum(v.view(np.uint32) != ref.astype(np.float32).view(np.uint32)))
                ulp_sq = np.spacing(np.abs((sr * qi).reshape(-1))).astype(np.float64)
                rel = float(np.max(np.abs(v.astype(np.float64) - ref.astype(np.float64)) / np.maximum(ulp_sq, 1e-45)))
                gagal_b.append("%s b%d g%d: %d/%d elemen beda, maks %.2f ulp(s*q); MLX == fl32(fl32(s*q)+b): %s"
                               % (dname, bits, grp, nb, v.size, rel, "ya" if sama_dua else "TIDAK"))
            n_beda = int(np.sum(v.view(np.uint32) != asli.astype(np.float32).view(np.uint32)))
            if n_beda:
                beda_asli.append("%s b%d g%d: %d/%d elemen" % (dname, bits, grp, n_beda, v.size))
            k.close()
print("A byte sama           : %d/%d" % (ok_a, total))
print("B nilai == dequant f32 : %d/%d" % (ok_b, total))
for x in gagal_b:
    print("   B gagal:", x)
print("B' (info, bukan syarat) mx.dequantize di dtype asli membulatkan hasil ke bf16/f16, jadi beda di", len(beda_asli), "kombinasi:")
for x in beda_asli:
    print("   ", x)
print("SEMUA COCOK" if ok_a == ok_b == total else "ADA YANG TIDAK COCOK")
