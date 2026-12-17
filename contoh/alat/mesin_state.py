#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh
"""Engine acuan Level 3 untuk state tertanam KISI 4.3 (bagian 6): alat/ref_qwen35.py ditambah state.

Dipakai oleh alat/hitung_ulang.py untuk menghitung ulang state dan logit acuan contoh/ dari nol. Isinya:

- model_dari_kisi(berkas, dtype, cache): model acuan dari SATU berkas KISI. Konfigurasi dibangun dari PROFIL
  (versi 1 atau 2) dan seksi layers saja, bukan dari config.json tertanam: RoPE YaRN, faktor, beta, attn_factor dan
  truncate diambil dari blok profil versi 2. Dengan begitu acuan membuktikan bahwa profil cukup untuk menghitung
  model (inti minor 3). Nilai tensor menurut spek 5.6 (ref/kisi_ref.py), norm 1 + w dikembalikan seperti
  alat/buat_emas_kisi.py.
- cache: presisi simpan state per bagian, mis. {"konv": "BF16", "k": "F16", "v": "F16"}. Setelah setiap token
  engine membulatkan jendela konvolusi dan baris k/v yang baru ke dtype itu (seperti engine yang menyimpan
  buffer konv dan KV dalam presisi setengah); memori DeltaNet tetap dtype hitung (delta wajib F32, spek 6).
- ekspor_state / impor_state: tata letak KISI 4.3 bagian 6 (= KSESI-003 bagian 3): delta [nv, dk, dv],
  konv [C, conv_k - 1] (kolom terakhir = masukan terbaru), k/v [t - 1, kv_heads, head_dim] (k sesudah norm dan RoPE).
- top8, cek_kelas1, cek_kelas3: perbandingan cek menurut spek 6 (kelas 3: 5 % dan 1 % dari rentang R engine).
"""
import json
import os
import struct
import sys
import tempfile

import numpy as np

AKAR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # akar repo
sys.path.insert(0, os.path.join(AKAR, "ref"))
sys.path.insert(0, os.path.join(AKAR, "konverter"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # contoh/alat
import kisi_ref  # noqa: E402
from buat_emas_kisi import NORM_1W, nama_hf, tulis_st  # noqa: E402
from ref_qwen35 import Qwen35Ref  # noqa: E402


# ----------------------------------------------------------------------------- dtype simpan

def bulat(x, dt):
    """Bulatkan array float ke dtype simpan dt (F32, F16, BF16), kembali sebagai float64/float32 asal."""
    asal = x.dtype
    if dt == "F32":
        return x.astype(np.float32).astype(asal)
    if dt == "F16":
        return x.astype(np.float16).astype(asal)
    if dt == "BF16":
        return bf16_dari_u16(bf16_ke_u16(x)).astype(asal)
    raise ValueError("dtype simpan %s" % dt)


def bf16_ke_u16(x):
    """float -> bit BF16, pembulatan ke genap terdekat (dari float32)."""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return u.astype(np.uint16)


def bf16_dari_u16(u):
    return (np.asarray(u, np.uint16).astype(np.uint32) << 16).view(np.float32)


def ke_byte(x, dt):
    if dt == "F32":
        return np.ascontiguousarray(x, "<f4").tobytes()
    if dt == "F16":
        return np.ascontiguousarray(x, "<f2").tobytes()
    if dt == "BF16":
        return bf16_ke_u16(x).astype("<u2").tobytes()
    if dt == "I32":
        return np.ascontiguousarray(x, "<i4").tobytes()
    raise ValueError(dt)


def dari_byte(b, dt, bentuk):
    if dt == "F32":
        a = np.frombuffer(b, "<f4")
    elif dt == "F16":
        a = np.frombuffer(b, "<f2")
    elif dt == "BF16":
        a = bf16_dari_u16(np.frombuffer(b, "<u2"))
    elif dt == "I32":
        a = np.frombuffer(b, "<i4")
    else:
        raise ValueError(dt)
    return a.reshape(bentuk)


# ----------------------------------------------------------------------------- model dari berkas KISI

def config_dari_profil(k):
    """config.json gaya HF yang dibangun hanya dari profil dan seksi layers (bukan dari config.json tertanam)."""
    p = k.profile
    if p is None or p["family"] != "qwen35":
        raise SystemExit("hanya profil keluarga 1 (Qwen3.5) yang didukung engine acuan ini")
    jenis = []
    for l in k.layers:
        if l["kind"] in ("delta", "qdelta"):
            jenis.append("linear_attention")
        elif l["kind"] in ("attention", "qattn"):
            jenis.append("full_attention")
        else:
            raise SystemExit("jenis lapis %s tidak didukung" % l["kind"])
    rp = {"rope_theta": p["rope_theta"], "partial_rotary_factor": p["rot_dim"] / p["head_dim"], "rope_type": "default"}
    if p.get("version") == 2:
        if p["rope_type"] == "linear":
            rp.update(rope_type="linear", factor=p["rope_factor"])
        elif p["rope_type"] == "yarn":
            rp.update(rope_type="yarn", factor=p["rope_factor"], beta_fast=p["yarn_beta_fast"],
                      beta_slow=p["yarn_beta_slow"], attention_factor=p["yarn_attn_factor"],
                      original_max_position_embeddings=p["rope_orig_ctx"], truncate=bool(p["yarn_truncate"]))
    c = {"hidden_size": p["dim"], "num_hidden_layers": p["n_layers"], "intermediate_size": p["ffn"],
         "vocab_size": p["vocab"], "num_attention_heads": p["heads"], "num_key_value_heads": p["kv_heads"],
         "head_dim": p["head_dim"], "rms_norm_eps": p["eps"], "rope_parameters": rp,
         "linear_num_key_heads": p["nk"], "linear_num_value_heads": p["nv"], "linear_key_head_dim": p["dk"],
         "linear_value_head_dim": p["dv"], "linear_conv_kernel_dim": p["conv_k"], "layer_types": jenis,
         "tie_word_embeddings": bool(p["tie"]), "hidden_act": "silu", "max_position_embeddings": p["max_context"]}
    if p["eps_l2"] != 1e-6 or not p["angle_f32"]:
        raise SystemExit("engine acuan ini hanya untuk eps_l2 1e-6 dan sudut RoPE float32")
    return c


class ModelState(Qwen35Ref):
    """Qwen35Ref dengan presisi simpan state (cache) serta ekspor/impor state KISI 4.3."""

    def __init__(self, folder, dtype, cache=None):
        super().__init__(folder, dtype)
        self.cache = dict(cache or {})
        for kunci in self.cache:
            if kunci not in ("konv", "k", "v"):
                raise ValueError("cache hanya untuk konv, k, v (delta wajib F32)")

    def langkah(self, tok, st, tahap=None):
        z = super().langkah(tok, st, tahap)
        c = self.cache
        for i, j in enumerate(self.c.jenis):
            if j == "linear_attention":
                if "konv" in c:
                    st["conv"][i] = bulat(st["conv"][i], c["konv"])
            else:
                if "k" in c:
                    st["K"][i][-1] = bulat(st["K"][i][-1], c["k"])
                if "v" in c:
                    st["Vc"][i][-1] = bulat(st["Vc"][i][-1], c["v"])
        return z

    def prefill(self, ids, st=None):
        st = st if st is not None else self.sesi_baru()
        return np.stack([self.langkah(int(t), st) for t in ids], 0), st

    # -- state KISI 4.3 bagian 6
    def ekspor_state(self, st, dtypes):
        """dict bagian -> (dtype, bentuk, array) untuk state sesudah st["pos"] token. dtypes: konv, k, v."""
        out = {}
        for i, j in enumerate(self.c.jenis):
            if j == "linear_attention":
                out["delta.L%d" % i] = ("F32", list(st["S"][i].shape), st["S"][i])
                out["konv.L%d" % i] = (dtypes["konv"], list(st["conv"][i].shape), st["conv"][i])
            else:
                for nm, src in (("k", st["K"][i]), ("v", st["Vc"][i])):
                    a = np.stack(src, 0)
                    out["%s.L%d" % (nm, i)] = (dtypes[nm], list(a.shape), a)
        return out

    def impor_state(self, parts, pos):
        """parts: dict bagian -> array (nilai dari berkas). Mengembalikan st engine ini."""
        st = self.sesi_baru()
        st["pos"] = int(pos)
        for i, j in enumerate(self.c.jenis):
            if j == "linear_attention":
                st["S"][i] = np.array(parts["delta.L%d" % i], self.dt)
                st["conv"][i] = np.array(parts["konv.L%d" % i], self.dt)
            else:
                K = np.array(parts["k.L%d" % i], self.dt)
                Vv = np.array(parts["v.L%d" % i], self.dt)
                st["K"][i] = [K[r] for r in range(K.shape[0])]
                st["Vc"][i] = [Vv[r] for r in range(Vv.shape[0])]
        return st


def folder_dari_kisi(berkas, tmp):
    """Tulis model.safetensors (float32, nama HF) dan config.json dari profil ke tmp. Mengembalikan Kisi."""
    k = kisi_ref.Kisi(berkas, reader_minor=3)
    npo = int(k.profile.get("norm_plus_one", 1))
    tens = {}
    for n, t in k.tensors.items():
        hf = nama_hf(n)
        if hf is None:
            continue
        bentuk = list(t["shape"])
        v = np.asarray(k.values(n), np.float32).reshape(bentuk)
        if npo == 0 and (n == "norm_akhir" or n.split(".", 1)[-1] in NORM_1W):
            v = v - np.float32(1.0)
        if n.endswith(".konv"):
            v = v.reshape(bentuk[0], 1, bentuk[1])
            bentuk = [bentuk[0], 1, bentuk[1]]
        tens[hf] = (bentuk, v)
    tulis_st(os.path.join(tmp, "model.safetensors"), tens)
    with open(os.path.join(tmp, "config.json"), "w") as f:
        json.dump(config_dari_profil(k), f)
    return k


def model_dari_kisi(berkas, dtype=np.float64, cache=None):
    with tempfile.TemporaryDirectory() as tmp:
        k = folder_dari_kisi(berkas, tmp)
        k.close()
        return ModelState(tmp, dtype, cache)


def baca_state(berkas, nama):
    """State <nama> dari berkas: (ids, pos, parts {bagian: array}, cek_ids, cek (float32), dtypes, status)."""
    k = kisi_ref.Kisi(berkas, reader_minor=3)
    status = k.states().get(nama)
    pre = "state.%s." % nama
    parts, dts = {}, {}
    for n, t in k.tensors.items():
        if n.startswith(pre):
            b = n[len(pre):]
            parts[b] = dari_byte(bytes(k.raw(n)), t["dtype"], t["shape"])
            dts[b] = t["dtype"]
    kartu = (k.provenance.get("state") or {}).get(nama)
    k.close()
    ids = [int(x) for x in parts.pop("ids")]
    pos = int(parts.pop("pos")[0])
    cek_ids = [int(x) for x in parts.pop("cek_ids")]
    cek = np.array(parts.pop("cek"), np.float32)
    for b in ("ids", "pos", "cek_ids", "cek"):
        dts.pop(b, None)
    return {"ids": ids, "pos": pos, "parts": parts, "cek_ids": cek_ids, "cek": cek, "dtypes": dts,
            "status": status, "kartu": kartu}


# ----------------------------------------------------------------------------- cek (spek 4.3 bagian 6)

def top8(z):
    """8 id teratas, urut logit turun; seri: id kecil dulu."""
    z = np.asarray(z, np.float64)
    return [int(i) for i in np.lexsort((np.arange(len(z)), -z))[:8]]


def buat_cek(z):
    """(cek_ids, cek float32) dari logit engine pembuat."""
    ids = top8(z)
    return ids, np.array([z[i] for i in ids], np.float32)


def cek_kelas1(z, cek_ids, cek):
    """Kelas 1: engine yang sama, jalur dan presisi sama: 8 id teratas sama dan logit f32-nya sama bit."""
    ids, nilai = buat_cek(z)
    return ids == list(cek_ids) and nilai.view(np.uint32).tolist() == np.asarray(cek, np.float32).view(np.uint32).tolist()


def cek_kelas3(z, cek_ids, cek):
    """Kelas 3 (normatif, spek 6). Mengembalikan (lulus, rincian)."""
    z = np.asarray(z, np.float64)
    cek = np.asarray(cek, np.float64)
    R = float(z.max() - z.min())
    zk = [float(z[i]) for i in cek_ids]
    s1 = max(abs(zk[k] - cek[k]) for k in range(8))
    a1 = s1 <= 0.05 * R
    a2, seri_maks = True, 0.0
    for j in range(8):
        for k in range(j + 1, 8):
            if zk[j] < zk[k]:
                d = float(cek[j] - cek[k])
                seri_maks = max(seri_maks, d)
                if d > 0.01 * R:
                    a2 = False
    top1 = int(np.argmax(z))
    a3 = top1 == cek_ids[0] or (top1 in cek_ids and cek[0] - cek[list(cek_ids).index(top1)] <= 0.01 * R)
    rinci = {"R": R, "selisih_maks": s1, "selisih_per_R": s1 / R if R else float("inf"),
             "pasangan_tertukar_maks_per_R": seri_maks / R if R else 0.0, "top1": top1,
             "aturan1": a1, "aturan2": a2, "aturan3": a3}
    return a1 and a2 and a3, rinci


def i32(vals):
    return struct.pack("<%di" % len(vals), *vals)
