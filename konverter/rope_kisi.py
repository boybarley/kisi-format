#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh
"""Parameter RoPE dari config.json dan inv_freq efektifnya, dihitung bit demi bit seperti transformers 5.27.1.

Dipakai konverter (kartu asal-usul, pilihan minor), acuan alat/ref_qwen35.py, dan rancangan profil versi 2.
Pustaka standar saja.

    baca_rope(config_teks) -> dict: type ("default", "linear", "yarn"), theta, partial, rot_dim, factor,
                                    orig_ctx, beta_fast, beta_slow, attn_factor, truncate,
                                    mrope_section, mrope_interleaved
    inv_freq_efektif(r) -> list float32 (rot_dim/2 nilai)

Rumus YaRN (transformers modeling_rope_utils._compute_yarn_parameters), semua operasi tensor float32:
    pos_freqs   = theta ** (arange(0, rot, 2) / rot)          pangkat dibulatkan benar ke float32
    inv_extra   = 1 / pos_freqs
    inv_inter   = 1 / (factor * pos_freqs)
    low, high   = rentang koreksi (floor/ceil bila truncate) dari beta_fast, beta_slow, orig_ctx  [float64]
    ramp        = clamp((arange(rot/2) - low) / (high - low), 0, 1)     (high += 0.001 bila low == high)
    m           = 1 - ramp
    inv_freq    = inv_inter * (1 - m) + inv_extra * m
    attn_factor = attention_factor bila ada, selain itu 0.1 * ln(factor) + 1 (atau rasio mscale/mscale_all_dim)
cos dan sin RoPE dikalikan attn_factor (float32). Linear: inv_freq = inv_extra / factor, attn_factor 1.
"""
import math
import struct

DIDUKUNG = ("default", "linear", "yarn")


class GagalRope(ValueError):
    pass


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _num(d, k, bawaan=None):
    v = d.get(k, bawaan) if isinstance(d, dict) else bawaan
    if isinstance(v, bool) or (v is not None and not isinstance(v, (int, float))):
        raise GagalRope("config: %s bukan angka" % k)
    return v


def baca_rope(c, padat=False):
    """c: config teks (text_config bila ada). Mengembalikan dict parameter RoPE."""
    rp = c.get("rope_parameters")
    if not isinstance(rp, dict):
        rp = {}
    rs = c.get("rope_scaling")
    if isinstance(rs, dict):            # gaya lama: rope_scaling terpisah dari rope_theta
        gab = dict(rs)
        gab.update(rp)
        rp = gab
    jenis = rp.get("rope_type", rp.get("type", "default")) or "default"
    if jenis not in DIDUKUNG:
        raise GagalRope('rope_type "%s" belum didukung (hanya %s); berkas akan salah hitung, jadi dihentikan'
                        % (jenis, ", ".join(DIDUKUNG)))
    head_dim = _num(c, "head_dim") or (_num(c, "hidden_size", 0) // max(_num(c, "num_attention_heads", 1), 1))
    partial = float(_num(rp, "partial_rotary_factor", _num(c, "partial_rotary_factor", 1.0 if padat else 0.25)))
    r = {
        "type": jenis,
        "theta": float(_num(rp, "rope_theta", _num(c, "rope_theta", 10000.0))),
        "partial": partial,
        "rot_dim": int(head_dim * partial),
        "factor": 1.0, "orig_ctx": 0, "beta_fast": 32.0, "beta_slow": 1.0, "attn_factor": 1.0, "truncate": True,
        "mrope_section": [], "mrope_interleaved": False,
    }
    ms = rp.get("mrope_section")
    if isinstance(ms, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in ms):
        r["mrope_section"] = list(ms)
    r["mrope_interleaved"] = bool(rp.get("mrope_interleaved", False))
    if jenis == "linear":
        r["factor"] = float(_num(rp, "factor", 1.0))
    elif jenis == "yarn":
        maks = _num(c, "max_position_embeddings", 0)
        orig = _num(rp, "original_max_position_embeddings", _num(c, "original_max_position_embeddings", maks))
        faktor = _num(rp, "factor")
        if faktor is None:
            if not orig:
                raise GagalRope("YaRN tanpa factor dan original_max_position_embeddings")
            faktor = maks / orig
        if not orig:
            raise GagalRope("YaRN tanpa original_max_position_embeddings")
        r["factor"] = float(faktor)
        r["orig_ctx"] = int(orig)
        r["beta_fast"] = float(_num(rp, "beta_fast") or 32)      # `or` seperti transformers: 0/None -> bawaan
        r["beta_slow"] = float(_num(rp, "beta_slow") or 1)
        r["truncate"] = bool(rp.get("truncate", True))
        af = _num(rp, "attention_factor")
        if af is None:
            msc, msa = _num(rp, "mscale"), _num(rp, "mscale_all_dim")
            if msc and msa:
                af = _mscale(r["factor"], msc) / _mscale(r["factor"], msa)
            else:
                af = _mscale(r["factor"])
        r["attn_factor"] = float(af)
    if r["factor"] <= 0:
        raise GagalRope("factor RoPE harus positif")
    return r


def _mscale(skala, mscale=1.0):
    if skala <= 1:
        return 1.0
    return 0.1 * mscale * math.log(skala) + 1.0


def inv_freq_dasar(theta, rot):
    """Sama persis dengan kq_hitung_inv_freq (C) dan torch untuk rot <= 64: pangkat float64 dari float32, lalu
    dibulatkan ke float32."""
    tf = f32(theta)
    out = []
    for i in range(rot // 2):
        e = f32((2.0 * i) / rot)
        out.append(f32(math.pow(tf, e)))
    return out          # pos_freqs (float32)


def rentang_koreksi(r):
    dim, base, orig = r["rot_dim"], r["theta"], r["orig_ctx"]

    def dim_koreksi(rotasi):
        return (dim * math.log(orig / (rotasi * 2 * math.pi))) / (2 * math.log(base))

    low, high = dim_koreksi(r["beta_fast"]), dim_koreksi(r["beta_slow"])
    if r["truncate"]:
        low, high = math.floor(low), math.ceil(high)
    return max(low, 0), min(high, dim - 1)


def inv_freq_efektif(r):
    pos = inv_freq_dasar(r["theta"], r["rot_dim"])
    extra = [f32(1.0 / p) for p in pos]
    if r["type"] == "default":
        return extra
    fk = f32(r["factor"])
    if r["type"] == "linear":
        return [f32(e / fk) for e in extra]          # transformers: inv_freq /= factor (float32)
    inter = [f32(1.0 / f32(fk * p)) for p in pos]
    low, high = rentang_koreksi(r)
    if low == high:
        high += 0.001
    lo, rng = f32(low), f32(high - low)
    out = []
    for i in range(len(pos)):
        ramp = f32(f32(f32(float(i)) - lo) / rng)
        ramp = min(max(ramp, 0.0), 1.0)
        m = f32(1.0 - ramp)
        out.append(f32(f32(inter[i] * f32(1.0 - m)) + f32(extra[i] * m)))
    return out


def kartu_rope(r):
    """Blok "rope" untuk kartu asal-usul (nilai yang dipakai, termasuk faktor yang diturunkan)."""
    k = {"type": r["type"], "theta": r["theta"], "rot_dim": r["rot_dim"]}
    if r["type"] != "default":
        k["factor"] = r["factor"]
    if r["type"] == "yarn":
        k.update(original_max_position_embeddings=r["orig_ctx"], beta_fast=r["beta_fast"],
                 beta_slow=r["beta_slow"], attention_factor=r["attn_factor"], truncate=r["truncate"])
    if r["mrope_section"]:
        k["mrope_section"] = r["mrope_section"]
        k["mrope_interleaved"] = r["mrope_interleaved"]
    return k
