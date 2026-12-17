#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh
# Rumus disalin dari transformers 5.27.1, modeling_qwen3_5.py:
# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. Apache-2.0. Lihat NOTICE.
"""Acuan independen Qwen3.5 (teks saja) untuk pemindahan ke mesin KISI.

Hanya butuh numpy + pustaka standar (safetensors dibaca langsung dari header JSON-nya), jadi bisa
dijalankan di Mac tanpa PyTorch. Dihitung token per token (jalur rekuren), sama dengan cara mesin KISI
menjalankan delta-rule, dalam float64 (bawaan) atau float32.

Setiap rumus di bawah disalin dari kode resmi transformers 5.27.1
(transformers/models/qwen3_5/modeling_qwen3_5.py); nomor baris di komentar merujuk berkas itu.

Pakai:
  python3 ref_qwen35.py MODEL_DIR --ids 1,2,3 [--fp32] [--keluar logit.npy] [--tahap tahap.npz]
MODEL_DIR berisi config.json dan *.safetensors (satu berkas atau beberapa shard).
"""
import argparse
import glob
import json
import math
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "konverter"))
import rope_kisi  # noqa: E402  (pustaka standar saja; RoPE default, linear, YaRN seperti transformers)

# ----------------------------------------------------------------------------- safetensors

_DT = {"F64": np.float64, "F32": np.float32, "F16": np.float16, "I64": np.int64, "I32": np.int32}


def baca_safetensors(path):
    """Membaca semua tensor dari satu berkas .safetensors tanpa paket safetensors."""
    out = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n > 100 * 1024 * 1024:
            raise ValueError("header safetensors terlalu besar")
        hdr = json.loads(f.read(n))
        base = 8 + n
        mm = np.memmap(path, dtype=np.uint8, mode="r")
        for nama, info in hdr.items():
            if nama == "__metadata__":
                continue
            a, b = info["data_offsets"]
            raw = mm[base + a: base + b]
            dt = info["dtype"]
            if dt == "BF16":
                u16 = np.frombuffer(raw, dtype="<u2")
                arr = (u16.astype(np.uint32) << 16).view(np.float32)
            elif dt in _DT:
                arr = np.frombuffer(raw, dtype=np.dtype(_DT[dt]).newbyteorder("<"))
            else:
                raise ValueError(f"dtype {dt} belum didukung ({nama})")
            out[nama] = arr.reshape(info["shape"])
    return out


def baca_model(model_dir):
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    if "text_config" in cfg:            # checkpoint resmi Qwen3_5ForConditionalGeneration
        tcfg = dict(cfg["text_config"])
        tcfg.setdefault("tie_word_embeddings", cfg.get("tie_word_embeddings", False))
    else:
        tcfg = cfg
    w = {}
    for p in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        w.update(baca_safetensors(p))
    # Nama bobot: Qwen3_5ForCausalLM -> "model.layers..", checkpoint resmi -> "model.language_model.layers..".
    bersih = {}
    for k, v in w.items():
        if k.startswith(("mtp.", "model.visual.", "visual.")):
            continue
        for pre in ("model.language_model.", "model."):
            if k.startswith(pre):
                k = k[len(pre):]
                break
        bersih[k] = v
    return tcfg, bersih


# ----------------------------------------------------------------------------- config

class Konfig:
    def __init__(self, c):
        self.D = c["hidden_size"]
        self.L = c["num_hidden_layers"]
        self.F = c.get("intermediate_size")
        # MoE (Qwen3.5-MoE, transformers Qwen3_5MoeSparseMoeBlock): router softmax float32 -> top-k -> dinormalkan,
        # ahli SwiGLU 3 matriks, ahli bersama x sigmoid(shared_expert_gate). E = 0: MLP padat biasa.
        self.E = int(c.get("num_experts", 0) or 0)
        self.top = int(c.get("num_experts_per_tok", 0) or 0)
        if self.E and c.get("decoder_sparse_step", 1) != 1:
            raise ValueError("hanya decoder_sparse_step 1 (semua lapis MoE) yang didukung acuan ini")
        self.V = c["vocab_size"]
        self.H = c["num_attention_heads"]
        self.Hkv = c["num_key_value_heads"]
        self.hd = c.get("head_dim") or self.D // self.H
        self.eps = c.get("rms_norm_eps", 1e-6)
        rp = c.get("rope_parameters") or {}
        self.theta = rp.get("rope_theta", c.get("rope_theta", 10000.0))
        self.prf = rp.get("partial_rotary_factor", c.get("partial_rotary_factor", 0.25))
        self.rot = int(self.hd * self.prf)              # baris 160
        # RoPE berskala (YaRN/linear): inv_freq efektif dan attention_factor (modeling_rope_utils), lihat
        # konverter/rope_kisi.py. rope_type lain ditolak agar acuan tidak diam-diam salah.
        self.rope = rope_kisi.baca_rope(c)
        if self.rope["rot_dim"] != self.rot:
            raise ValueError("rot_dim RoPE tidak konsisten")
        self.nk = c["linear_num_key_heads"]
        self.nv = c["linear_num_value_heads"]
        self.dk = c["linear_key_head_dim"]
        self.dv = c["linear_value_head_dim"]
        self.kconv = c.get("linear_conv_kernel_dim", 4)
        lt = c.get("layer_types")
        if lt is None:
            iv = c.get("full_attention_interval", 4)
            lt = ["linear_attention" if (i + 1) % iv else "full_attention" for i in range(self.L)]
        self.jenis = lt
        self.tie = bool(c.get("tie_word_embeddings", False))
        act = c.get("hidden_act", "silu")
        if act != "silu":
            raise ValueError("hanya hidden_act silu yang didukung acuan ini")


# ----------------------------------------------------------------------------- operasi dasar

def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    # torch.nn.functional.softplus(beta=1, threshold=20): x bila x > 20
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


def rms_nol(x, w, eps):
    """Qwen3_5RMSNorm (baris 917): x * rsqrt(mean(x^2)+eps) * (1 + w). Bobot berpusat nol."""
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * (1.0 + w)


def rms_gerbang(x, z, w, eps):
    """Qwen3_5RMSNormGated (baris 194): w * norm(x) * silu(z). Bobot BIASA (bukan 1+w)."""
    return w * (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * silu(z)


def l2(x, eps=1e-6):
    """l2norm (baris 326): x * rsqrt(sum(x^2) + eps)."""
    return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + eps)


# ----------------------------------------------------------------------------- model

class Qwen35Ref:
    def __init__(self, model_dir, dtype=np.float64, sudut_fp32=True):
        """sudut_fp32=True meniru kode resmi: sudut RoPE = float32(pos) * inv_freq dihitung float32
        (baris 172), lalu cos/sin. False: sudut dihitung float64 (dipakai untuk bukti rumus float64 penuh)."""
        self.sudut_fp32 = sudut_fp32
        tcfg, w = baca_model(model_dir)
        self.c = Konfig(tcfg)
        self.dt = dtype
        g = lambda n: np.ascontiguousarray(w[n], dtype=dtype)
        c = self.c
        self.emb = g("embed_tokens.weight")
        self.norm = g("norm.weight")
        if "lm_head.weight" in w and not c.tie:
            self.head = g("lm_head.weight")
        else:
            self.head = self.emb
        self.lap = []
        for i in range(c.L):
            p = f"layers.{i}."
            d = {"n1": g(p + "input_layernorm.weight"), "n2": g(p + "post_attention_layernorm.weight")}
            if c.E:
                m = p + "mlp."
                if m + "experts.gate_up_proj" in w:          # checkpoint resmi HF: [E, 2I, D], gate lalu up
                    gu = g(m + "experts.gate_up_proj")
                    I = gu.shape[1] // 2
                    eg, eu = gu[:, :I], gu[:, I:]
                else:                                         # dari berkas KISI (buat_emas_kisi): terpisah
                    eg, eu = g(m + "experts.gate_proj"), g(m + "experts.up_proj")
                d.update(router=g(m + "gate.weight"), eg=np.ascontiguousarray(eg), eu=np.ascontiguousarray(eu),
                         ed=g(m + "experts.down_proj"),
                         sg=g(m + "shared_expert.gate_proj.weight"), su=g(m + "shared_expert.up_proj.weight"),
                         sd=g(m + "shared_expert.down_proj.weight"), sgate=g(m + "shared_expert_gate.weight"))
                if d["router"].shape[0] != c.E or d["eg"].shape[0] != c.E:
                    raise ValueError("lapis %d: jumlah ahli tidak cocok dengan config" % i)
            else:
                d.update(gate=g(p + "mlp.gate_proj.weight"), up=g(p + "mlp.up_proj.weight"),
                         down=g(p + "mlp.down_proj.weight"))
            if c.jenis[i] == "linear_attention":
                q = p + "linear_attn."
                d.update(qkv=g(q + "in_proj_qkv.weight"), z=g(q + "in_proj_z.weight"),
                         b=g(q + "in_proj_b.weight"), a=g(q + "in_proj_a.weight"),
                         conv=g(q + "conv1d.weight").reshape(-1, c.kconv),   # [C,1,K] -> [C,K]
                         dt_bias=g(q + "dt_bias"), A_log=g(q + "A_log"),
                         gn=g(q + "norm.weight"), out=g(q + "out_proj.weight"))
            else:
                q = p + "self_attn."
                d.update(q=g(q + "q_proj.weight"), k=g(q + "k_proj.weight"), v=g(q + "v_proj.weight"),
                         o=g(q + "o_proj.weight"), qn=g(q + "q_norm.weight"), kn=g(q + "k_norm.weight"))
            self.lap.append(d)
        # RoPE: inv_freq dihitung float32 di torch (baris 163). Pangkat float32 numpy TIDAK sama dengan torch
        # (untuk rot=64, theta=1e7 lima dari 32 nilai beda 1 ulp), sedangkan pangkat yang dibulatkan benar
        # (pow float64 lalu dibulatkan ke float32) sama persis dengan torch untuk rot <= 64. Mesin KISI memakai
        # cara yang sama dan menyimpan hasilnya sebagai tensor rope.inv_freq.
        # YaRN: inv_freq efektif dihitung dengan operasi float32 yang sama dengan torch (bit identik), dan cos/sin dikalikan attention_factor dalam float32.
        self.inv_freq = np.array(rope_kisi.inv_freq_efektif(c.rope), dtype=np.float32)
        self.attn_factor = np.float32(c.rope["attn_factor"])
        # selisih terkecil (peluang router) antara ahli ke-k dan ke-(k+1) yang pernah ditemui: bila kecil, presisi
        # lain bisa memilih ahli lain dan logit bisa melompat; dicatat di MANIFEST emas.
        self.margin_router = float("inf")
        self.margin_token = []          # per token: selisih peluang router terkecil di semua lapis (MoE)
        self.ahli_token = []            # per token: [L, top] indeks ahli terpilih (urut peluang turun)

    # -- state sesi
    def sesi_baru(self):
        c = self.c
        s = {"pos": 0, "conv": {}, "S": {}, "K": {}, "Vc": {}}
        for i, j in enumerate(c.jenis):
            if j == "linear_attention":
                s["conv"][i] = np.zeros((2 * c.nk * c.dk + c.nv * c.dv, c.kconv - 1), self.dt)
                s["S"][i] = np.zeros((c.nv, c.dk, c.dv), self.dt)
            else:
                s["K"][i] = []
                s["Vc"][i] = []
        return s

    def _delta(self, d, u, st, i, tahap):
        c = self.c
        kd, vd = c.nk * c.dk, c.nv * c.dv
        mixed = d["qkv"] @ u                                   # [2kd+vd]
        z = (d["z"] @ u).reshape(c.nv, c.dv)
        b = d["b"] @ u
        a = d["a"] @ u
        # konvolusi kausal depthwise k=4, tanpa bias, lalu SiLU (baris 226-244, 646-653)
        jendela = np.concatenate([st["conv"][i], mixed[:, None]], axis=1)    # [C, K]
        st["conv"][i] = jendela[:, 1:]
        mixed = silu(np.sum(jendela * d["conv"], axis=1))
        q = mixed[:kd].reshape(c.nk, c.dk)
        k = mixed[kd:2 * kd].reshape(c.nk, c.dk)
        v = mixed[2 * kd:].reshape(c.nv, c.dv)
        beta = sigmoid(b)                                       # baris 670
        g = -np.exp(d["A_log"]) * softplus(a + d["dt_bias"])    # baris 672
        rep = c.nv // c.nk                                      # v-head j memakai k-head j // rep (baris 494)
        q = np.repeat(l2(q), rep, axis=0) / np.sqrt(c.dk)       # l2 lalu skala 1/sqrt(dk) (baris 505-509)
        k = np.repeat(l2(k), rep, axis=0)
        S = st["S"][i] * np.exp(g)[:, None, None]               # [nv, dk, dv]
        kv_mem = np.einsum("hkv,hk->hv", S, k)
        delta = (v - kv_mem) * beta[:, None]
        S = S + k[:, :, None] * delta[:, None, :]
        st["S"][i] = S
        o = np.einsum("hkv,hk->hv", S, q)                       # [nv, dv]
        y = rms_gerbang(o, z, d["gn"], c.eps).reshape(-1)       # baris 729
        if tahap is not None:
            tahap.update({f"L{i}.delta.q": q, f"L{i}.delta.k": k, f"L{i}.delta.v": v,
                          f"L{i}.delta.g": g, f"L{i}.delta.beta": beta, f"L{i}.delta.o": o,
                          f"L{i}.delta.y": y})
        return d["out"] @ y

    def _rope(self, x, pos):
        if self.sudut_fp32:
            # Resmi: position_ids.float() * inv_freq.float() -> sudut float32. cos/sin kami hitung dalam
            # float64 dari sudut float32 itu lalu dibulatkan ke float32 (selisih dengan torch <= 1 ulp float32).
            ang = (np.float32(pos) * self.inv_freq).astype(np.float32).astype(np.float64)
            cos = (np.cos(ang).astype(np.float32) * self.attn_factor).astype(np.float32).astype(self.dt)
            sin = (np.sin(ang).astype(np.float32) * self.attn_factor).astype(np.float32).astype(self.dt)
        else:
            ang = float(pos) * self.inv_freq.astype(np.float64)
            cos = np.cos(ang).astype(self.dt) * float(self.attn_factor)
            sin = np.sin(ang).astype(self.dt) * float(self.attn_factor)
        cos = np.concatenate([cos, cos]); sin = np.concatenate([sin, sin])
        r = self.c.rot
        xr, xp = x[..., :r], x[..., r:]
        h = r // 2
        rot = np.concatenate([-xr[..., h:], xr[..., :h]], axis=-1)       # rotate_half (baris 741)
        return np.concatenate([xr * cos + rot * sin, xp], axis=-1)

    def _attn(self, d, u, st, i, pos, tahap):
        c = self.c
        qg = (d["q"] @ u).reshape(c.H, 2 * c.hd)                # per kepala [q | gerbang] (baris 865)
        q, gate = qg[:, :c.hd], qg[:, c.hd:].reshape(-1)
        k = (d["k"] @ u).reshape(c.Hkv, c.hd)
        v = (d["v"] @ u).reshape(c.Hkv, c.hd)
        q = self._rope(rms_nol(q, d["qn"], c.eps), pos)         # q_norm, k_norm per kepala lalu RoPE
        k = self._rope(rms_nol(k, d["kn"], c.eps), pos)
        st["K"][i].append(k); st["Vc"][i].append(v)
        K = np.stack(st["K"][i], 0)                             # [T, Hkv, hd]
        Vv = np.stack(st["Vc"][i], 0)
        grp = c.H // c.Hkv                                      # q-head h memakai kv-head h // grp (repeat_kv)
        out = np.empty((c.H, c.hd), self.dt)
        for h in range(c.H):
            s = K[:, h // grp, :] @ q[h] * (c.hd ** -0.5)
            s = s - s.max()
            p = np.exp(s); p /= p.sum()
            out[h] = p @ Vv[:, h // grp, :]
        y = out.reshape(-1) * sigmoid(gate)                     # baris 894
        if tahap is not None:
            tahap.update({f"L{i}.attn.q": q, f"L{i}.attn.k": k, f"L{i}.attn.v": v,
                          f"L{i}.attn.gate": gate, f"L{i}.attn.y": y})
        return d["o"] @ y

    def _mlp(self, d, u):
        c = self.c
        if not c.E:
            return d["down"] @ (silu(d["gate"] @ u) * (d["up"] @ u))
        lg = (d["router"] @ u).astype(np.float64 if self.dt == np.float64 else np.float32)
        p = np.exp(lg - lg.max())
        p = p / p.sum()                                      # softmax (transformers: dtype float32)
        urut = np.argsort(-p, kind="stable")                  # seri: indeks kecil dulu (seperti torch.topk di CPU)
        pilih = urut[:c.top]
        self._ahli.append([int(e) for e in pilih])
        if c.top < c.E:
            mg = float(p[urut[c.top - 1]] - p[urut[c.top]])
            self.margin_router = min(self.margin_router, mg)
            self._mg = min(self._mg, mg)
        bobot = p[pilih] / p[pilih].sum()                     # transformers 5.27 selalu menormalkan top-k
        y = np.zeros_like(u)
        for e, b in zip(pilih, bobot.astype(self.dt)):
            y = y + b * (d["ed"][e] @ (silu(d["eg"][e] @ u) * (d["eu"][e] @ u)))
        s = d["sd"] @ (silu(d["sg"] @ u) * (d["su"] @ u))
        return y + sigmoid(d["sgate"] @ u)[0] * s

    def langkah(self, tok, st, tahap=None):
        """Satu token: kembalikan logit [V]; tahap (dict) diisi aktivasi per tahap bila diberikan."""
        c = self.c
        x = self.emb[tok].copy()                                # embedding tanpa skala
        self._mg = float("inf")
        self._ahli = []
        pos = st["pos"]
        for i, d in enumerate(self.lap):
            u = rms_nol(x, d["n1"], c.eps)
            if c.jenis[i] == "linear_attention":
                x = x + self._delta(d, u, st, i, tahap)
            else:
                x = x + self._attn(d, u, st, i, pos, tahap)
            u = rms_nol(x, d["n2"], c.eps)
            x = x + self._mlp(d, u)
            if tahap is not None:
                tahap[f"L{i}.keluar"] = x.copy()
        st["pos"] = pos + 1
        if c.E:
            self.margin_token.append(self._mg)
            self.ahli_token.append(self._ahli)
        h = rms_nol(x, self.norm, c.eps)
        if tahap is not None:
            tahap["akhir.norm"] = h
        return self.head @ h

    def maju(self, ids, catat_tahap=False):
        st = self.sesi_baru()
        logit, tahap_semua = [], []
        for t in ids:
            tp = {} if catat_tahap else None
            logit.append(self.langkah(int(t), st, tp))
            tahap_semua.append(tp)
        return np.stack(logit, 0), tahap_semua


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--ids", required=True, help="id token dipisah koma, atau @berkas.npy")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--sudut-fp64", action="store_true", help="sudut RoPE float64 (bukan float32 seperti resmi)")
    ap.add_argument("--keluar")
    ap.add_argument("--tahap", help="simpan aktivasi per tahap (.npz)")
    a = ap.parse_args()
    ids = np.load(a.ids[1:]) if a.ids.startswith("@") else np.array([int(x) for x in a.ids.split(",")])
    m = Qwen35Ref(a.model_dir, np.float32 if a.fp32 else np.float64, sudut_fp32=not a.sudut_fp64)
    logit, tahap = m.maju(ids, catat_tahap=bool(a.tahap))
    if a.keluar:
        np.save(a.keluar, logit)
    if a.tahap:
        flat = {f"t{t}.{k}": v for t, tp in enumerate(tahap) for k, v in tp.items()}
        np.savez(a.tahap, **flat)
    top = np.argsort(-logit[-1])[:5]
    print("token terakhir, 5 teratas:", ", ".join(f"{i}:{logit[-1][i]:.6f}" for i in top))


if __name__ == "__main__":
    sys.exit(main())
