# KISI Format Specification 4.4.0 (delta over 4.3.4)

Status: **final, 27 Dec 2026.** Scope approved by Boy on 22 Dec 2026: the three floating-point quantisation
modes of MLX in QPACK, affine 1-bit, and profile family 4 for Inkling 2 (`inkling2_loop`). The points of section 9
were decided on 22 Dec 2026 by Boy's delegation to the drafter's recommendation; point 4 (the drafter) was taken
out after checking the reference code. Final on 27 Dec 2026: Boy approved the text, and the bihaba-serve reader
passed kit 5 at Level 2 and Level 3 with Inkling 2 Mini (section 8).

Container `KISI0004`, `format_minor` 0 … 4. Text license: CC BY 4.0. Reference code and test vectors: Apache-2.0.
Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh.

This document lists only what changes from `KISI-FORMAT-4.3.md` (which itself is a delta over 4.2). Read the
three together.

Minor 4 lets a KISI file carry the MLX checkpoints that 4.3 could not: weights in NVFP4, MXFP4 and MXFP8, affine
1-bit weights, and the Inkling 2 architecture. Each addition is a byte copy of the MLX arrays, so no file needs
re-quantising and the values are exactly those of `mx.dequantize`.

Backward compatibility: a valid minor 0 … 3 file is valid under 4.4 with the same contents and values. A 4.4
reader runs the 4.3 kit unchanged.

## 1. Versioning

- Minor 4 is defined here. A 4.4 reader implements minors 0 … 4.
- Minor 4 has the minor 3 header, section slots, dtypes (codes 0 … 8) and JSON rules. It adds QPACK modes and
  bit widths (section 2), layer kind 7 and profile family 4 (section 3).
- A file needs minor 4 when it uses any of: a QPACK `qmode` other than 1, `qbits` 1, layer kind 7, or profile
  family 4. Writers SHOULD otherwise use the lowest minor that can hold the file.
- `compat_minor` (4.2 section 4.5) of a minor 4 file is 0, 2 or 3. A file that uses any minor 4 addition changes
  how a tensor or a layer is decoded, so it MUST have `compat_minor` 0 (rule H07). A minor 4 file without them MAY
  set 3 (or 2 when it also satisfies 4.3 section 1).
- H04 for a 4.4 reader: `format_minor` ≤ 4, or 2 ≤ `compat_minor` ≤ 4 for a later minor.
- Shard headers carry `format_minor` 4.

## 2. QPACK modes (amends 4.2 sections 5.5 and 5.6; rules Q01 … Q05)

### 2.1 Fields

In a file read as minor 4 the `tensor_ext` record of a QPACK tensor (dtype 8) takes these values:

| `qmode` | Name | `qbits` | `qgroup` | `scales` tensor | `biases` field |
| ---: | :--- | :--- | :--- | :--- | :--- |
| 1 | affine | 1, 2, 3, 4, 5, 6, 8 | 32, 64, 128 | F16, BF16 or F32 | index of the bias tensor (same dtype as scales) |
| 2 | nvfp4 | 4 | 16 | U8: one E4M3 byte per group | index of the global scale tensor, or 0xFFFFFFFF |
| 3 | mxfp4 | 4 | 32 | U8: one E8M0 byte per group | 0xFFFFFFFF |
| 4 | mxfp8 | 8 | 32 | U8: one E8M0 byte per group | 0xFFFFFFFF |

Mode 1 is the 4.2 mode; `qbits` 1 is new in minor 4. Modes 2 … 4 are MLX's `mx.quantize` modes `"nvfp4"`,
`"mxfp4"` and `"mxfp8"` with their only group sizes.

### 2.2 Layout

Unchanged from 4.2 section 5.6 for every mode: the tensor's `shape` is logical, each row is one little-endian bit
stream of `qbits`-bit codes (the byte image of MLX's packed `uint32` words), `cols % qgroup == 0`,
`cols × qbits % 32 == 0` (Q02). The `scales` tensor has shape `shape[:-1] + [cols / qgroup]` (Q03); element *j* of
a row uses group `⌊j / qgroup⌋`.

### 2.3 Values

Mode 1: as 4.2 section 5.6, `fl32(fl32(s × q) + b)`.

Modes 2 … 4: the value of element *j* is `fl32(k × s)`, where

- *k* is the code read as a number: for 4-bit codes E2M1 (bit 3 sign, bits 2 … 1 exponent, bit 0 mantissa;
  the 16 codes are ±{0, 0.5, 1, 1.5, 2, 3, 4, 6}); for 8-bit codes E4M3FN (sign, 4 exponent bits with bias 7,
  3 mantissa bits; exponent 0 is subnormal `m/8 · 2⁻⁶`; there is no infinity; `S.1111.111` is NaN);
- *s* is the group's scale byte read as E4M3FN (mode 2) or E8M0 (modes 3 and 4: `2^(e − 127)`, `0xFF` is NaN).

`fl32` rounds to binary32. For mode 2 the product is always exact; for modes 3 and 4 it is exact unless it leaves
the binary32 range. This equals `mx.dequantize(..., mode=..., dtype=mx.float32)` for every code and scale byte
(checked for the three modes with bf16, f16 and f32 source weights and on a real Inkling 2 expert tensor,
`bukti/mlx_fp_hasil.txt`). MLX's output in bf16/f16 is that value rounded.

### 2.4 Global scale (mode 2)

NVFP4 checkpoints exported by NVIDIA ModelOpt carry one more factor per matrix, `weight_scale_2`. When the
`biases` field of a mode 2 tensor is not 0xFFFFFFFF it names a **global scale** tensor *G* of dtype F32 with shape
`shape[:-2]` (one factor per 2-D matrix: `[E]` for an expert stack `[E][rows][cols]`, `[]` or `[1]` for a single
matrix) (rule Q05). The matrix with index *i* is `G[i] · D_i`, where `D_i` holds the values of section 2.3.

A reader's Level 2 value of the element is `fl32(G[i] × fl32(k × s))`. Engines MAY apply `G[i]` to the result of a
product with `D_i` instead (MLX and mlx-vlm do this for Inkling 2); the two differ only by rounding.

The other convention in circulation, compressed-tensors' `weight_global_scale` (the matrix is `D / G`), is **not**
in 4.4: `1/G` is not exact in binary32, so it cannot be copied into this field without changing values. A writer
MUST refuse such a source (rule W05) until a later minor defines it.

MLX's own `mx.quantize(..., mode="nvfp4", global_scale=g)` folds `g` into the scale bytes with a further constant;
none of four simple formulas reproduced its `mx.dequantize` output (`bukti/mlx_fp_hasil.txt`, part C). Files
quantised that way are not covered by section 2.4 either; W05 applies.

### 2.5 Rules

- **Q01** (amended): `qmode` ∈ {1, 2, 3, 4} in a file read as minor 4, {1} below; `qbits` and `qgroup` as the table
  of 2.1 for that mode.
- **Q02**: unchanged (row layout and sizes).
- **Q03** (amended): `scales` names a distinct tensor of the dtype in the table, shape `shape[:-1] + [cols/qgroup]`.
  Mode 1: `biases` a distinct tensor of the same dtype and shape. Modes 3 and 4: `biases` is 0xFFFFFFFF.
- **Q05** (new): mode 2 with a global scale: distinct F32 tensor of shape `shape[:-2]` (or `[1]` for a 2-D tensor).
  Global scales are finite and > 0.
- **W05** (new, writers): no NaN scale byte in modes 2 … 4; refuse a `weight_global_scale` (divide) source and an
  MLX `global_scale` quantisation (section 2.4).

## 3. Profile family 4: `inkling2_loop` (new; layer kind 7)

### 3.1 Model

Family 4 describes Inkling 2 (`model_type` `inkling2_loop`, `text_config.model_type` `inkling2_loop_text`). The
normative definition of what it computes is the model of that name in mlx-vlm 0.8.5 (`mlx_vlm/models/inkling2`)
for the values of the profile below; this section fixes which values those are and where they live. In short:

- `n_layers` stored layers of kind 7 (attention with relative logits, a per-head sink logit and an output gate;
  short depthwise convolutions; a mixture-of-experts feed-forward). Layers `loop_start … loop_end − 1` are
  **visited `loop_passes` times** in order; every other layer once. The visit sequence is
  `0 … loop_start−1, (loop_start … loop_end−1) × loop_passes, loop_end … n_layers−1`. Each visit has its own KV
  cache and convolution state; the weights are shared.
- Layer *i* attends over a window of `window` positions when bit *i* of `local_layers` is set, otherwise over all
  positions (global layer). The layer table's `window` field says the same per layer (rule R06).
- Attention residual over blocks of `attn_res_block` visits, message controllers of rank `loop_gate_rank` on the
  looped visits, logit softcap `final_softcap`.

### 3.2 Layout (512 bytes, version 2 only, minor 4 only)

Bytes 0 … 119: the family 1 layout of 4.2 section 11 with these meanings for family 4:

| Field | Value |
| :--- | :--- |
| `family`, `version` | 4, 2 |
| `n_layers`, `dim`, `vocab`, `heads` | as the header; `vocab` is the padded size (201024 for Inkling 2 Mini) |
| `ffn` | `intermediate_size` (per expert) |
| `kv_heads`, `head_dim` | `num_key_value_heads`, `head_dim` |
| `rot_dim`, `nk`, `nv`, `dk`, `dv`, `rope_theta` | 0 (no RoPE, no DeltaNet) |
| `conv_k` | `sconv_kernel_size` |
| `tie` | 0 (`lm_head` present) |
| `norm_plus_one`, `angle_f32`, `attn_plain`, `pad0` | 0 |
| `has_tokenizer`, `max_context`, `bos_id`, `eos_id` | as for every family; `max_context` = `model_max_length` |
| `eps` | `rms_norm_eps`; `eps_l2` 0 |

Bytes 128 … 255, family 4 extension (u32 unless noted):

| Offset | Field | Source (`text_config`) |
| ---: | :--- | :--- |
| 128 | `num_experts` | `n_routed_experts` (= header) |
| 132 | `top_k` | `num_experts_per_tok` (= header) |
| 136 | `shared_experts` | `n_shared_experts`; MUST be 0 in 4.4 |
| 140 | `window` | `sliding_window_size` |
| 144 | `local_layers` | 32 bytes: bit *i* set when *i* ∈ `local_layer_ids` |
| 176 | `loop_start`, `loop_end`, `loop_passes`, `loop_gate_rank` | `loop_config.core_start`, `core_end`, `num_passes`, `gate_rank` |
| 192 | `d_rel`, `rel_extent` | `d_rel`, `rel_extent` |
| 200 | `attn_res_block`, `attn_res_norm` | `n_layers_per_attn_res_block`, `attn_res_normalize_values` (0/1) |
| 208 | `vocab_unpadded` | `unpadded_vocab_size` |
| 212 | `log_n_floor` | `log_scaling_n_floor` |
| 216 | `flags` | bit 0 `use_gate_bias`, bit 1 `use_value_norm_no_gamma`; other bits 0 |
| 220 | `final_softcap` f32 | `final_logit_softcapping` |
| 224 | `gate_softcap` f32 | `mlp_gate_softcap` |
| 228 | `up_softcap` f32 | `mlp_up_softcap` |
| 232 | `route_scale` f32 | `route_scale` |
| 236 | `log_alpha` f32 | `log_scaling_alpha` |
| 240 | `qk_clip` f32 | `qk_l2_clip_threshold` |
| 244 | `rel_clip` f32 | `rel_l2_clip_threshold` |
| 248 | `pad2` | 0 |
| 252 | `pad3` | 0 |

Bytes 256 … 367: the version 2 common block of 4.3 section 3 (as family 3). `rope_type` 0, `rope_factor` 1.0,
`mrope_section` all 0. `mtp_layers` 0 and `mtp_dedicated_emb` 0 (section 3.4).

Bytes 368 … 511: 0. (Reserved: a later minor may define a drafter here, in files that a 4.4 reader rejects.)

### 3.3 Rules R06 (new) and R02 for family 4

R02: family 4 is 512 bytes, `version` 2, only in a file read as minor 4; all bytes outside the used ranges 0.
R06 (all must hold):

1. `num_experts`, `top_k` equal the header; `1 ≤ top_k ≤ num_experts`; `shared_experts` 0; `ffn ≥ 1`.
2. `0 ≤ loop_start < loop_end ≤ n_layers`, `loop_passes ≥ 1`; `loop_gate_rank ≥ 1` when `loop_passes > 1`.
3. No bit of `local_layers` at or above `n_layers`; `window ≥ 1` when any bit is set. Every layer has kind 7, and
   its layer-table `window` is `window` when its bit is set and 0 otherwise.
4. `d_rel ≥ 1`, `rel_extent ≥ 1`, `attn_res_block ≥ 1`, `attn_res_norm` 0 or 1, `1 ≤ vocab_unpadded ≤ vocab`,
   unused `flags` bits 0, `pad2`, `pad3` 0.
5. The seven f32 fields are finite and > 0.
6. `mtp_layers` 0 (section 3.4).

Rule **L05** (new): layer kind 7 exists only with profile family 4, and a family 4 file has kind 7 for every
layer. Kind 7 in a file read as minor 0 … 3 is an unknown kind (L02, unchanged).

### 3.4 Tensor names (normative for family 4)

Names keep the MLX module paths, so a conversion from MLX is a byte copy. A language-model tensor's name is its MLX
name with the prefix replaced as below and **one** trailing `.weight` removed (so `….attn_sconv.conv.weight` becomes
`L<i>.attn_sconv.conv` and `….k_sconv.weight_proj.weight` becomes `L<i>.self_attn.k_sconv.weight_proj`). A QPACK
tensor's companions are that name plus `.scales` and `.biases` (mode 1) or `.scales` and, with a global scale,
`.weight_scale_2` (mode 2). Shapes and dtypes are those of the MLX checkpoint.

Model level (layer −1): `emb` (`language_model.model.embed_tokens`), `kepala` (`language_model.lm_head`),
`norm_akhir` (`language_model.model.norm.weight`), `embed_norm` (`language_model.model.embed_norm.weight`),
`final_input.query` and `message_queries` (`language_model.model.` removed).

Per layer *i*: the names under `language_model.model.layers.<i>.` with that prefix replaced by `L<i>.`, for example
`L0.self_attn.q_proj`, `L0.mlp.switch_mlp.gate_proj`, `L0.mlp.gate_weight`, `L0.mlp.e_score_correction_bias`,
`L6.controllers.attn.down_weight`. Global layers carry `q_input_layernorm`, `k_input_layernorm`,
`v_input_layernorm`, a `[3][D]` `attention_input.query` and the dynamic convolutions `self_attn.k_sconv.static_weight`,
`self_attn.k_sconv.weight_proj` (and `v_`); local layers carry `input_layernorm`, a `[D]` `attention_input.query` and
the static convolutions `self_attn.k_sconv.conv`, `self_attn.v_sconv.conv`; the looped layers carry
`controllers.{attn,k,v,mlp}.{down,forget,gain}_weight`.

Drafter: **not in 4.4.** The MLX checkpoint of Inkling 2 Mini carries a block drafter (`mtp_config`: 3 layers,
`block_size` 8, a Markov head; tensors `layers.<j>.…` with `dflare_norm` and `*_proj_ctx`, `markov_head.…`,
`mask_embed`, `fuse_weight`, `norm.weight`). No reference implementation computes it: the drafter of mlx-vlm
0.8.5 (`speculative/drafters/inkling_mtp`) is a next-token MTP of another layout (`layers.<i>.embed_norm`,
`hidden_norm`, `input_proj`, `transformer_block.…`, `block_size` = depth + 2) and does not load these tensors.
A value whose computation no one can check is not written: family 4 files have `mtp_layers` 0 and no `mtp.*`
tensors, and a converter drops the drafter tensors and records `profile_v2.mtp_layers` (the configured count) and
`mtp_dropped` with the reason in the provenance card (4.3 rule W01). A later minor can add the drafter once a
reference exists.

Vision (`visual.*`, Appendix A.6 of 4.3): `vision_tower.` becomes `visual.` and the rest of the name is kept
(including `.weight` / `.bias`; companions of a quantised matrix are `visual.<…>.weight.scales` and `.biases`, as for
family 3). The vision values that are not in the
profile (`vision_config`) are carried in the embedded `config.json`; for family 4 an embedded `config.json` and the
source's image settings (`preprocessor_config.json`, or `processor_config.json` when that is what the source has) are
REQUIRED when the file carries `visual.*` tensors (rule W06), and engines read only `vision_config` from `config.json`.

Writer rule **W06**: a family 4 file holds exactly the tensors of this section for its profile, with the shapes of
the source; a converter MUST refuse a source with `q_bias` or `o_bias` true, `n_shared_experts` > 0,
`is_varloop` true, `swa_*` values that differ from the main attention values, or tensors this section does not
name (the drafter tensors listed above are dropped, not refused).

## 4. Rule table (amends 4.3 section 8)

| ID | 4.4 change |
| :--- | :--- |
| H04 | a 4.4 reader: `format_minor` ≤ 4, or 2 ≤ `compat_minor` ≤ 4 |
| H07 | minor 4 read natively: as minor 3; `compat_minor` 0 when any minor 4 addition is used, else 0, 2 or 3 |
| L02 | unchanged; kind 7 is known only in a file read as minor 4 |
| L05 | new: kind 7 exactly with family 4, and then for every layer (section 3.3) |
| Q01 | `qmode` 1 … 4 and their `qbits` / `qgroup` (section 2.1) |
| Q03 | scale and bias companions per mode (section 2.5) |
| Q05 | new: global scale of mode 2 |
| R02 | family 4: 512 bytes, version 2, minor 4 |
| R06 | new: family 4 fields (section 3.3) |
| W05 | new, writers: no NaN scales; no divide-convention or MLX-`global_scale` NVFP4 source |
| W06 | new, writers: family 4 names and refusals (section 3.4) |

## 5. Level 2 output and `value_root`

A family 4 profile is printed as a version 2 profile (4.3 Appendix A.7) with the family 4 fields of section 3.2
added at the top level of `profile`: `local_layers` as the list of set layer indices, `flags` as `use_gate_bias` and
`value_norm_no_gamma` (0 or 1), `pad2` and `pad3` left out; `family` is `"inkling2_loop"`. A QPACK tensor's
`quant` gives `mode` as `"affine"`, `"nvfp4"`, `"mxfp4"` or `"mxfp8"`; `biases` is null for the float modes, and
mode 2 adds `global_scale` (the tensor name or null). `value_fnv1a64` is over the Level 2 values of sections 2.3
and 2.4.

`value_root` (4.3 section 5): for a QPACK tensor with `qmode` ≠ 1, one byte `qmode` follows the `qbits`, `qgroup`,
`layer` fields. Affine tensors hash exactly as in 4.3, so the `value_root` of every 4.3 file is unchanged.

## 6. Reference implementation

`ref/kisi_ref.py --spek 4.4` reads minors 0 … 4. `konverter/mlx_ke_kisi.py` 0.5 writes family 4 from an MLX
checkpoint of Inkling 2 (`model_type` `inkling2_loop`, chosen from `config.json`): QPACK modes 1 and 2 as stored,
`weight_scale_2` as global scales, vision with `config.json` and the image settings file, the drafter dropped and
recorded (`profile_v2.mtp_layers`, `mtp_dropped`), W06 refusals, `--peta` with the source name of every tensor.

Writer recommendation (not a rule; readers MUST NOT require it): place every tensor of 16384 bytes or more at a
16384-byte offset (relative to the payload, which is 16384-aligned). An engine can then hand each such tensor to the
GPU as its own buffer without copying (Apple Silicon pages are 16384 bytes). The padding costs at most 16383 bytes
per tensor and changes no value, digest rule or value_root. The reference converters do this for every family
(`page_align` in `build_kisi_set`; `mlx_ke_kisi.py` 0.3.1 / 0.4.1 / 0.5.1, `kisi_konversi.py`).

## 7. Evidence

- `bukti/mlx_fp_cek.py` and `bukti/mlx_fp_hasil.txt` (22 Dec 2026, mlx 0.33.0): section 2.3 equals
  `mx.dequantize` in float32 bit for bit for nvfp4, mxfp4 and mxfp8 with bf16, f16 and f32 source weights (9/9)
  and for expert 0 of `language_model.model.layers.0.mlp.switch_mlp.gate_proj` of Inkling 2 Mini (1152 × 2304).
  Its `weight_scale_2` is F32 `[128]`, one factor per expert. MLX's own `global_scale` quantisation matches none
  of four formulas (part C; section 2.4).

## 8. Conformance

- Kit version 5 (`kesesuaian/vektor44/`, built by `buat_vektor44.py`): 44 vectors, 4 valid (every float mode, a
  global scale per expert and per matrix, affine 1-bit with groups 32 and 128, family 4 with local and global
  layers, a plain minor 4 file with `compat_minor` 0 and with 3) and 40 invalid (Q01 ×5, Q03 ×3, Q05 ×6, H07 ×3,
  L02, L05 ×2, R02 ×3, R06 ×17). The builder computes every float-mode value twice, by the numpy and the
  pure-Python path of the reference reader, and stops on any difference.
- A 4.4 reader runs kit 4 with `jalankan.py vektor43 --override vektor44/MANIFEST.json`: three kit-4 vectors
  about "a minor newer than 3" change (`n3_H04_1`, `n3_H04_2` become valid, `v3_compat4` becomes H07 because a
  minor 4 file is now read natively) and `v3_compat4_profile2` loses `format_minor`/`compat_minor` in its dump.
  Kit 3 runs as for 4.3 (`--override vektor43/MANIFEST.json`).
- Reference reader `ref/kisi_ref.py --spek 4.4` (22 Dec 2026): kit 5 44/44, Level 2 4/4; kit 4 with the overrides
  99/99, Level 2 21/21; kit 3 71/71, Level 2 15/15; and as a 4.3 reader kit 4 still 99/99, Level 2 20/20.
- Second reader (27 Dec 2026): the bihaba-serve reader (C++, `engines/kisi/kisi_reader.h`, `kisi_cek --spek 4.4`)
  passes kit 5 44/44, Level 2 4/4, and kit 4 with the overrides 99/99, Level 2 21/21, on Linux and macOS, with no
  open finding. It verifies every tensor of Inkling 2 Mini 4-bit written by `mlx_ke_kisi.py` (1855 tensors).
- Level 3 (27 Dec 2026, Apple M1 Max): the Inkling 2 engine of bihaba-serve 1.10.0 reading that file gives 64 of
  64 greedy tokens equal to its run from the MLX folder on four prompts (prose, chat, code, an image), with the
  engine state after every visit byte-identical.
- 4.4 became final on these results and Boy's approval of the text, as for 4.1 … 4.3.

## 9. Points decided (22 Dec 2026, by Boy's delegation to the drafter's recommendation)

1. Scope (approved 22 Dec 2026): `qmode` 2 … 4, affine `qbits` 1, family 4.
2. Global scale only in the multiply convention (`weight_scale_2`), stored in the `biases` field; the divide
   convention and MLX's own `global_scale` stay out of 4.4 (section 2.4).
3. Family 4 defined by reference to mlx-vlm 0.8.5's (pinned) `inkling2` model for the computation, with every value that
   changes the result in the profile (section 3.1), as family 3 was defined by its Hugging Face source.
4. Taken out (22 Dec 2026): the drafter in the checkpoint has no reference implementation (section 3.4). Decision
   rule set before the check: in 4.4 only if mlx-vlm's drafter loads these tensors; it does not.
5. Vision values stay in the embedded `config.json` (as for family 3 files with vision), now required for family 4
   files with `visual.*` (W06).
6. FP8 block-128 (DeepSeek, Qwen-FP8), ternary and kernel layouts stay out of 4.4.

## Appendix D. Changes from 4.3.4

Draft 1 (22 Dec 2026): sections 1 … 9.
Draft 2 (22 Dec 2026): reference reader and kit 5 (section 8); L05 replaces the L01 of draft 1 (L01 is the
layer-section size); `value_root` adds `qmode` for the float modes (section 5); points of section 9 decided; the drafter taken out of family 4 (sections 3.2 … 3.4, R06.6),
profile bytes 368 … 511 reserved as 0.
Final (27 Dec 2026): status line and section 8 only. No rule, rule ID, file layout, kit vector or reader behaviour
changes from draft 2; the kit manifest names the specification `4.4.0` instead of `4.4.0-draft2`.
