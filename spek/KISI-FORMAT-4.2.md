# KISI Format Specification 4.2.0

Status: **final, 17 Dec 2026** (base text of 4.3.0, which is read together with it). Container `KISI0004`, `format_minor` 0, 1 and 2.
Text license: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Reference code and test vectors: Apache-2.0.
Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh.

KISI is a single-file container for neural network models: weights, tokenizer, special tokens, provenance and
license, multimodal front-end settings and architecture profile, in one memory-mappable file whose metadata is
checked before any weight byte is used.

Minor 2 adds what a model needs to be trusted and reproduced outside the lab that made it: a SHA-256 for every
tensor and one root hash over the whole model, an optional author signature (Ed25519), the original
configuration, tokenizer and chat-template files carried byte-exact, a self-test that lets any engine prove it
runs the model correctly, MLX-compatible 2 … 8-bit quantisation, and models split over several files.

This document replaces spec 4.1.0. Everything 4.1 defines keeps its meaning: a valid minor 0 or 1 file is valid
under 4.2 with the same contents. Every rule that can be checked mechanically has an identifier (`H01` … `V02`,
section 13) that the conformance kit uses.

## 1. Conventions

- MUST, MUST NOT, SHOULD, MAY are used as in RFC 2119.
- All integers are little-endian. `u32`/`u64` unsigned, `i32` two's complement, `f32`/`f64` IEEE 754.
- Every offset in the file is absolute (from byte 0 of the file).
- `align(x, a)` = the smallest multiple of `a` that is ≥ `x`.
- A file is **valid** when it satisfies every rule of section 13 for its `format_minor`. A reader MUST treat
  every file as untrusted and MUST NOT read any byte through an offset before the rule that bounds it passed.

## 2. Versioning and reader scope

2.1. The container is identified by magic `KISI0004` and `version` 4. Within version 4, `format_minor` adds
features without changing the meaning of anything defined by a lower minor. Minors 0, 1 and 2 are defined
here. A minor-*n* reader MUST reject files with a higher minor (rule H04), unless the file allows minor-*n*
readers through `compat_minor` (section 4.5).

2.2. This document is versioned `4.MINOR.PATCH`: `4` = container version, `MINOR` = highest `format_minor`
described + 0 … (4.2 describes minors 0, 1 and 2), `PATCH` = editorial fixes that do not change validity.

2.3. **Valid versus supported.** Validity is a property of the container. An engine may still be unable to run a
valid file (unknown profile family, a layer kind it does not implement, a dtype it has no kernel for). Such an
engine MUST report "unsupported" and MUST NOT report the file as corrupt. Conformance Level 1 (section 14) is
about validity only.

2.4. Writers SHOULD use the lowest minor that can hold the file's contents, so that older readers can open it.
Integrity fields, embedded files, the self-test, QPACK, shards and profile family 3 require minor 2.

## 3. File layout

```
0            16384                     payload_offset (multiple of 16384)            file_size
| header     | meta zone (sections)    | pad | payload: tensor data, 64-byte aligned |
```

- Header: exactly 16384 bytes (section 4).
- Meta zone: starts at 16384, `meta_bytes` long, protected by `meta_hash64` (section 4.3).
- Payload zone: starts at a multiple of 16384 at or after the end of the meta zone and ends exactly at the end
  of the file. In a sharded minor-2 model (section 18) the payload of the main file MAY be empty and tensor data
  lives in shard files with the same 16384-byte page discipline.

Rationale (informative): 16384 bytes is the virtual-memory page size of Apple Silicon and a multiple of the 4 KiB
page size elsewhere. The whole payload can therefore be memory-mapped and handed to a GPU API that requires
page-aligned, no-copy buffers, with no per-tensor copy at load time.

## 4. Header (16384 bytes)

| Offset | Field | Type | Rule |
| ---: | :--- | :--- | :--- |
| 0 | `magic` | 8 bytes | `KISI0004` |
| 8 | `version` | u32 | 4 |
| 12 | `format_minor` | u32 | 0, 1 or 2 (a later minor: section 4.5) |
| 16 | `n_layers` | u32 | 1 … 256 |
| 20 | `dim` | u32 | 32 … 16384, multiple of 32 |
| 24 | `heads` | u32 | ≥ 1 and divides `dim` |
| 28 | `num_experts` | u32 | ≤ 1024 |
| 32 | `expert_dim` | u32 | informative |
| 36 | `top_k` | u32 | ≤ `num_experts` |
| 40 | `vocab` | u32 | 1 … 2^20 |
| 44 | `n_tensors` | u32 | ≤ 65536 |
| 48 | `preset` | u32 | 0 free, 1 small, 2 medium, 3 large (informative) |
| 52 | `modal_mask` | u32 | bits: 1 text (MUST be set), 2 image in, 4 audio in, 8 audio out; ≤ 15 |
| 56 | `pad[2]` | 2 × u32 | 0 |
| 64 | `file_size` | u64 | equals the real file size |
| 72 | `meta_offset` | u64 | 16384 |
| 80 | `meta_bytes` | u64 | 1 … 256 MiB, inside the file |
| 88 | `meta_hash64` | u64 | FNV-1a/64 of the meta zone (4.3) |
| 96 | `payload_offset` | u64 | multiple of 16384, ≥ `meta_offset + meta_bytes` |
| 104 | `payload_bytes` | u64 | `payload_offset + payload_bytes == file_size` |
| 112 | `param_count` | u64 | informative |
| 120 | `sections[16]` | 16 × (u64 offset, u64 bytes) | section 4.2 |
| 376 | integrity fields | 112 bytes | minor 2: section 4.4; minor 0–1: all 0 |
| 488 | `compat_minor` | u32 | 0 in minor 0–2 files; section 4.5 |
| 492 | reserved | 15892 bytes | all 0 |

### 4.2 Section slots

| Slot | Section | Minor | Contents |
| ---: | :--- | :--- | :--- |
| 0 | tensors | 0 | tensor directory (section 5) |
| 1 | layers | 0 | layer table (section 6) |
| 2 | tokenizer | 0 | section 7; MAY be empty (bytes 0) in minor ≥ 1 |
| 3 | special_tokens | 0 | section 8 |
| 4 | provenance | 0 | section 9 |
| 5 | modality | 0 | section 10 |
| 6 | profile | 1 | section 11; MAY be absent (offset 0, bytes 0) |
| 7 | tensor_ext | 2 | section 5.5; required in minor 2 |
| 8 | files | 2 | section 17; MAY be absent |
| 9 | shards | 2 | section 18; MAY be absent |
| 10 | selftest | 2 | section 19; MAY be absent |
| 11–15 | — | — | MUST be 0 |

Every used slot MUST have `offset` a multiple of 8, and `[offset, offset + bytes)` inside the meta zone. Slots
not defined for the file's minor MUST be all zero (for a file of a later minor read under section 4.5, see there).
Sections MAY appear in any order inside the meta zone.

### 4.3 Meta hash

`meta_hash64` is FNV-1a 64 over the bytes `[meta_offset, meta_offset + meta_bytes)`:
`h = 0xcbf29ce484222325; for each byte b: h = (h XOR b) * 0x100000001b3 mod 2^64`.

The hash covers the meta zone only. It does not cover the header or the payload (section 15). In minor 2 the
SHA-256 root (4.4) covers all three; FNV-1a stays as a fast check for accidental damage.

### 4.4 Integrity fields (minor 2)

| Offset | Field | Type | Rule |
| ---: | :--- | :--- | :--- |
| 376 | `hash_alg` | u32 | 0 none, 1 SHA-256 |
| 380 | `flags` | u32 | 0 |
| 384 | `root` | 32 bytes | `hash_alg` 1: root hash (section 15); `hash_alg` 0: all 0 |
| 416 | `sig_alg` | u32 | 0 none, 1 Ed25519; 1 requires `hash_alg` 1 |
| 420 | `pad` | u32 | 0 |
| 424 | `signature` | 64 bytes | `sig_alg` 1: Ed25519 signature (section 15); `sig_alg` 0: all 0 |

With `hash_alg` 1 every tensor carries a SHA-256 in `tensor_ext` (5.5); with `hash_alg` 0 every such field is 0.

### 4.5 Forward compatibility (`compat_minor`)

`compat_minor` lets a file of a later minor stay readable by older readers when everything the later minor adds
can be ignored without changing the model.

- In a file with `format_minor` 0, 1 or 2, `compat_minor` MUST be 0 (rule H07).
- In a file with `format_minor` *n* ≥ 3, `compat_minor` is 0 or a minor *m* with 2 ≤ *m* < *n*. With 0, only readers
  of minor *n* or later may open the file.
- A writer MAY set *m* only when the file, read by the rules of minor *m* with the exceptions below, is valid and
  gives exactly the same tensors, values, layers, tokenizer and profile as when read by the rules of minor *n*.
  Additions that change how an existing tensor is decoded (a new dtype, a new layout, a new layer kind) rule this
  out. Additions that can be ignored (tensors with new names, sections in new slots, hints) do not.
- A reader of minor *r* that finds `format_minor` > *r* accepts the file only if 2 ≤ `compat_minor` ≤ *r* (rule H04).
  It then applies every rule of minor *r*, except that it does not check, and ignores, the section slots beyond
  those of minor *r*, the header fields `flags` and `pad` (4.4), and header bytes 492 … 16383. The meta hash (H11),
  the root (D02) and the signature (G02) are checked as usual. They cover the ignored bytes as well, so ignoring
  them does not weaken integrity.
- Such a reader treats the file as minor *r*. Its Level 2 output adds `format_minor` and `compat_minor`.

Rationale (informative): without this rule, every addition of a later minor, including those that change no value
(extra layers for speculative decoding, a stored prefix state, load-order hints), would make every existing
reader refuse the file.

## 5. Tensor directory

`n_tensors` entries of 160 bytes. The section size MUST equal `n_tensors × 160`.

| Offset | Field | Type | Rule |
| ---: | :--- | :--- | :--- |
| 0 | `name` | 96 bytes | 1 … 95 printable ASCII bytes (0x21 … 0x7E), then NUL, rest 0; unique in the file |
| 96 | `dtype` | u32 | section 5.1 |
| 100 | `ndim` | u32 | 1 … 4 |
| 104 | `shape[4]` | 4 × u64 | `shape[0]` outermost; each used dim 1 … 2^40; product ≤ 2^46; unused dims 0 |
| 136 | `offset` | u64 | multiple of 64, inside the payload zone |
| 144 | `bytes` | u64 | MUST equal the size computed from `dtype` and `shape` |
| 152 | `layer` | i32 | −1 = model-level tensor, else 0 … `n_layers − 1` |
| 156 | `pad` | u32 | 0 |

### 5.1 Data types

`n` = product of the shape, `cols` = last dimension.

| Code | Name | Bytes | Value of element *i* |
| ---: | :--- | :--- | :--- |
| 0 | F32 | 4n | IEEE binary32 |
| 1 | F16 | 2n | IEEE binary16 |
| 2 | BF16 | 2n | upper 16 bits of a binary32 |
| 3 | Q8_0 | n/32 × 34, `cols % 32 == 0` | per block of 32: f16 scale `s`, then 32 × i8 `q`; value `q × s` |
| 4 | Q4_0_QS | n/2, `cols % 32 == 0` | nibbles of a Q4_0 matrix (5.3) |
| 5 | Q4_0_SC | 2n | f16 scales of a Q4_0 matrix (5.3) |
| 6 | I32 | 4n | two's complement |
| 7 | U8 | n | unsigned |
| 8 | QPACK | n × bits / 8 (5.6) | minor 2 only: affine *b*-bit integer with group scale and bias (5.6) |

Q8_0 blocks are byte-identical to GGML `Q8_0`. Dtypes may be mixed freely in one file. Code 8 is unknown (rule T04)
in minor 0 and 1.

### 5.2 Tensor names

Names are case-sensitive. A reader MUST accept a valid file that contains tensor names it does not know and MAY
ignore those tensors. Profiles define the names an engine needs (appendix A).

### 5.3 Q4_0 matrices (structure of arrays)

A Q4_0 matrix `W` of shape `[r][c]` (any rank; `c` = last dim, multiple of 32) is stored as two tensors:

- `W.qs`, dtype Q4_0_QS, shape `[r][c]`, `r × c / 2` bytes. Byte *j* of group *g* holds element `32g + 2j` in its
  low nibble and element `32g + 2j + 1` in its high nibble.
- `W.sc`, dtype Q4_0_SC, shape `[r][c/32]`, one f16 scale per group of 32.

Value: `(nibble − 8) × scale`. Both siblings MUST exist, MUST carry those suffixes and shapes (rule T09).
Note: the nibble order differs from GGML `Q4_0` (low nibble = element *j*, high = *j* + 16); converting between the
two is a lossless byte permutation.

### 5.4 Overlap

Tensor byte ranges MAY overlap (used to alias an embedded block, section 6). Readers MUST NOT assume tensors are
disjoint; writers SHOULD NOT create overlaps for any other purpose.

### 5.5 Tensor extension table (minor 2)

Section `tensor_ext` holds one 48-byte record per tensor, in directory order. Its size MUST equal
`n_tensors × 48` (rule X01).

| Offset | Field | Type | Rule |
| ---: | :--- | :--- | :--- |
| 0 | `shard` | u32 | 0 = data in this file; *k* ≥ 1 = data in shard *k* (section 18) |
| 4 | `qmode` | u8 | 0 for every dtype except QPACK; 1 (affine) for QPACK |
| 5 | `qbits` | u8 | QPACK: 2, 3, 4, 5, 6 or 8; else 0 |
| 6 | `qgroup` | u16 | QPACK: 32, 64 or 128; else 0 |
| 8 | `scales` | u32 | QPACK: directory index of the scale tensor; else 0xFFFFFFFF |
| 12 | `biases` | u32 | QPACK: directory index of the bias tensor; else 0xFFFFFFFF |
| 16 | `sha256` | 32 bytes | `hash_alg` 1: SHA-256 of the tensor's bytes; `hash_alg` 0: all 0 |

For a tensor with `shard` *k* ≥ 1 the directory `offset` is relative to the start of shard file *k*, MUST be a
multiple of 64 and lie inside that shard's payload (rule F03).

### 5.6 QPACK (minor 2)

QPACK stores a matrix the way MLX `mx.quantize` (mode "affine") does, so MLX checkpoints convert by copying bytes.

- The tensor's `shape` is the logical shape; `cols` = last dimension, `rows` = product of the others.
  `cols % qgroup == 0` and `cols × qbits % 32 == 0` (rule Q02). Size: `rows × cols × qbits / 8` bytes.
- Each row is one continuous little-endian bit stream: element *j* of the row is the unsigned integer
  `q` in bits `[j·b, (j+1)·b)` of the row, where bit *k* of the stream is bit `k mod 8` of byte `⌊k/8⌋`.
  (This is the byte image of MLX's packed `uint32` words on a little-endian machine.)
- `scales` and `biases` are two distinct tensors of dtype F16, BF16 or F32 (the same dtype for both) with shape
  `shape[:-1] + [cols / qgroup]` (rule Q03). Element *j* of a row uses group `⌊j / qgroup⌋`.
- Value: `fl32(fl32(s × q) + b)`, where `s` and `b` are the group's scale and bias converted to f32, and `fl32`
  rounds to binary32 (round to nearest even). The two operations are separate; a fused multiply-add MUST NOT be
  used where it changes the result. This is exactly `mx.dequantize` computed in float32 (checked for all 54
  bit/group/dtype combinations, `bukti/mlx_ke_kisi_hasil.txt`). MLX's own output in bf16/f16 is that value rounded.
- Companion naming is free; writers SHOULD use `<name>.scales` and `<name>.biases` as MLX does.

Engines MAY keep QPACK packed in memory and dequantise inside the kernel; the definition above fixes only the
value.

## 6. Layer table

`n_layers` entries of 48 bytes. The section size MUST equal `n_layers × 48`.

| Offset | Field | Type | Rule |
| ---: | :--- | :--- | :--- |
| 0 | `kind` | u32 | minor 0: 1 kisi3, 2 delta, 3 attention, 4 eq_moe; minor 1 adds 5 qdelta, 6 qattn |
| 4 | `dim` | u32 | equals header `dim` |
| 8 | `heads` | u32 | ≥ 1 |
| 12 | `num_experts` | u32 | ≤ 1024 |
| 16 | `expert_dim` | u32 | informative |
| 20 | `top_k` | u32 | ≤ `num_experts` |
| 24 | `window` | u32 | attention window, 0 = full |
| 28 | `pad` | u32 | 0 |
| 32 | `block_offset` | u64 | kind 1: multiple of 16384, inside the payload; other kinds: 0 |
| 40 | `block_bytes` | u64 | kind 1: ≥ 512, inside the payload; other kinds: 0 |

Kind 1 embeds a complete KISI0003 block (its own specification). Kinds 5 and 6 are the Qwen-style gated
DeltaNet and gated GQA attention layers; their tensors and math are fixed by the profile (section 11).

## 7. Tokenizer

Header (88 bytes): `kind` u32 (0 byte, 1 BPE, 2 unigram), `n_entries` u32 (minor 0–1: MUST equal `vocab`;
minor 2: 1 … `vocab`, for models whose output layer is padded beyond the tokenizer), `n_merges` u32
(MUST be 0 unless BPE), `byte_fallback` u32 (0 or 1), `teacher` 64 bytes (NUL-terminated name of the reference
tokenizer, informative), `teacher_hash64` u64 (informative).

Then `n_entries` entries `{u16 len ≥ 1, f32 score, len bytes}`, then `n_merges` pairs `{u32 a, u32 b}` with
`a, b < n_entries`. The section MUST end exactly after the last merge. For kind 0, entry *i* MUST be the single byte
*i*. For BPE, merge *r* produces token id `n_entries − n_merges + r`.

In minor ≥ 1 the tokenizer section MAY be empty; the file then carries no tokenizer.

## 8. Special tokens

Entries of 64 bytes (section size a multiple of 64): `role` u32, `id` i32, `text` 56 bytes NUL-terminated.
`role` is 1 … 19 (below); `id` is −1 … `vocab − 1`; when `id` is −1 the text MUST be non-empty (a marker
recognised by text only).

Roles: 1 bos, 2 eos, 3 pad, 4 unk, 5 image_begin, 6 image_end, 7 audio_begin, 8 audio_end, 9 tool_call_begin,
10 tool_call_end, 11 tool_result_begin, 12 tool_result_end, 13 turn_system, 14 turn_user, 15 turn_assistant,
16 turn_end, 17 think_begin, 18 think_end, 19 interrupt.

## 9. Provenance card

UTF-8 JSON text of one object, no NUL byte. Writers SHOULD include `license` (SPDX identifier of the weights),
`name`, the sources of weights and data with their licenses, and attribution required by those licenses. The card
is covered by the meta hash, so it travels with the weights and cannot be changed silently.

In minor 2 the card is machine-readable (rule P02):

| Key | Type | Rule |
| :--- | :--- | :--- |
| `license` | string | required, non-empty; SPDX license expression of the weights, e.g. `Apache-2.0` |
| `creator` | string | optional, non-empty |
| `data` | list | optional; each item `{name, license}`, both non-empty strings (training or calibration data) |
| `signing` | object | present exactly when `sig_alg` is 1: `{alg: "ed25519", public_key: 64 lowercase hex, signer: non-empty}` |

Other keys are free. Readers MUST NOT treat the card as proof of anything unless the file is signed by a key the
reader already trusts (section 15).

## 10. Modality (128 bytes)

Sixteen u32 fields, then sixteen reserved u32 that MUST be 0.

| Index | Field | Checked when bit set |
| ---: | :--- | :--- |
| 0–3 | `vis_channels`, `vis_patch`, `vis_grid_max`, `vis_in_dim` | 2: channels 1 or 3; patch 4 … 32; grid 1 … 256; `in_dim = patch² × channels + 2` |
| 4–9 | `ai_sample_rate`, `ai_n_mel`, `ai_win`, `ai_hop`, `ai_frames_per_token`, `ai_in_dim` | 4: rate 8000 … 48000; mel 16 … 256; 1 ≤ hop ≤ win ≤ 4096; frames 1 … 16; `in_dim = n_mel × frames` |
| 10–15 | `ao_kind`, `ao_sample_rate`, `ao_n_mel`, `ao_n_codebook`, `ao_codebook`, `ao_frame_rate` | 8: kind 1 (mel) or 2 (codec); rate 8000 … 48000; frame rate 1 … 1000; mel 16 … 256 when kind 1; codebooks 1 … 32 of size 2 … 65536 when kind 2 |

## 11. Architecture profile (minor 1 and 2)

The profile carries hyper-parameters that do not fit the header. It starts with `family` u32 and `version` u32.
A file with an unknown family is valid; its profile bytes are opaque to readers that do not know the family.

Families 1 (Qwen3.5 hybrid: gated DeltaNet + gated attention) and 2 (Qwen3 dense attention), version 1, are 256
bytes: 24 × u32 then 3 × f64 then zero bytes to 256:

`family, version, n_layers, dim, ffn, vocab, heads, kv_heads, head_dim, rot_dim, nk, nv, dk, dv, conv_k, tie,
norm_plus_one, angle_f32, has_tokenizer, max_context, bos_id, eos_id, attn_plain, pad0, eps, eps_l2, rope_theta`

Rules: `n_layers`, `dim`, `vocab`, `heads` equal the header; `tie`, `norm_plus_one`, `angle_f32`, `has_tokenizer`,
`attn_plain` are 0 or 1; `pad0` is 0; `has_tokenizer` is 1 exactly when the tokenizer section is non-empty;
`bos_id`/`eos_id` are 0xFFFFFFFF when absent.

Meaning (informative, normative in the profile's engine notes): `tie` = output head reuses `emb`;
`norm_plus_one` = RMSNorm scales by `(1 + w)`; `angle_f32` = RoPE angle `f32(pos) × inv_freq` in f32;
`attn_plain` = attention without output gate (family 2). Tensor names: appendix A.2.

Family 3 (`qwen_moe_hybrid`, version 1, **provisional**: may change until the first public model uses it; minor 2
only) describes hybrid DeltaNet/attention models with mixture-of-experts feed-forward layers and the extra
modules of the Qwen4 line. It is 512 bytes: the 120-byte family-1 layout above (all its rules apply), zero bytes to
offset 128, then:

`num_experts, top_k, moe_ffn, shared_ffn, norm_topk, hc_count, hc_lowrank, ple_dim, ple_conv_k, ngram_size,
heads_per_ngram, ix_heads, ix_kv_heads, ix_head_dim, ix_budget, ix_compress` (16 × u32), `ngram_vocab_base` u64,
`output_gate` u32, `pad1` u32, `ple_layers` 32 bytes (bit *i* = layer *i* has a PLE branch), `mrope0, mrope1,
mrope2` (3 × u32), then zero bytes to 512.

Rules (R04): `num_experts` and `top_k` equal the header, `1 ≤ top_k ≤ num_experts`, `moe_ffn ≥ 1`, `norm_topk`
and `output_gate` 0 or 1, `pad1` 0, no `ple_layers` bit at or above `n_layers`, and when `ix_heads > 0` both
`ix_compress` and `ix_head_dim` are ≥ 1. Shared experts are absent when `shared_ffn` is 0; hyper-connections
when `hc_count` is 0; the indexer when `ix_heads` is 0; the n-gram embedding when `ngram_size` is 0.

Note: this unifies two diverging 4.0 drafts. One draft had `pad0[2]` and only family 1; this spec adopts the later
draft (`attn_plain` at index 22, then `pad0`), which reads every file written by the earlier one identically,
because the earlier draft always wrote 0 there.

## 12. Values and digests

12.1. The value of every element is defined exactly by sections 5.1, 5.3 and 5.6 and is an f32 (Q8_0 and Q4_0
products are exact in f32; QPACK rounding is fixed by 5.6). Two conforming readers MUST produce bit-identical f32
values.

12.2. **Value digest** of a tensor = FNV-1a 64 over its values written as f32 little-endian, in element order.
For a Q4_0 matrix the digest is over the dequantised matrix (computed from `.qs` with `.sc`). I32 and U8 values
are converted to f32. For QPACK the digest is over the values of 5.6. The raw digest = FNV-1a 64 over the tensor's
bytes.

12.3. The tensor SHA-256 of 5.5 is over the tensor's bytes as stored (`bytes` bytes at `offset`), not its values.

## 13. Validation rules

A reader MUST check every rule below before using the bytes they protect, and MUST reject a file that breaks any.
D03 is the exception: it reads every weight byte, so a reader MAY run it in a separate verify mode (for example once
after download) instead of at every load. A reader that loads without D03 MUST NOT claim the weights were checked.

| ID | Rule |
| :--- | :--- |
| H01 | file is at least 16384 bytes |
| H02 | magic is `KISI0004` |
| H03 | version is 4 |
| H04 | `format_minor` ≤ highest minor the reader implements (a 4.2 reader: 2), or, for a later minor, 2 ≤ `compat_minor` ≤ that minor (4.5) |
| H05 | `file_size` equals the real size (catches truncated downloads) |
| H06 | header ranges of section 4 (`n_layers`, `dim`, `heads`, experts, `vocab`, `n_tensors`, `preset`, `modal_mask`) |
| H07 | header padding 0; minor 0–1: bytes 376 … 16383 are 0; minor 2: `flags`, `pad` and bytes 488 … 16383 (`compat_minor` included) are 0; read under 4.5: `flags`, `pad` and bytes 492 … 16383 are not checked |
| H08 | meta zone at 16384, size 1 … 256 MiB, inside the file |
| H09 | payload zone 16384-aligned, after the meta zone, ending at `file_size` |
| H10 | section slots (4.2): used slots 8-aligned inside the meta zone, slots not defined for the minor 0 (not checked under 4.5), required slots present |
| H11 | `meta_hash64` matches |
| T01 | tensor section size = `n_tensors × 160` |
| T02 | names: non-empty, printable ASCII, NUL-terminated, zero after NUL |
| T03 | names unique |
| T04 | dtype known for the minor (QPACK only in minor 2), pad 0 |
| T05 | `ndim` 1 … 4, unused dims 0 |
| T06 | `bytes` equals the size from dtype and shape (QPACK: Q02); dims ≤ 2^40, product ≤ 2^46 |
| T07 | data 64-aligned and inside the payload zone (shard 0) |
| T08 | `layer` is −1 … `n_layers − 1` |
| T09 | Q4_0 siblings `.qs`/`.sc` present with matching shapes |
| L01 | layer section size = `n_layers × 48` |
| L02 | layer kind known for the minor, pad 0 |
| L03 | layer `dim` = header `dim`, `heads` ≥ 1, experts and `top_k` in range |
| L04 | embedded block only for kind 1, 16384-aligned, inside the payload, ≥ 512 bytes |
| K01 | tokenizer present (minor 0) and at least 88 bytes |
| K02 | tokenizer header: known kind, `n_entries == vocab` (minor 2: 1 … `vocab`), `byte_fallback` 0/1, `teacher` NUL-terminated, merges only for BPE |
| K03 | entries well formed; byte tokenizer entry *i* is byte *i* |
| K04 | merge table length exact, merge ids < `n_entries` |
| S01 | special token section size multiple of 64 |
| S02 | role 1 … 19, id −1 … `vocab − 1`, text NUL-terminated, non-empty when id is −1 |
| P01 | provenance is a UTF-8 JSON object without NUL |
| M01 | modality section is 128 bytes, reserved words 0 |
| M02 | image fields valid when bit 2 is set |
| M03 | audio-in fields valid when bit 4 is set |
| M04 | audio-out fields valid when bit 8 is set |
| R01 | profile at least 8 bytes |
| R02 | known family: 256 bytes, version 1, reserved bytes 0 |
| R03 | known family: matches the header, flags 0/1, `has_tokenizer` matches the tokenizer section |
| R04 | family 3: extension fields of section 11 valid |
| X01 | minor 2: `tensor_ext` size = `n_tensors × 48` |
| Q01 | QPACK: `qmode` 1, `qbits` ∈ {2,3,4,5,6,8}, `qgroup` ∈ {32,64,128} |
| Q02 | QPACK: `cols % qgroup == 0`, `cols × qbits % 32 == 0`, `bytes` = `rows × cols × qbits / 8` |
| Q03 | QPACK: `scales` and `biases` are two other tensors, same dtype F16/BF16/F32, shape `shape[:-1] + [cols/qgroup]` |
| Q04 | non-QPACK tensor: `qmode`, `qbits`, `qgroup` 0, `scales` and `biases` 0xFFFFFFFF |
| D01 | `hash_alg` 0 or 1; `hash_alg` 1: every tensor has a non-zero SHA-256; `hash_alg` 0: `root` and every tensor SHA-256 are 0 |
| D02 | `hash_alg` 1: `root` equals the root computed by section 15 |
| D03 | `hash_alg` 1, verify mode: every tensor's bytes hash to its SHA-256 (section 15) |
| G01 | `sig_alg` 0 or 1; 1 requires `hash_alg` 1; `sig_alg` 1 ⇔ provenance has `signing`; unused signature bytes 0 |
| G02 | `sig_alg` 1: the Ed25519 signature verifies with `signing.public_key` |
| P02 | minor 2: provenance keys of section 9 well formed |
| C01 | files: count 1 … 1024, pad 0, names valid and unique, data 8-aligned inside the section, no overlap |
| C02 | files: each file's SHA-256 matches |
| C03 | files: `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json` are UTF-8 JSON objects; `*.jinja` is UTF-8 |
| F01 | shards: section size = 32 + 160 × count, count 1 … 4096, names valid and unique, sizes consistent |
| F02 | shards: every shard file exists next to the main file, has the recorded size and header SHA-256, and its header matches |
| F03 | a tensor's `shard` exists and its data is 64-aligned inside that shard's payload |
| V01 | selftest: UTF-8 JSON object, `version` 1, cases well formed |
| V02 | selftest: one `top` list per greedy token, each ≥ 2 pairs, sorted descending, first = greedy token; all ids < `vocab` |

## 14. Conformance levels

- **Level 1 (container):** accepts every valid vector and rejects every invalid vector of the conformance kit for
  the minors the reader claims.
- **Level 2 (values):** for every valid vector, produces the shapes, dtypes, layers and value digests recorded
  in the kit's `MANIFEST.json`.
- **Level 3 (engine):** passes the file's own self-test (section 19) for a profile it runs, or an external golden
  vector set (logits for fixed prompts).

Level 1 for minor 2 includes the verify-mode vectors (rule D03); a reader that never verifies payload hashes claims
"Level 1 without verify".

The kit lives in `kesesuaian/` next to this document (kit version 3: 135 vectors, 15 valid, 120 invalid). A
reader claims conformance as, for example, "KISI 4.2 Level 2, minors 0–2".

## 15. Integrity and signature

15.1. **Minor 0–1** (informative). The meta zone is protected by FNV-1a/64 and truncation by H05. FNV-1a detects
accidental corruption; it is not cryptographic. The header outside the meta zone and the payload are not protected.

15.2. **Root hash (minor 2, `hash_alg` 1).** `root = SHA-256(H ‖ M)` where `H` is the 16384-byte header with bytes
384 … 487 (`root`, `sig_alg`, `pad`, `signature`) replaced by zeros, and `M` is the meta zone. Because `M` holds
`tensor_ext`, which holds the SHA-256 of every tensor, and the shard records, which hold the SHA-256 of every shard
header, the root commits to every byte of the model, including shards and embedded files. Checking the root (D02)
reads only the header and meta zone, so it costs microseconds at load time. Checking the weights (D03) can be done
lazily, per tensor, in parallel, or once after download.

15.3. **Signature (`sig_alg` 1).** `signature = Ed25519-Sign(secret, "KISI0004 root v1" ‖ root)` (RFC 8032; the
16-byte ASCII tag, then the 32-byte root). The public key is in the provenance card (`signing.public_key`), which
is inside the root. A valid signature proves that the holder of that key produced exactly this model. It does not
prove who that is: a reader MUST compare the public key with one it already trusts (published by the author, for
example on the model's home page) before showing the signer as verified. Anyone can re-sign a modified file with
their own key; that is visible, because the key changes.

15.4. What is still not protected: nothing in a minor-2 file with `hash_alg` 1, provided D02 and D03 pass. Files with
`hash_alg` 0 have the 4.1 level of protection.

## 16. Canonical writer layout (informative)

Writers SHOULD place sections in slot order, each 8-aligned, tensors in directory order each 64-aligned, the
payload at `align(16384 + meta_bytes, 16384)`, and SHOULD zero all padding. The reference writer
(`ref/kisi_ref.py`) produces byte-identical files for identical inputs (signatures included, since Ed25519 is
deterministic). Minor-2 writers compute, in order: tensor SHA-256 values, the meta zone and `meta_hash64`, the root,
then the signature.

## 17. Embedded files (minor 2)

Section `files` carries files the model was published with, byte-exact, so that nothing needed to run or audit
the model lives outside it: `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`,
the chat template (`chat_template.jinja`), a model card, a license text.

Layout: `count` u32 (1 … 1024), `pad` u32 (0), then `count` records of 144 bytes:

| Offset | Field | Type | Rule |
| ---: | :--- | :--- | :--- |
| 0 | `name` | 96 bytes | printable ASCII, no `\`, `/`-separated parts none of which is empty, `.` or `..`; NUL-terminated, rest 0; unique |
| 96 | `offset` | u64 | relative to the start of the section, multiple of 8, ≥ `8 + 144 × count` |
| 104 | `bytes` | u64 | data inside the section; files MUST NOT overlap |
| 112 | `sha256` | 32 bytes | SHA-256 of the file's bytes (rule C02, checked at load) |

When both the tokenizer section and an embedded `tokenizer.json` exist they MUST describe the same tokenizer;
engines SHOULD prefer the embedded file for exact compatibility with the original tokenizer library. Readers MUST
NOT write embedded files to disk under their recorded names without sanitising the path.

## 18. Shards (minor 2)

A model larger than one convenient file is split into a main file (header, meta zone, optionally some tensors) and
shard files `<stem>-NNNNN-of-NNNNN.kisi4s` in the same folder.

Section `shards`: 32-byte header `{count u32 (1 … 4096), pad u32 (0), set_id 16 bytes, reserved 8 bytes (0)}`,
then `count` records of 160 bytes, record *k* describing shard *k* (1-based):

| Offset | Field | Type | Rule |
| ---: | :--- | :--- | :--- |
| 0 | `name` | 96 bytes | printable ASCII without `/` or `\`, ends in `.kisi4s`, NUL-terminated, rest 0, unique |
| 96 | `file_size` | u64 | real size of the shard file, ≥ 16384 |
| 104 | `payload_offset` | u64 | 16384 |
| 112 | `payload_bytes` | u64 | `file_size − 16384` |
| 120 | `reserved` | u64 | 0 |
| 128 | `header_sha256` | 32 bytes | SHA-256 of the shard's first 16384 bytes |

Shard file header (first 16384 bytes): `magic` "KISISHD1", `version` u32 4, `minor` u32 (the main file's `format_minor`), `index` u32 (= *k*),
`count` u32, `file_size` u64, `payload_offset` u64 (16384), `payload_bytes` u64, `set_id` 16 bytes, then zeros to
16384. Its payload holds tensor data, 64-aligned, like the main payload.

The shard header ties a shard to its model (`set_id`, `index`, `count`) so that shards of different models or
versions cannot be mixed; the shard's data is covered by the tensor SHA-256 values. Writers SHOULD derive
`set_id` from the content, e.g. the first 16 bytes of `SHA-256("KISI set" ‖ all tensor SHA-256 values)`.

## 19. Self-test (minor 2)

Section `selftest` is a UTF-8 JSON object with `"version": 1` and up to three lists. It lets any engine prove,
without outside files, that it runs this model the way its author did.

- `tokenize`: `[{"text": …, "ids": [...]}]`. Encoding `text` without adding special tokens MUST give exactly `ids`.
- `chat`: `[{"messages": [{"role": …, "content": …}], "add_generation_prompt": bool, "text": …}]`. Rendering
  `messages` with the model's chat template MUST give exactly `text`.
- `generate`: `[{"input_ids": [...], "greedy_ids": [...], "top": [[[id, logit], ...], ...], "min_margin": x,
  "atol": y}]`. `top[k]` lists the reference's highest logits at step *k* (at least two, sorted descending, the
  first being `greedy_ids[k]`).

Pass criteria for `generate` (Level 3). The engine processes `input_ids`, then at each step *k* is fed
`greedy_ids[0 … k−1]` (teacher forcing), and produces logits *z*. Let `margin_k = top[k][0].logit − top[k][1].logit`.

1. If `margin_k ≥ min_margin`, the engine's arg-max at step *k* MUST equal `greedy_ids[k]`.
2. For every pair `[id, logit]` in `top[k]`, `|z[id] − logit| ≤ atol`.

Steps whose reference margin is below `min_margin` are near-ties; their token may differ, but their logits are
still compared. Writers SHOULD choose `atol` from the difference between two independent correct implementations
(for example the official float32 code against a float64 reference) and SHOULD include at least one prompt that
uses the chat template.

## Appendix A. Tensor names

### A.1 Minor 0 engine (informative; see 4.0 engine notes)

`tok_emb [vocab][D]`, `norm_akhir.g [D]`, `out.W [vocab][D]`; per layer L: `blk.L.norm1.g`, `blk.L.norm2.g`,
`blk.L.delta.{qkv,ab,o}.W`, `blk.L.delta.ab.b`, `blk.L.attn.{q,k,v,o}.W`, `blk.L.ffn.{gate,up,down}.W`;
image `vis.W [D][vis_in_dim]`, `vis.b [D]`; reserved `aud.*`, `aud_out.*`.

### A.2 Profile families 1 and 2

Model level (layer −1): `emb [vocab][D]`, `norm_akhir [D]`, `kepala [vocab][D]` (absent when `tie` = 1),
`rope.inv_freq [rot_dim/2]` (F32, computed in f32 as `1 / theta^(2i/rot_dim)`).

Per layer *i* (layer *i*): `Li.n1`, `Li.n2`, `Li.ffn_gate`, `Li.ffn_up`, `Li.ffn_down`; kind 5 adds `Li.qkv`, `Li.z`,
`Li.b`, `Li.a`, `Li.konv [C][conv_k]`, `Li.dt_bias`, `Li.A_log`, `Li.gn`, `Li.keluar`; kind 6 adds `Li.q`, `Li.k`,
`Li.v`, `Li.o`, `Li.qn`, `Li.kn`.

Mapping from Hugging Face names (prefix `model.language_model.` or `model.`): `layers.i.input_layernorm` → `n1`,
`post_attention_layernorm` → `n2`, `mlp.{gate,up,down}_proj` → `ffn_{gate,up,down}`,
`linear_attn.{in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, conv1d, dt_bias, A_log, norm, out_proj}` →
`{qkv, z, b, a, konv, dt_bias, A_log, gn, keluar}`, `self_attn.{q,k,v,o}_proj` → `{q,k,v,o}`,
`self_attn.{q,k}_norm` → `{qn,kn}`.

### A.3 Profile family 3 and MLX checkpoints (informative)

Family 3 is provisional and does not yet fix tensor names. Converters from MLX SHOULD keep MLX names
(`model.layers.N.mlp.switch_mlp.{gate,up,down}_proj` with experts as the leading dimension,
`model.layers.N.mlp.shared_expert.*`, companions `.scales` and `.biases`) and store quantised weights as QPACK, so
the conversion is a byte copy that `bukti/mlx_ke_kisi_cek.py` can check.

## Appendix B. Changes from 4.1.0

- Minor 2: integrity fields in the header (4.4), tensor extension table (5.5), QPACK (5.6), machine-readable
  provenance and signing (9), profile family 3 (11), root hash and Ed25519 signature (15), embedded files (17),
  shards (18), self-test (19).
- Tokenizer `n_entries` may be smaller than `vocab` in minor 2 (K02).
- New rules R04, X01, Q01–Q04, D01–D03, G01–G02, P02, C01–C03, F01–F03, V01–V02; H04, H07, H10, T04 extended.
- Verify mode (D03) and Level 3 self-test criteria (14, 19).
- Forward compatibility: `compat_minor` at header offset 488 (4.5); H04, H07, H10 and the shard header `minor`
  follow it.
- Kit version 3. The 4.1 vectors are unchanged except `n_H04_1`, which now uses minor 3. Kit version 3 adds eight
  minor-2 vectors for section 4.5 and leaves the other 127 byte-identical.

## Appendix C. Changes from 4.0.0 (from spec 4.1)

- Normative English text; one rule list with identifiers; conformance levels.
- Unified minor-1 profile (section 11, attn_plain) and family 2.
- Validation is the union of the two existing validators; readers that skipped checks (see the kit's results)
  must add them.
- "Valid versus supported" (2.3); unknown tensor names and unknown profile families are explicitly valid.
- Overlap rule (5.4) and value digest (12.2) written down.
