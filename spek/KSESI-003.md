# KSESI003 Session Format 1.0 (draft)

Status: **draft, published for comment; not final.** Magic `KSESI003`, version 1.
Text license: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Reference code and test vectors: Apache-2.0.
Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh.

A KSESI003 file holds the state of one conversation with one KISI model: the token history, the fixed-size
recurrent state of every Gated DeltaNet layer, the causal-convolution tail, and the key/value rows of every
attention layer. An engine that saves a session after token *N* and loads it later, in another process or on
another machine, continues with logits bit-identical to an engine that never stopped (same build, same working
type).

Why a separate format: in a hybrid model most layers keep a state whose size does not depend on context length
(KISI-FORMAT 4.2, section 11; for Qwen3.5-0.8B, 18 of 24 layers). Only the attention layers grow per token. A
session file for such a model is therefore small and cheap to write: 20.2 MB of fixed state for Qwen3.5-0.8B,
plus 6,144 values per token, about 4 times less than a pure transformer of the same width at long context.
KSESI003 stores each part with its exact shape, so a reader can map it straight into GPU buffers.

## 1. Conventions

- MUST, MUST NOT, SHOULD, MAY are used as in RFC 2119.
- All integers are little-endian. Offsets are absolute. `align(x, a)` = the smallest multiple of `a` ≥ `x`.
- A file is **valid** when it satisfies every rule of section 7. A session file is untrusted input: a reader
  MUST NOT use a byte through an offset or size before the rule that bounds it has passed.

## 2. File layout

| Zone | Offset | Content |
| :--- | :--- | :--- |
| Header | 0 | 160 used bytes, rest of the 16,384-byte page zero |
| Token ids | 16384 | `n_ids` × u32 |
| Block table | `tab_off` = align(16384 + 4·n_ids, 8) | `n_blocks` × 64 bytes |
| Data zone | `data_off` (multiple of 16384) | blocks, each at a 16384-aligned offset |

The 16 KiB alignment matches the page size of Apple Silicon and the payload alignment of KISI model files, so
an engine can `mmap` the file and wrap every block as a no-copy GPU buffer.

### 2.1 Header

| Offset | Type | Field | Value |
| ---: | :--- | :--- | :--- |
| 0 | 8 bytes | magic | `KSESI003` |
| 8 | u32 | version | 1 |
| 12 | u32 | flags | 0 (reserved) |
| 16 | u32 | n_blocks | 1 … 4096 |
| 20 | u32 | n_layers | 1 … 256, equal to the model's layer count |
| 24 | u64 | pos | tokens already processed, ≤ 2²⁴ |
| 32 | u64 | n_ids | equal to `pos` |
| 40 | u64 | ids_off | 16384 |
| 48 | u64 | tab_off | align(ids_off + 4·n_ids, 8) |
| 56 | u64 | tab_bytes | 64 · n_blocks |
| 64 | u64 | data_off | multiple of 16384, ≥ tab_off + tab_bytes |
| 72 | u64 | file_size | size of the file in bytes |
| 80 | u64 | meta_hash64 | the model's meta-zone FNV-1a/64 (KISI-FORMAT 4.2, section 4) |
| 88 | 32 bytes | root | the model's root hash (minor 2 with hash_alg 1), else 32 zero bytes |
| 120 | 32 bytes | content_sha256 | section 2.4 |
| 152 | u64 | kv_capacity_hint | rows the writer had allocated per attention layer; a hint, MAY be 0 |
| 160 … 16383 | | reserved | zero |

### 2.2 Block table entry (64 bytes)

| Offset | Type | Field |
| ---: | :--- | :--- |
| 0 | u32 | layer (0 … n_layers − 1) |
| 4 | u32 | kind (section 3) |
| 8 | u32 | dtype (section 2.3) |
| 12 | u32 | ndim (1 … 4) |
| 16 | 4 × u32 | shape; dimensions past `ndim` are 0, the others ≥ 1 |
| 32 | u64 | offset (multiple of 16384, inside the data zone) |
| 40 | u64 | bytes = product(shape) × dtype size |
| 48 | 16 bytes | reserved, zero |

Blocks MUST NOT overlap. A writer SHOULD order the table by (layer, kind) and fill the gap after each block with
zero bytes up to the next 16 KiB boundary.

### 2.3 Data types

| Id | Name | Size | Allowed for |
| ---: | :--- | ---: | :--- |
| 0 | F32 | 4 | every kind |
| 1 | F16 | 2 | attention K/V only |
| 2 | BF16 | 2 | attention K/V only |
| 16 | F64 | 8 | every kind (reference engines) |

Recurrent state (kinds 1 and 2) MUST be F32 or F64: it is multiplied by the decay gate on every token, and
rounding it to 16 bits would change every later logit. K/V rows are written once and only read, so F16 or BF16
halves the file at a small, bounded cost; a writer that promises bit-identical continuation MUST store K/V in the
engine's working type.

### 2.4 Content hash

`content_sha256` = SHA-256 of (the 16,384-byte header with bytes 120 … 151 set to zero) ‖ (every byte from offset
16384 to the end of the file). A reader MUST check it before using any id or block. It detects truncation and
corruption; it is not an authenticity proof (anyone can recompute it). Authenticity comes from the model binding
(section 4) and from where the file was stored.

## 3. Block kinds

| Kind | Name | Layer kind | Shape | Meaning |
| ---: | :--- | :--- | :--- | :--- |
| 1 | delta_state | Gated DeltaNet | `[nv, dk, dv]` | the matrix memory S of every value head |
| 2 | conv_state | Gated DeltaNet | `[C, conv_k − 1]`, C = 2·nk·dk + nv·dv | the last conv_k − 1 inputs of the causal convolution, per channel |
| 3 | attn_k | attention | `[pos, kv_heads, head_dim]` | keys after q/k norm and RoPE |
| 4 | attn_v | attention | `[pos, kv_heads, head_dim]` | values |
| 5 | index_keys | (provisional) | | reserved for profile family 3 |
| 6 | index_tail | (provisional) | | reserved for profile family 3 |
| 7 | ple_conv | (provisional) | | reserved for profile family 3 |

`nv, nk, dk, dv, conv_k, kv_heads, head_dim` come from the model's profile (KISI-FORMAT 4.2, section 11). For
profile families 1 (Qwen3.5 hybrid) and 2 (Qwen3 dense), every DeltaNet layer has exactly one block of kind 1 and
one of kind 2, every attention layer one of kind 3 and one of kind 4 (none when `pos` = 0), and no other block
exists. Kinds 5 … 7 are reserved; a 1.0 reader MUST reject them for families 1 and 2.

Value layout inside each block is row-major in the order of its shape. `delta_state[h][i][j]` is the entry that
multiplies key component *i* and produces value component *j* of head *h*, so one step is
`S ← g·S + k ⊗ β(v − Sᵀk)` and the output is `Sᵀq`.

## 4. Binding to the model

A session is only meaningful with the model that produced it. `meta_hash64` and `root` bind it: a reader that
loads a session for a model MUST compare both with the model it has open (`root` is zero for models without a
root hash). This costs nothing at load time because both values are already in the model header; no weight is
re-read. For a signed minor-2 model the binding inherits the signature: a session can only be resumed on the
exact weights the author signed.

The binding does not cover the engine. Two engines with different kernels can produce different states from the
same tokens; a session written by one and resumed by another continues correctly but not bit-identically. An
engine MAY keep its own build fingerprint next to the session (the reference C engine does, in its KQSESI01
header) and SHOULD tell the user when it resumes a session written by another build.

## 5. Writing

1. Process tokens until `pos`. The history `ids` MUST be the full sequence that produced the state.
2. Write the file to a temporary name in the same directory, flush and `fsync` it, then rename it over the
   target (atomic replace). A reader never sees a half-written session.
3. Compute `content_sha256` last, over the final bytes.

The reference writer is `ref/ksesi_ref.py` (`write_session`, `write_atomic`).

## 6. Reading

1. Read the 16 KiB header. Check magic, version, flags, reserved bytes and `file_size` (E01 … E03).
2. Check the counts and zone offsets (E04), then `content_sha256` (E05).
3. Read the ids and the block table; check every entry (E06, E07).
4. With the model open: check the binding, the layer count, every id < vocab, and that the set of blocks is
   exactly the one section 3 requires, with the right shapes and dtypes (E08, E09).
5. Optionally scan every value for NaN and infinity (E10). An engine SHOULD do this when the file came from
   outside the machine.
6. Copy or map each block into the engine's state and set its position to `pos`. If the engine's KV capacity is
   smaller than `pos`, it MUST refuse the session rather than truncate it.

## 7. Validation rules

| Rule | Requirement |
| :--- | :--- |
| E01 | File ≥ 16384 bytes, magic `KSESI003`, version 1. |
| E02 | `flags` = 0 and header bytes 160 … 16383 are zero. |
| E03 | `file_size` equals the actual file size. |
| E04 | 1 ≤ n_layers ≤ 256, 1 ≤ n_blocks ≤ 4096, pos ≤ 2²⁴, n_ids = pos; ids_off = 16384, tab_off = align(ids_off + 4·n_ids, 8), tab_bytes = 64·n_blocks, data_off a multiple of 16384 with tab_off + tab_bytes ≤ data_off ≤ file_size. |
| E05 | `content_sha256` matches section 2.4. |
| E06 | Every block: layer < n_layers, kind known, dtype known, 1 ≤ ndim ≤ 4, used dimensions ≥ 1, unused dimensions and reserved bytes zero; no two blocks share (layer, kind). |
| E07 | Every block: bytes = product(shape) × dtype size, offset a multiple of 16384, offset ≥ data_off, offset + bytes ≤ file_size; attention blocks have shape[0] = pos; no two blocks overlap. |
| E08 | (with the model) meta_hash64 and root equal the model's; n_layers equals the model's; every id < vocab. |
| E09 | (with the model) the blocks are exactly those of section 3 for this model and `pos`, with the shapes of section 3; recurrent blocks are F32 or F64. |
| E10 | (value scan) no block holds NaN or infinity. |

A file that breaks any rule MUST be rejected as a whole. The error message SHOULD start with the rule id.

## 8. Conversion from the reference engine's session file

The reference C engine of bihaba-creator (`kisi_qwen35.c`, not yet released) writes `KQSESI01` files: a 48-byte header
(`magic, version 1, working-type size 4 or 8, engine fingerprint, pos, n_ids, checksum`), the ids, then per
layer either `conv_state` then `delta_state` or (when pos > 0) `attn_k` then `attn_v`, all in the working type,
with a non-cryptographic checksum over each write. `ksesi_ref.py from-kq` turns such a file into KSESI003 and
`to-kq` turns it back given the engine fingerprint.

Result in the container on 16 Dec 2026 (`kesesuaian/HASIL_2026-12-16.md`): for the three mini models and the
synthetic 0.8B-shaped model, full precision and Q8, float32 and float64 builds, sessions saved after 0, 1, 64 and
149 tokens (0 and 5 for 0.8B): KQSESI01 → KSESI003 → KQSESI01 is byte-identical in 56 of 56 cases, and resuming
from the converted file gives logits bit-identical to the run that never stopped, in 56 of 56 cases.

## 9. Sizes

Fixed part (F32) and growth per token (K and V together, values):

| Model | DeltaNet layers | Fixed state | Attention layers | Per token |
| :--- | ---: | ---: | ---: | ---: |
| Qwen3.5-0.8B | 18 | 20.2 MB | 6 | 6,144 values (12 KB in BF16) |
| Qwen4-35B-A3B | 30 | 66.2 MB | 10 | 10,240 values (20 KB in BF16) |

A 32,768-token session of Qwen3.5-0.8B with BF16 K/V is about 423 MB; a transformer of the same width that keeps
K/V in every layer needs about 1.6 GB for the same conversation.

## 10. Conformance

`kesesuaian/vektor_sesi/` holds 23 vectors (4 valid, 19 invalid, every rule E01 … E10 at least once), bound to
`kesesuaian/vektor/v1_qwen35.kisi4`. `kesesuaian/buat_vektor_sesi.py` regenerates them byte-identically and
`kesesuaian/jalankan_sesi.py` runs them against any reader (`--reader 'COMMAND {} {model}'`).

A session reader **conforms** when it accepts the 4 valid vectors and rejects the 19 invalid ones (E10 only if
it scans values). An engine **conforms for resume** when, for every model it supports, saving after token *N*
and resuming in a new process gives logits bit-identical to an uninterrupted run, for *N* = 0, 1, a multiple of
its prefill block, and the last token but one.

## 11. Future (roadmap 4.3)

- Kinds 5 … 7 for profile family 3, fixed when that profile is.
- Optional zstd compression per block, for sessions sent over the network.
- Incremental sessions: a file that stores only the K/V rows added since a parent session, named by the parent's
  `content_sha256`.
