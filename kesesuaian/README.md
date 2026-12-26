# KISI conformance kit (spec 4.2.0, kit version 3)

Apache-2.0. Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh.

```
python3 -I buat_vektor.py vektor                     # rebuild the 135 vectors (byte-identical on every machine)
python3 -I jalankan.py vektor \
    --reader "mine=./my_reader check {}" \
    --verify "mine=./my_reader verify {}" \
    --dump   "mine=./my_reader dump {}"               # --verify for rule D03, --dump for Level 2
```

- `vektor/MANIFEST.json`: one entry per vector: `valid`, the rule it breaks (`rule`, see spec section 13),
  the format_minor it targets, `shards` (extra files that belong to it), `mode` (`check` or `verify`), and for
  valid files the expected dump (shapes, dtypes, layers, value digests).
- 15 valid vectors. Minor 0–1 (9): every dtype with special values (±inf, −0, f16 subnormals), Q4_0 pairs, rank 3
  and 4, BPE with merges, all modality bits, profiles of families 1 and 2, an unknown tensor name, a 95-byte name,
  an unknown profile family, minor 1 without profile. Minor 2 (5): plain, QPACK in 12 bit/group/dtype
  combinations plus rank 3 experts, signed with digests, embedded files and a self-test, sharded over 3 files,
  profile family 3 with MoE tensors in MLX naming, and a format_minor 3 file with `compat_minor` 2
  (spec 4.5) whose unknown sections and header bytes a 4.2 reader ignores.
- 120 invalid vectors, each breaking exactly one rule; together they cover all 58 rules. When the broken byte is
  in the meta zone the meta hash (and in minor 2 the root and signature) is recomputed, so the reader must catch
  the real rule and not only the hash.
- Minor-2 vectors are signed with a published test key (`vektor42.TEST_KEY`). Never trust that key for anything.
- Vectors with `mode: verify` (rule D03) are run with the `--verify` command; without one they are reported as
  skipped.
- A reader is any command that exits 0 to accept and non-zero to reject. Results are reported per format_minor.
  A reader that rejects a whole minor it does not implement is shown as OUT OF SCOPE.
- `adaptor/periksa_c.c`: wraps an existing C validator (`kisi4_periksa` of the reference C engine bihaba-creator, not yet released) for the runner; use it
  as a pattern for your own C reader.
- Level 3 (engine output): the self-test inside a minor-2 file (spec section 19). Example models with float64
  reference logits and embedded-state tests are in [`../contoh/`](../contoh/README.md).
- Kit version 2 → 3: eight new minor-2 vectors for `compat_minor` (spec 4.5): `v2_compat3`, `n2_H04_2` … `n2_H04_4`,
  `n2_H07_3`, `n2_T04_2`, `n2_H11_1`, `n2_D02_3`. The other 127 are byte-identical.
- Kit version 1 → 2: every 4.1 vector is byte-identical except `n_H04_1`, which now uses minor 3 (minor 2 is no
  longer "newer than the reader").

## Session vectors (KSESI003)

`vektor_sesi/` holds 23 session files bound to `vektor/v1_qwen35.kisi4`: 4 valid, 19 invalid, every rule
E01 … E10 of `spek/KSESI-003.md`. Run them with

```bash
python3 -I jalankan_sesi.py                                   # reference reader (ref/ksesi_ref.py)
python3 -I jalankan_sesi.py --reader 'my_reader {} {model}'   # your reader; --no-verify skips E10
```

`buat_vektor_sesi.py` regenerates them byte-identically.

## 4.4 vectors (kit version 5)

`vektor44/` holds 44 vectors for a 4.4 reader (format_minor 4), built from `spek/KISI-FORMAT-4.4.md` (4.4.0,
final 27 Dec 2026; the vectors are byte-identical to draft 2): 4 valid, 40 invalid. They cover the QPACK float modes nvfp4 / mxfp4 / mxfp8 with U8 scale
bytes and nvfp4 global scales (Q01, Q03, Q05), affine 1-bit, layer kind 7 (L02, L05), profile family 4
`inkling2_loop` (R02, R06) and `compat_minor` with minor 4 additions (H07).

```
python3 -I buat_vektor44.py vektor44 vektor43        # rebuild (byte-identical); also checks kit 4 under 4.4
python3 -I jalankan.py vektor44 --reader "mine=./my_reader check {}" --dump "mine=./my_reader dump {}"
python3 -I jalankan.py vektor43 --override vektor44/MANIFEST.json --reader "mine=./my_reader check {}" ...
```

- A 4.4 reader runs kit 4 with `--override vektor44/MANIFEST.json`: `n3_H04_1` and `n3_H04_2` become valid,
  `v3_compat4` becomes H07 (a minor 4 file is read natively), and `v3_compat4_profile2` loses `format_minor` and
  `compat_minor` from its dump. `buat_vektor44.py` stops if any other kit-4 vector changes.
- Reference reader: `python3 -I ../ref/kisi_ref.py check FILE --spek 4.4`.
- The builder computes every float-mode value twice (numpy and pure Python) and stops on any difference. The
  values against MLX itself: `../bukti/mlx_fp_cek.py` (needs MLX).

## 4.3 vectors (kit version 4, final 17 Dec 2026)

`vektor43/` holds 97 vectors for a 4.3 reader (format_minor 3): 19 valid, 78 invalid. They cover profile version 2
(rules R02 and R05: RoPE type and YaRN fields, mrope, EOS list, sampling defaults with NaN as "unset", MTP layer
indices `mtp.layers.<i>.` exactly 0 … mtp_layers − 1), strict JSON in minor-3 cards and self-tests (J01 byte order
mark, NaN/Infinity, numbers infinite as a double including a 400-digit integer, duplicate key, lone surrogate; J02
null; J03 integers written as 1.0, 2e0 or true), the minor-3 header (H07, H10, H04 for minors 4 and 5, T04) and
minor-4 files with `compat_minor` 3 (one with a version 2 profile).

```
python3 -I buat_vektor43.py vektor43 vektor          # rebuild (byte-identical); also checks kit 3 under 4.3
python3 -I jalankan.py vektor43 --reader "mine=./my_reader check {}" --dump "mine=./my_reader dump {}"
python3 -I jalankan.py vektor --override vektor43/MANIFEST.json --reader "mine=./my_reader check {}" ...
```

- The 4.2 kit in `vektor/` stays byte-identical. A 4.3 reader runs it with `--override`: two vectors change their
  verdict (`n2_H04_1`, a plain minor 3 file, becomes valid; `v2_compat3` becomes invalid, because a minor 3 file
  is now read natively), seven are still rejected by another rule, and the expected dumps of valid files gain
  `value_root`. `buat_vektor43.py` stops if any other kit-3 vector changes.
- Reference reader: `python3 -I ../ref/kisi_ref.py check FILE --spek 4.3` (also `verify`, `dump`, `value-root`).
  Without `--spek 4.3` it is exactly the 4.2 reader.
- Strict JSON applies to files read as minor 3 or later only; `v3_m2_lenient_json` shows a minor 2 card with
  `null` that a 4.3 reader still accepts.
- Rebuilt 17 Dec 2026 for the fixes A1 … A6 of the draft: 17 new vectors, the other 76 byte-identical. A2: the
  value_root of `v3_unknown_family_config` (unknown profile family with `config.json`) and `v3_signed` (no profile)
  does not include `config.json`. A3: `n3_R02_5`. A4: `n3_R05_36` (−0.0). A5, the five-step order of section 4:
  `n3_J01_10` … `n3_J01_16` (raw J01 before the syntax), `n3_P01_1` and `n3_V01_2` (syntax before repeated keys).
- Embedded state (section 6): `v3_state_ok`, `v3_state_t1`, `v3_state_shape`, `v3_state_pos` and `v3_state_root`
  are valid files. Their Level 2 output carries `"states": {"<name>": "ok" | "S01" | "S02"}`; S01 and S02 reject
  the state, not the file. Files without `state.*` have no `states` key.
- Rebuilt again 17 Dec 2026 (v3, the second reader's points 13 … 17): 3 new vectors, the other 93 byte-identical.
  `v3_compat4_profile2` (minor 4, `compat_minor` 3, version 2 profile: valid), `n3_J01_17` (a 400-digit integer in
  the card: J01) and `v3_state_minor2` (a minor 2 file with state: its Level 2 output also has `states`).
- v4 (decision 18): `v3_state_delta_f16` (a delta state in F16: S01, since delta state is F32 only), the other 96
  byte-identical.
- S03 (`cek` does not pass its class) is a Level 3 engine test and is not in `MANIFEST.json`. It comes with the
  example models in [`../contoh/`](../contoh/README.md): one persona whose `cek` has
  one bit changed (the state must not be used, and the answer equals a prefill from `ids`), and one persona of
  another precision that passes class 3.
