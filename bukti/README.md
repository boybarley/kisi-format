# Evidence

Apache-2.0. Copyright 2026 Boy Barley, Bihaba — Team Pasai Aceh.

Files that the specification cites as evidence.

| Path | What it is |
| :--- | :--- |
| `mlx_ke_kisi_cek.py` | Quantises random matrices with MLX (`mx.quantize`, 2/3/4/5/6/8 bits × group 32/64/128 × bf16/f16/f32 weights), stores them in KISI files as QPACK with `../ref/kisi_ref.py`, and checks that the stored bytes equal MLX's arrays and that the KISI values (spec 4.2 section 5.6) equal `mx.dequantize` with float32 scales and biases |
| `mlx_ke_kisi_hasil.txt` | Its output: 54/54 byte-identical and 54/54 equal values. MLX's own output in bf16/f16 is listed for information |
| `mlx_fp_cek.py` | 4.4 (section 7): checks the value definition of QPACK modes nvfp4 / mxfp4 / mxfp8 (code × scale, one f32 rounding) against `mx.dequantize` in float32 for bf16/f16/f32 weights, tries four formulas for MLX's own nvfp4 `global_scale`, and checks a real Inkling 2 expert tensor (`python3 -I bukti/mlx_fp_cek.py [MODEL_DIR]`) |
| `mlx_fp_hasil.txt` | Its output on 22 Dec 2026 (mlx 0.33.0): 9/9 equal, the Inkling 2 expert equal, MLX `global_scale` matched by none of the four formulas; the mlx-vlm lines that use `weight_scale_2` for Inkling 2 |

Spec 4.2 cites these files in section 5.6 and Appendix A.3. The script needs MLX (Apple silicon) and numpy:

```sh
mkdir -p /tmp/mlx_out
python3 -I bukti/mlx_ke_kisi_cek.py ref /tmp/mlx_out
```

Messages are in Indonesian (`SEMUA COCOK` = all match).
