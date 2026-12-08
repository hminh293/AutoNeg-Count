### carpk: 459 mẫu

| Phương pháp | MAE | RMSE | NAE | Bias |
|---|---|---|---|---|
| B1 chỉ chữ | 2.44 | 3.61 | 0.040 | -2.09 |
| B2 + pseudo-exemplar | 2.47 | 3.75 | 0.039 | -2.14 |
| M1 | 2.51 | 3.78 | 0.054 | -2.10 |
| M1 + M3 | 8.05 | 10.03 | 0.100 | -8.00 |
| M1 + M3 + cổng M3 | 8.07 | 10.04 | 0.106 | -7.97 |
| M1 + M2 | 2.52 | 3.79 | 0.054 | -2.10 |
| M1 + M2 + M3 | 8.06 | 10.04 | 0.100 | -8.00 |
| M1 + M2 + M4 + M3 | 8.12 | 10.13 | 0.103 | -8.06 |
| AutoNeg-Count đầy đủ (M1-M4 + cổng an toàn) | 8.06 | 10.04 | 0.101 | -8.01 |
| AutoNeg-Count đầy đủ + cổng M3 | 8.07 | 10.04 | 0.107 | -7.98 |

- MAE(full) - MAE(b2) = +5.59, CI95 [+5.16, +6.02] -> có ý nghĩa
- MAE(full) - MAE(m1_m3) = +0.01, CI95 [-0.01, +0.02] -> chưa có ý nghĩa
- MAE(m4_m3) - MAE(m1m2_m3) = +0.06, CI95 [-0.01, +0.18] -> chưa có ý nghĩa
- MAE(m1m2_m3) - MAE(m1_m3) = +0.00, CI95 [+0.00, +0.01] -> chưa có ý nghĩa
- MAE(full_m3safe) - MAE(b2) = +5.60, CI95 [+5.17, +6.03] -> có ý nghĩa
- MAE(full_m3safe) - MAE(full) = +0.01, CI95 [-0.01, +0.04] -> chưa có ý nghĩa
- MAE(m1_m3safe) - MAE(m1_m3) = +0.01, CI95 [-0.01, +0.04] -> chưa có ý nghĩa
- M2 tìm được lớp âm ở 9/459 mẫu; M4 bỏ 0 lớp âm; cổng an toàn tắt lớp âm ở 1 mẫu
- Riêng các mẫu có lớp âm: b2 MAE 3.89, m1_m3 MAE 5.22, m1m2_m3 MAE 5.44, m4_m3 MAE 8.44, full MAE 5.56