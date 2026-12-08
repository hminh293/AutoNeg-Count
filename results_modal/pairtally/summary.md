### pairtally: 1362 mẫu

| Phương pháp | MAE | RMSE | NAE | Bias |
|---|---|---|---|---|
| B1 chỉ chữ | 62.07 | 97.65 | 0.811 | -39.07 |
| B2 + pseudo-exemplar | 63.84 | 98.36 | 0.880 | -19.14 |
| M1 | 61.69 | 95.02 | 0.870 | -11.39 |
| M1 + M3 | 57.35 | 91.45 | 0.755 | -24.04 |
| M1 + M3 + cổng M3 | 58.11 | 91.42 | 0.795 | -19.36 |
| M1 + M2 | 61.76 | 95.08 | 0.871 | -11.53 |
| M1 + M2 + M3 | 57.40 | 91.48 | 0.756 | -24.09 |
| M1 + M2 + M4 + M3 | 57.37 | 91.45 | 0.756 | -24.06 |
| AutoNeg-Count đầy đủ (M1-M4 + cổng an toàn) | 57.37 | 91.45 | 0.756 | -24.06 |
| AutoNeg-Count đầy đủ + cổng M3 | 58.12 | 91.42 | 0.795 | -19.36 |
| B2 + tên lớp âm cho sẵn (tham chiếu) | 63.49 | 98.43 | 0.870 | -19.71 |

- MAE(full) - MAE(b2) = -6.47, CI95 [-7.90, -5.16] -> có ý nghĩa
- MAE(full) - MAE(m1_m3) = +0.02, CI95 [+0.00, +0.06] -> chưa có ý nghĩa
- MAE(m4_m3) - MAE(m1m2_m3) = -0.03, CI95 [-0.09, +0.00] -> chưa có ý nghĩa
- MAE(m1m2_m3) - MAE(m1_m3) = +0.05, CI95 [+0.01, +0.12] -> có ý nghĩa
- MAE(full_m3safe) - MAE(b2) = -5.72, CI95 [-7.07, -4.52] -> có ý nghĩa
- MAE(full_m3safe) - MAE(full) = +0.75, CI95 [+0.12, +1.38] -> có ý nghĩa
- MAE(m1_m3safe) - MAE(m1_m3) = +0.77, CI95 [+0.14, +1.40] -> có ý nghĩa
- M2 tìm được lớp âm ở 7/1362 mẫu; M4 bỏ 5 lớp âm; cổng an toàn tắt lớp âm ở 0 mẫu
- Riêng các mẫu có lớp âm: b2 MAE 19.86, m1_m3 MAE 24.71, m1m2_m3 MAE 35.00, m4_m3 MAE 28.71, full MAE 28.71