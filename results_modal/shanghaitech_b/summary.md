### shanghaitech_b: 316 mẫu

| Phương pháp | MAE | RMSE | NAE | Bias |
|---|---|---|---|---|
| B1 chỉ chữ | 27.82 | 49.28 | 0.226 | -8.91 |
| B2 + pseudo-exemplar | 27.34 | 48.61 | 0.220 | -13.90 |
| M1 | 27.60 | 49.97 | 0.218 | -14.95 |
| M1 + M3 | 57.61 | 87.91 | 0.372 | -57.06 |
| M1 + M3 + cổng M3 | 30.83 | 53.71 | 0.223 | -21.17 |
| M1 + M2 | 27.60 | 49.97 | 0.218 | -14.95 |
| M1 + M2 + M3 | 57.61 | 87.91 | 0.372 | -57.06 |
| M1 + M2 + M4 + M3 | 57.61 | 87.91 | 0.372 | -57.06 |
| AutoNeg-Count đầy đủ (M1-M4 + cổng an toàn) | 57.61 | 87.91 | 0.372 | -57.06 |
| AutoNeg-Count đầy đủ + cổng M3 | 30.83 | 53.71 | 0.223 | -21.17 |

- MAE(full) - MAE(b2) = +30.28, CI95 [+26.38, +34.33] -> có ý nghĩa
- MAE(full) - MAE(m1_m3) = +0.00, CI95 [+0.00, +0.00] -> chưa có ý nghĩa
- MAE(m4_m3) - MAE(m1m2_m3) = +0.00, CI95 [+0.00, +0.00] -> chưa có ý nghĩa
- MAE(m1m2_m3) - MAE(m1_m3) = +0.00, CI95 [+0.00, +0.00] -> chưa có ý nghĩa
- MAE(full_m3safe) - MAE(b2) = +3.49, CI95 [+1.84, +5.32] -> có ý nghĩa
- MAE(full_m3safe) - MAE(full) = -26.79, CI95 [-30.56, -23.17] -> có ý nghĩa
- MAE(m1_m3safe) - MAE(m1_m3) = -26.79, CI95 [-30.56, -23.17] -> có ý nghĩa
- M2 tìm được lớp âm ở 0/316 mẫu; M4 bỏ 0 lớp âm; cổng an toàn tắt lớp âm ở 0 mẫu