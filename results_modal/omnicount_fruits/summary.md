### omnicount_fruits: 1226 mẫu

| Phương pháp | MAE | RMSE | NAE | Bias | Đếm nhầm/mẫu |
|---|---|---|---|---|---|
| B1 chỉ chữ | 0.98 | 1.50 | 0.974 | +0.87 | 1.04 |
| B2 + pseudo-exemplar | 2.46 | 2.92 | 2.351 | +2.35 | 2.30 |
| M1 | 2.70 | 3.14 | 2.576 | +2.69 | 2.55 |
| M1 + M3 | 2.27 | 2.70 | 2.196 | +2.27 | 2.22 |
| M1 + M3 + cổng M3 | 2.62 | 3.04 | 2.501 | +2.61 | 2.49 |
| M1 + M2 | 2.70 | 3.14 | 2.576 | +2.69 | 2.55 |
| M1 + M2 + M3 | 2.27 | 2.70 | 2.196 | +2.27 | 2.22 |
| M1 + M2 + M4 + M3 | 2.27 | 2.70 | 2.196 | +2.27 | 2.22 |
| AutoNeg-Count đầy đủ (M1-M4 + cổng an toàn) | 2.27 | 2.70 | 2.196 | +2.27 | 2.22 |
| AutoNeg-Count đầy đủ + cổng M3 | 2.62 | 3.04 | 2.501 | +2.61 | 2.49 |
| B2 + tên lớp âm cho sẵn (tham chiếu) | 1.69 | 2.15 | 1.623 | +1.58 | 1.56 |

- MAE(full) - MAE(b2) = -0.18, CI95 [-0.25, -0.12] -> có ý nghĩa
- MAE(full) - MAE(m1_m3) = +0.00, CI95 [+0.00, +0.00] -> chưa có ý nghĩa
- MAE(m4_m3) - MAE(m1m2_m3) = +0.00, CI95 [+0.00, +0.00] -> chưa có ý nghĩa
- MAE(m1m2_m3) - MAE(m1_m3) = +0.00, CI95 [+0.00, +0.00] -> chưa có ý nghĩa
- MAE(full_m3safe) - MAE(b2) = +0.16, CI95 [+0.11, +0.22] -> có ý nghĩa
- MAE(full_m3safe) - MAE(full) = +0.34, CI95 [+0.29, +0.39] -> có ý nghĩa
- MAE(m1_m3safe) - MAE(m1_m3) = +0.34, CI95 [+0.29, +0.39] -> có ý nghĩa
- M2 tìm được lớp âm ở 0/1226 mẫu; M4 bỏ 0 lớp âm; cổng an toàn tắt lớp âm ở 0 mẫu