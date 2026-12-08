### bloodcell: 197 mẫu

| Phương pháp | MAE | RMSE | NAE | Bias | Đếm nhầm/mẫu |
|---|---|---|---|---|---|
| B1 chỉ chữ | 8.51 | 11.53 | 6.787 | +8.22 | 7.46 |
| B2 + pseudo-exemplar | 10.42 | 14.65 | 9.332 | +9.55 | 9.48 |
| M1 | 11.54 | 15.61 | 10.372 | +10.77 | 10.59 |
| M1 + M3 | 10.78 | 12.39 | 7.724 | +4.88 | 8.02 |
| M1 + M3 + cổng M3 | 10.89 | 13.89 | 9.029 | +8.04 | 9.38 |
| M1 + M2 | 11.54 | 15.61 | 10.372 | +10.77 | 10.59 |
| M1 + M2 + M3 | 10.78 | 12.39 | 7.724 | +4.88 | 8.02 |
| M1 + M2 + M4 + M3 | 10.78 | 12.39 | 7.724 | +4.88 | 8.02 |
| AutoNeg-Count đầy đủ (M1-M4 + cổng an toàn) | 10.78 | 12.39 | 7.724 | +4.88 | 8.02 |
| AutoNeg-Count đầy đủ + cổng M3 | 10.89 | 13.89 | 9.029 | +8.04 | 9.38 |
| B2 + tên lớp âm cho sẵn (tham chiếu) | 10.36 | 14.59 | 9.290 | +9.48 | 9.46 |

- MAE(full) - MAE(b2) = +0.36, CI95 [-0.59, +1.34] -> chưa có ý nghĩa
- MAE(full) - MAE(m1_m3) = +0.00, CI95 [+0.00, +0.00] -> chưa có ý nghĩa
- MAE(m4_m3) - MAE(m1m2_m3) = +0.00, CI95 [+0.00, +0.00] -> chưa có ý nghĩa
- MAE(m1m2_m3) - MAE(m1_m3) = +0.00, CI95 [+0.00, +0.00] -> chưa có ý nghĩa
- MAE(full_m3safe) - MAE(b2) = +0.47, CI95 [-0.27, +1.28] -> chưa có ý nghĩa
- MAE(full_m3safe) - MAE(full) = +0.12, CI95 [-0.56, +0.81] -> chưa có ý nghĩa
- MAE(m1_m3safe) - MAE(m1_m3) = +0.12, CI95 [-0.56, +0.81] -> chưa có ý nghĩa
- M2 tìm được lớp âm ở 0/197 mẫu; M4 bỏ 0 lớp âm; cổng an toàn tắt lớp âm ở 0 mẫu