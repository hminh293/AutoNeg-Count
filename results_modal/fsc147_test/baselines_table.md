FSC-147 test, 1190 ảnh chung

| Phương pháp | MAE | RMSE | NAE | SRE | Bias | Đếm dư % |
|---|---|---|---|---|---|---|
| B1 CountGD++ chỉ chữ | 16.55 | 129.81 | 0.153 | 3.592 | -4.91 | 50.2 |
| B2 CountGD++ + pseudo-exemplar | 13.98 | 100.10 | 0.141 | 3.049 | -1.92 | 54.9 |
| B3 CountSE chỉ chữ | 9.19 | 95.90 | 0.090 | 2.417 | -1.74 | 38.6 |
| B1 + M3 (Otsu) | 14.60 | 127.82 | 0.138 | 3.229 | -9.56 | 25.0 |
| B2 + M3 (Otsu) | 12.92 | 100.00 | 0.113 | 2.770 | -9.31 | 17.9 |
| M1 (nhóm) | 12.75 | 99.17 | 0.126 | 2.842 | -0.64 | 55.4 |
| M1 + M3 (nhóm) | 12.14 | 99.41 | 0.106 | 2.642 | -8.49 | 18.5 |
| M1 + M3 + cổng M3 (nhóm) | 12.14 | 99.39 | 0.110 | 2.665 | -7.46 | 21.1 |
| M1 + M2 (nhóm) | 12.75 | 99.16 | 0.126 | 2.841 | -0.71 | 54.8 |
| AutoNeg-Count: M1 + M2 + M3 (nhóm) | 12.15 | 99.42 | 0.106 | 2.644 | -8.51 | 18.5 |
| M1 + M2 + M3 + cổng an toàn | 12.15 | 99.42 | 0.106 | 2.644 | -8.51 | 18.5 |
| M1 + M2 + M3 + M4 (CLIP đặt tên) | 12.21 | 99.42 | 0.109 | 2.650 | -8.58 | 18.4 |
| AutoNeg-Count đầy đủ: M1 + M2 + M3 + M4 + cổng | 12.18 | 99.42 | 0.107 | 2.645 | -8.55 | 18.4 |
| AutoNeg-Count đầy đủ + cổng M3 | 12.17 | 99.39 | 0.111 | 2.668 | -7.46 | 21.6 |

- MAE(B2) - MAE(B1) = -2.58, CI95 [-4.92, -0.69], có ý nghĩa
- MAE(B3) - MAE(B2) = -4.78, CI95 [-6.32, -3.41], có ý nghĩa
- MAE(B3) - MAE(B1) = -7.36, CI95 [-9.92, -5.23], có ý nghĩa
- MAE(M1) - MAE(B2) = -1.23, CI95 [-2.07, -0.56], có ý nghĩa
- MAE(M1_M3) - MAE(B2) = -1.84, CI95 [-2.88, -0.90], có ý nghĩa
- MAE(B2_M3) - MAE(B2) = -1.06, CI95 [-1.79, -0.34], có ý nghĩa
- MAE(M1_M3) - MAE(M1) = -0.61, CI95 [-1.25, +0.05], chưa có ý nghĩa
- MAE(M1_M3) - MAE(B3) = +2.94, CI95 [+1.73, +4.31], có ý nghĩa
- MAE(M1M2) - MAE(M1) = +0.01, CI95 [-0.02, +0.03], chưa có ý nghĩa
- MAE(M1M2_M3) - MAE(M1_M3) = +0.01, CI95 [-0.01, +0.04], chưa có ý nghĩa
- MAE(M1M2_M3) - MAE(B2) = -1.83, CI95 [-2.87, -0.89], có ý nghĩa
- MAE(M1M2_M3) - MAE(B3) = +2.96, CI95 [+1.75, +4.31], có ý nghĩa
- MAE(M1M2_M3_GATE) - MAE(M1M2_M3) = +0.00, CI95 [+0.00, +0.00], chưa có ý nghĩa
- MAE(M1M2_NEG_TEXT_CLIP_M3) - MAE(M1M2_M3) = +0.06, CI95 [+0.02, +0.11], có ý nghĩa
- MAE(M1M2_NEG_TEXT_CLIP_M3_GATE) - MAE(M1M2_M3) = +0.03, CI95 [+0.00, +0.06], chưa có ý nghĩa
- MAE(M1M2_NEG_TEXT_CLIP_M3_GATE) - MAE(M1_M3) = +0.04, CI95 [+0.01, +0.07], có ý nghĩa
- MAE(M1M2_NEG_TEXT_CLIP_M3_GATE) - MAE(B2) = -1.80, CI95 [-2.83, -0.86], có ý nghĩa
- MAE(M1M2_NEG_TEXT_CLIP_M3_GATE) - MAE(B3) = +2.99, CI95 [+1.77, +4.34], có ý nghĩa
- MAE(M1_M3SAFE) - MAE(M1_M3) = +0.01, CI95 [-0.30, +0.32], chưa có ý nghĩa
- MAE(M1_M3SAFE) - MAE(B2) = -1.83, CI95 [-2.81, -0.93], có ý nghĩa
- MAE(FULL_M3SAFE) - MAE(B2) = -1.80, CI95 [-2.77, -0.90], có ý nghĩa
- MAE(FULL_M3SAFE) - MAE(B3) = +2.98, CI95 [+1.78, +4.37], có ý nghĩa