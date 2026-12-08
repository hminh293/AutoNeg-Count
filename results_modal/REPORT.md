# Kết quả AutoNeg-Count

Phần 1 là số tự chạy lại bằng code của tác giả CountGD++. Phần 2 và 3 là phương pháp của nhóm và các baseline chạy cùng một giao thức (không cắt ảnh, không mẫu tổng hợp), nên chỉ so trong cùng phần.

## 1. Tái lập bài báo CountGD++ (code gốc của tác giả, không sửa)

### FSCD-147 test

| Thiết lập | Số ảnh | MAE | RMSE | Số ảnh bị cắt | Phút |
|---|---|---|---|---|---|
| Chỉ chữ (mẫu tổng hợp + pseudo-exemplar + cắt ảnh) | 1190 | 8.30 | 24.67 | 2 | 39.0 |
| Chỉ 3 mẫu thật (+ cắt ảnh, SAM) | - | - | - | - | - |
| Chữ + 3 mẫu thật (+ cắt ảnh, SAM) | - | - | - | - | - |

### Tế bào máu (mỗi cặp ảnh, lớp là một mẫu)

| Thiết lập | Trong README | MAE | RMSE | AP | AP50 |
|---|---|---|---|---|---|

### OmniCount trái cây (mỗi cặp ảnh, lớp là một mẫu)

| Thiết lập | Trong README | MAE | RMSE | AP | AP50 |
|---|---|---|---|---|---|

### Đếm đám đông, xe

| Bộ | Số ảnh | MAE | RMSE |
|---|---|---|---|
| shanghaitech_a | - | - | - |
| shanghaitech_b | - | - | - |
| carpk | - | - | - |

Ghi chú: text = chỉ chữ, negtext = thêm tên lớp khác làm chữ âm, posint/posext = 1 mẫu dương lấy trong ảnh / ở ảnh khác, neg = 1 mẫu âm cho mỗi lớp khác. Hai thiết lập 'thêm' không có trong README nhưng dùng đúng script của tác giả, để so với phương pháp của nhóm.

## 1b. M1 + M3 trên pipeline đầy đủ của bài báo (mẫu tổng hợp + pseudo-exemplar + cắt ảnh)

FSC-147 test. Cột cuối: chênh MAE so với code gốc trên cùng ảnh, CI 95% bootstrap cặp 5000 lần.

| Cấu hình | Số ảnh | MAE | RMSE | Bias | Đếm dư % | Chênh MAE, CI95 |
|---|---|---|---|---|---|---|
| Code gốc CountGD++ (chỉ chữ) | 1190 | 8.30 | 24.67 | +4.28 | 56.1 |  |
| + M1 | 1190 | 8.24 | 23.72 | +4.39 | 55.5 | -0.07 [-0.25, +0.07] |
| + M3 (Otsu + cổng M3) | 1190 | 7.65 | 23.25 | -2.89 | 21.5 | -0.66 [-1.25, -0.07], có ý nghĩa |
| + M1 + M3 | 1190 | 7.58 | 22.30 | -2.70 | 21.3 | -0.73 [-1.32, -0.13], có ý nghĩa |

## 2. AutoNeg-Count trên FSC-147 (cùng giao thức cho mọi phương pháp)

### FSC-147 val

FSC-147 val, 1286 ảnh chung

| Phương pháp | MAE | RMSE | NAE | SRE | Bias | Đếm dư % |
|---|---|---|---|---|---|---|
| B1 CountGD++ chỉ chữ | 18.58 | 82.33 | 0.203 | 3.688 | -11.62 | 39.2 |
| B2 CountGD++ + pseudo-exemplar | 15.88 | 69.79 | 0.198 | 3.298 | -6.54 | 48.0 |
| B3 CountSE chỉ chữ | 8.25 | 50.23 | 0.084 | 2.167 | -3.39 | 33.2 |
| B1 + M3 (Otsu) | 17.43 | 78.48 | 0.165 | 3.351 | -15.68 | 18.6 |
| B2 + M3 (Otsu) | 14.92 | 70.13 | 0.148 | 3.065 | -13.65 | 15.9 |
| M1 (nhóm) | 13.70 | 63.47 | 0.152 | 2.942 | -4.00 | 50.2 |
| M1 + M3 (nhóm) | 13.59 | 65.45 | 0.130 | 2.858 | -12.20 | 17.1 |
| M1 + M3 + cổng M3 (nhóm) | 13.21 | 64.15 | 0.133 | 2.861 | -10.45 | 20.3 |
| B2 + M2 (nhóm) | 15.93 | 69.80 | 0.199 | 3.303 | -6.58 | 47.3 |
| M1 + M2 (nhóm) | 13.74 | 63.48 | 0.154 | 2.947 | -4.01 | 49.7 |
| AutoNeg-Count: M1 + M2 + M3 (nhóm) | 13.63 | 65.46 | 0.132 | 2.863 | -12.19 | 17.5 |
| M1 + M2 + M3 + cổng an toàn | 13.63 | 65.46 | 0.132 | 2.863 | -12.19 | 17.5 |
| M1 + M2 + M3, tên lớp âm do LLM gợi ý | 13.65 | 65.47 | 0.133 | 2.865 | -12.21 | 17.5 |
| M1 + M2 + M3 + M4 (CLIP đặt tên) | 13.65 | 65.46 | 0.132 | 2.863 | -12.26 | 17.0 |
| M1 + M2 + M3 + M4 không veto | 13.65 | 65.46 | 0.132 | 2.863 | -12.27 | 16.9 |
| AutoNeg-Count đầy đủ: M1 + M2 + M3 + M4 + cổng | 13.64 | 65.46 | 0.132 | 2.862 | -12.25 | 17.0 |
| AutoNeg-Count đầy đủ + cổng M3 | 13.26 | 64.16 | 0.134 | 2.864 | -10.45 | 20.5 |

- MAE(B2) - MAE(B1) = -2.70, CI95 [-5.07, -0.67], có ý nghĩa
- MAE(B3) - MAE(B2) = -7.63, CI95 [-10.58, -4.93], có ý nghĩa
- MAE(B3) - MAE(B1) = -10.33, CI95 [-13.55, -7.38], có ý nghĩa
- MAE(M1) - MAE(B2) = -2.19, CI95 [-3.71, -1.01], có ý nghĩa
- MAE(M1_M3) - MAE(B2) = -2.29, CI95 [-3.81, -0.97], có ý nghĩa
- MAE(B2_M3) - MAE(B2) = -0.97, CI95 [-1.84, -0.10], có ý nghĩa
- MAE(M1_M3) - MAE(M1) = -0.10, CI95 [-1.04, +0.84], chưa có ý nghĩa
- MAE(M1_M3) - MAE(B3) = +5.34, CI95 [+2.95, +7.98], có ý nghĩa
- MAE(B2M2) - MAE(B2) = +0.04, CI95 [+0.00, +0.09], có ý nghĩa
- MAE(M1M2) - MAE(M1) = +0.04, CI95 [+0.00, +0.09], có ý nghĩa
- MAE(M1M2_M3) - MAE(M1_M3) = +0.04, CI95 [+0.01, +0.08], có ý nghĩa
- MAE(M1M2_M3) - MAE(B2) = -2.25, CI95 [-3.76, -0.93], có ý nghĩa
- MAE(M1M2_M3) - MAE(B3) = +5.38, CI95 [+2.99, +8.02], có ý nghĩa
- MAE(M1M2_M3_GATE) - MAE(M1M2_M3) = +0.00, CI95 [+0.00, +0.00], chưa có ý nghĩa
- MAE(M1M2_NEG_TEXT_CLIP_M3) - MAE(M1M2_M3) = +0.01, CI95 [-0.03, +0.06], chưa có ý nghĩa
- MAE(M1M2_NEG_TEXT_CLIP_M3_GATE) - MAE(M1M2_M3) = +0.00, CI95 [-0.03, +0.04], chưa có ý nghĩa
- MAE(M1M2_NEG_TEXT_CLIP_M3_GATE) - MAE(M1_M3) = +0.04, CI95 [+0.02, +0.07], có ý nghĩa
- MAE(M1M2_NEG_TEXT_CLIP_M3_GATE) - MAE(B2) = -2.24, CI95 [-3.76, -0.93], có ý nghĩa
- MAE(M1M2_NEG_TEXT_CLIP_M3_GATE) - MAE(B3) = +5.38, CI95 [+2.99, +8.02], có ý nghĩa
- MAE(M1_M3SAFE) - MAE(M1_M3) = -0.38, CI95 [-1.02, +0.19], chưa có ý nghĩa
- MAE(M1_M3SAFE) - MAE(B2) = -2.67, CI95 [-4.33, -1.30], có ý nghĩa
- MAE(FULL_M3SAFE) - MAE(B2) = -2.63, CI95 [-4.29, -1.26], có ý nghĩa
- MAE(FULL_M3SAFE) - MAE(B3) = +5.00, CI95 [+2.61, +7.71], có ý nghĩa

#### Sai số theo mật độ (val)

# Phân tích lỗi FSC-147 val (1286 ảnh)

## 1. MAE và hướng lỗi theo số vật thật (GT)

Mỗi ô: MAE / Bias / % ảnh đếm dư / % ảnh đếm thiếu.

| Nhóm GT | Số ảnh | B1 | B2 | B3 | B1+M3 | B2+M3 | M1 | M1+M3 | M1+M2 | AutoNeg |
|---|---|---|---|---|---|---|---|---|---|---|
| 0-19 | 478 | 2.3 / -1.1 / 21% / 21% | 2.2 / -0.6 / 29% / 15% | 1.0 / +0.6 / 19% / 16% | 1.6 / -0.8 / 13% / 31% | 1.3 / -0.8 / 15% / 28% | 1.4 / +0.5 / 31% / 9% | 1.1 / -0.4 / 17% / 22% | 1.4 / +0.5 / 30% / 10% | 1.1 / -0.4 / 17% / 22% |
| 20-49 | 410 | 6.9 / -2.8 / 43% / 29% | 6.9 / -1.6 / 53% / 21% | 2.8 / +0.9 / 35% / 27% | 5.5 / -4.0 / 26% / 50% | 5.2 / -4.3 / 20% / 53% | 5.3 / +0.1 / 55% / 17% | 4.5 / -3.6 / 21% / 50% | 5.4 / +0.1 / 55% / 17% | 4.6 / -3.5 / 22% / 50% |
| 50-99 | 192 | 13.1 / -2.0 / 66% / 23% | 12.7 / +0.6 / 71% / 18% | 6.4 / +1.4 / 51% / 35% | 10.9 / -9.1 / 21% / 67% | 10.8 / -8.9 / 15% / 77% | 11.5 / +2.8 / 73% / 17% | 10.1 / -7.8 / 17% / 75% | 11.6 / +2.7 / 73% / 17% | 10.1 / -7.9 / 17% / 75% |
| 100-199 | 133 | 22.6 / -5.2 / 62% / 33% | 24.8 / -0.7 / 71% / 21% | 10.9 / -2.6 / 50% / 44% | 24.2 / -22.3 / 15% / 78% | 23.1 / -21.9 / 11% / 80% | 23.8 / +0.3 / 71% / 20% | 22.9 / -21.7 / 11% / 80% | 23.8 / +0.3 / 71% / 20% | 22.9 / -21.8 / 11% / 80% |
| 200-499 | 56 | 114.3 / -81.7 / 30% / 70% | 73.6 / -21.5 / 54% / 45% | 39.2 / -20.4 / 43% / 57% | 101.1 / -89.9 / 12% / 88% | 75.1 / -66.3 / 14% / 82% | 67.0 / -13.5 / 55% / 43% | 67.5 / -58.8 / 14% / 82% | 67.0 / -13.5 / 55% / 43% | 67.5 / -58.8 / 14% / 82% |
| 500+ | 17 | 473.4 / -449.1 / 12% / 88% | 392.5 / -369.8 / 18% / 82% | 240.3 / -222.4 / 24% / 71% | 493.5 / -493.5 / 0% / 100% | 416.5 / -416.5 / 0% / 100% | 331.1 / -307.3 / 24% / 76% | 373.8 / -373.8 / 0% / 100% | 331.1 / -307.3 / 24% / 76% | 373.8 / -373.8 / 0% / 100% |

## 2. Ảnh thưa và vừa (GT < 200) so với ảnh đông (GT >= 200)

| Phương pháp | MAE thưa | Bias thưa | Đếm dư % thưa | MAE đông | Bias đông | Đếm thiếu % đông |
|---|---|---|---|---|---|---|
| B1 | 7.79 | -2.25 | 40.0 | 197.90 | -167.27 | 74.0 |
| B2 | 7.94 | -0.76 | 48.1 | 147.90 | -102.64 | 53.4 |
| B3 | 3.57 | +0.46 | 32.9 | 86.01 | -67.44 | 60.3 |
| B1+M3 | 6.89 | -5.56 | 19.1 | 192.51 | -183.85 | 90.4 |
| B2+M3 | 6.51 | -5.57 | 16.2 | 154.56 | -147.85 | 86.3 |
| M1 | 6.79 | +0.69 | 50.3 | 128.48 | -81.90 | 50.7 |
| M1+M3 | 6.06 | -4.99 | 17.5 | 138.84 | -132.15 | 86.3 |
| M1+M2 | 6.83 | +0.68 | 49.8 | 128.48 | -81.90 | 50.7 |
| AutoNeg | 6.10 | -4.97 | 17.9 | 138.85 | -132.19 | 86.3 |

Ảnh đông chiếm 5.7% số ảnh, phần tổng sai số đến từ nhóm này: B1 60%, B2 53%, B3 59%, B1+M3 63%, B2+M3 59%, M1 53%, M1+M3 58%, M1+M2 53%, AutoNeg 58%.
Có 7 ảnh GT > 900, vượt số query của CountGD++ (900), nên B1/B2/M1 chắc chắn đếm thiếu ở các ảnh này.

## 3. Ảnh bị đếm dư nặng nhất

### B2 (top 15)

| Ảnh | Lớp | GT | B2 | Dư |
|---|---|---|---|---|
| 5323 | chair | 218 | 566 | +348 |
| 2024 | polka dot | 458 | 611 | +153 |
| 728 | bird | 298 | 420 | +122 |
| 574 | ant | 60 | 158 | +98 |
| 756 | bird | 718 | 813 | +95 |
| 743 | bird | 530 | 620 | +90 |
| 5664 | bird | 355 | 444 | +89 |
| 911 | bottle cap | 313 | 397 | +84 |
| 899 | bottle cap | 159 | 243 | +84 |
| 2069 | polka dot | 262 | 346 | +84 |
| 5549 | shirt | 251 | 334 | +83 |
| 833 | bottle cap | 149 | 210 | +61 |
| 4300 | grape | 267 | 326 | +59 |
| 2073 | polka dot | 315 | 370 | +55 |
| 5327 | chair | 142 | 196 | +54 |

### B1 (top 15)

| Ảnh | Lớp | GT | B1 | Dư |
|---|---|---|---|---|
| 5323 | chair | 218 | 646 | +428 |
| 728 | bird | 298 | 413 | +115 |
| 756 | bird | 718 | 826 | +108 |
| 743 | bird | 530 | 629 | +99 |
| 5549 | shirt | 251 | 341 | +90 |
| 5546 | shirt | 169 | 230 | +61 |
| 5664 | bird | 355 | 413 | +58 |
| 5321 | chair | 73 | 129 | +56 |
| 4300 | grape | 267 | 322 | +55 |
| 574 | ant | 60 | 115 | +55 |
| 1548 | chair | 131 | 181 | +50 |
| 567 | ant | 44 | 92 | +48 |
| 135 | grape | 192 | 234 | +42 |
| 1563 | chair | 111 | 148 | +37 |
| 672 | book | 240 | 276 | +36 |

#### summary_b2m2

```
b2m2 trên FSC-147 val: 1286 ảnh
M2 tìm được lớp âm ở 7.1% ảnh, trung bình 0.07 lớp âm/ảnh, ở các ảnh có lớp âm M2 loại trung bình 1.2 hộp

b2m2                     MAE   15.93  RMSE   69.80  Bias   -6.58  Đếm dư  47.3%
                         riêng 91 ảnh có lớp âm: MAE 4.78, Bias +2.63
b2m2_m3                  MAE   14.97  RMSE   70.15  Bias  -13.65  Đếm dư  16.3%
                         riêng 91 ảnh có lớp âm: MAE 3.09, Bias -1.00
b2m2_m3_gate             MAE   14.97  RMSE   70.15  Bias  -13.65  Đếm dư  16.3%
                         riêng 91 ảnh có lớp âm: MAE 3.09, Bias -1.00

Quét ngưỡng cổng an toàn (tỉ lệ hộp bị loại tối đa), MAE của b2m2_m3 có cổng:
  r_max 0.2: MAE 14.95, tắt lớp âm ở 2 ảnh
  r_max 0.3: MAE 14.95, tắt lớp âm ở 2 ảnh
  r_max 0.4: MAE 14.96, tắt lớp âm ở 1 ảnh
  r_max 0.5: MAE 14.97, tắt lớp âm ở 0 ảnh
  r_max 0.6: MAE 14.97, tắt lớp âm ở 0 ảnh
  r_max 0.7: MAE 14.97, tắt lớp âm ở 0 ảnh
  r_max 0.8: MAE 14.97, tắt lớp âm ở 0 ảnh
  r_max 1.0: MAE 14.97, tắt lớp âm ở 0 ảnh
```

#### summary_m1

```
m1 trên FSC-147 val: 1286 ảnh
M1 đổi mẫu so với B2 ở 20.4% ảnh

m1                           MAE   13.70  RMSE   63.47  Bias   -4.00  Đếm dư  50.2%
m1_m3                        MAE   13.59  RMSE   65.45  Bias  -12.20  Đếm dư  17.1%
b1_m3                        MAE   17.43  RMSE   78.48  Bias  -15.68  Đếm dư  18.6%
b2_m3                        MAE   14.92  RMSE   70.13  Bias  -13.65  Đếm dư  15.9%

Kiểm tra B2 chạy lại: khớp 100.0% ảnh, lệch trung bình 0.00
```

#### summary_m1_kmeans_cos_score_size_a0.5_n30_t0.15

```
m1_kmeans_cos_score_size_a0.5_n30_t0.15 trên FSC-147 val: 1286 ảnh
M1 đổi mẫu so với B2 ở 18.2% ảnh

m1_kmeans_cos_score_size_a0.5_n30_t0.15 MAE   13.70  RMSE   63.47  Bias   -4.00  Đếm dư  50.2%
m1_kmeans_cos_score_size_a0.5_n30_t0.15_m3 MAE   13.59  RMSE   65.45  Bias  -12.20  Đếm dư  17.3%
b1_m3                        MAE   17.43  RMSE   78.48  Bias  -15.68  Đếm dư  18.6%
```

#### summary_m1_spectral_score_size_a0_n30_t0.15

```
m1_spectral_score_size_a0_n30_t0.15 trên FSC-147 val: 1286 ảnh
M1 đổi mẫu so với B2 ở 14.5% ảnh

m1_spectral_score_size_a0_n30_t0.15 MAE   14.03  RMSE   66.42  Bias   -4.42  Đếm dư  49.8%
m1_spectral_score_size_a0_n30_t0.15_m3 MAE   13.85  RMSE   67.83  Bias  -12.47  Đếm dư  17.2%
b1_m3                        MAE   17.43  RMSE   78.48  Bias  -15.68  Đếm dư  18.6%
```

#### summary_m1_spectral_score_size_a1_n30_t0.15

```
m1_spectral_score_size_a1_n30_t0.15 trên FSC-147 val: 1286 ảnh
M1 đổi mẫu so với B2 ở 21.6% ảnh

m1_spectral_score_size_a1_n30_t0.15 MAE   13.68  RMSE   63.46  Bias   -3.97  Đếm dư  50.2%
m1_spectral_score_size_a1_n30_t0.15_m3 MAE   13.56  RMSE   65.44  Bias  -12.18  Đếm dư  17.0%
b1_m3                        MAE   17.43  RMSE   78.48  Bias  -15.68  Đếm dư  18.6%
```

#### summary_m1_spectral_size_only_a0.5_n30_t0.15

```
m1_spectral_size_only_a0.5_n30_t0.15 trên FSC-147 val: 1286 ảnh
M1 đổi mẫu so với B2 ở 25.5% ảnh

m1_spectral_size_only_a0.5_n30_t0.15 MAE   13.80  RMSE   63.58  Bias   -3.86  Đếm dư  50.2%
m1_spectral_size_only_a0.5_n30_t0.15_m3 MAE   13.66  RMSE   65.49  Bias  -12.10  Đếm dư  16.9%
b1_m3                        MAE   17.43  RMSE   78.48  Bias  -15.68  Đếm dư  18.6%
```

#### summary_m1m2

```
m1m2 trên FSC-147 val: 1286 ảnh
M2 tìm được lớp âm ở 6.4% ảnh, trung bình 0.06 lớp âm/ảnh, ở các ảnh có lớp âm M2 loại trung bình 1.1 hộp

m1m2                     MAE   13.74  RMSE   63.48  Bias   -4.01  Đếm dư  49.7%
                         riêng 82 ảnh có lớp âm: MAE 4.91, Bias +3.06
m1m2_m3                  MAE   13.63  RMSE   65.46  Bias  -12.19  Đếm dư  17.5%
                         riêng 82 ảnh có lớp âm: MAE 2.87, Bias -0.62
m1m2_m3_gate             MAE   13.63  RMSE   65.46  Bias  -12.19  Đếm dư  17.5%
                         riêng 82 ảnh có lớp âm: MAE 2.87, Bias -0.62

Quét ngưỡng cổng an toàn (tỉ lệ hộp bị loại tối đa), MAE của m1m2_m3 có cổng:
  r_max 0.2: MAE 13.63, tắt lớp âm ở 1 ảnh
  r_max 0.3: MAE 13.63, tắt lớp âm ở 1 ảnh
  r_max 0.4: MAE 13.63, tắt lớp âm ở 1 ảnh
  r_max 0.5: MAE 13.63, tắt lớp âm ở 0 ảnh
  r_max 0.6: MAE 13.63, tắt lớp âm ở 0 ảnh
  r_max 0.7: MAE 13.63, tắt lớp âm ở 0 ảnh
  r_max 0.8: MAE 13.63, tắt lớp âm ở 0 ảnh
  r_max 1.0: MAE 13.63, tắt lớp âm ở 0 ảnh
```

#### summary_m1m2_delta0.05

```
m1m2_delta0.05 trên FSC-147 val: 1286 ảnh
M2 tìm được lớp âm ở 25.6% ảnh, trung bình 0.31 lớp âm/ảnh, ở các ảnh có lớp âm M2 loại trung bình 2.5 hộp

m1m2_delta0.05           MAE   14.06  RMSE   63.69  Bias   -4.71  Đếm dư  44.8%
                         riêng 329 ảnh có lớp âm: MAE 10.38, Bias -6.37
m1m2_delta0.05_m3        MAE   13.93  RMSE   65.41  Bias  -12.48  Đếm dư  17.0%
                         riêng 329 ảnh có lớp âm: MAE 11.47, Bias -10.23
m1m2_delta0.05_m3_gate   MAE   13.85  RMSE   65.40  Bias  -12.40  Đếm dư  17.0%
                         riêng 329 ảnh có lớp âm: MAE 11.16, Bias -9.91

Quét ngưỡng cổng an toàn (tỉ lệ hộp bị loại tối đa), MAE của m1m2_delta0.05_m3 có cổng:
  r_max 0.2: MAE 13.68, tắt lớp âm ở 35 ảnh
  r_max 0.3: MAE 13.76, tắt lớp âm ở 20 ảnh
  r_max 0.4: MAE 13.79, tắt lớp âm ở 15 ảnh
  r_max 0.5: MAE 13.85, tắt lớp âm ở 8 ảnh
  r_max 0.6: MAE 13.90, tắt lớp âm ở 4 ảnh
  r_max 0.7: MAE 13.91, tắt lớp âm ở 2 ảnh
  r_max 0.8: MAE 13.93, tắt lớp âm ở 0 ảnh
  r_max 1.0: MAE 13.93, tắt lớp âm ở 0 ảnh
```

#### summary_m1m2_delta0.1

```
m1m2_delta0.1 trên FSC-147 val: 1286 ảnh
M2 tìm được lớp âm ở 17.5% ảnh, trung bình 0.21 lớp âm/ảnh, ở các ảnh có lớp âm M2 loại trung bình 2.5 hộp

m1m2_delta0.1            MAE   13.97  RMSE   63.68  Bias   -4.46  Đếm dư  46.9%
                         riêng 225 ảnh có lớp âm: MAE 8.02, Bias -3.27
m1m2_delta0.1_m3         MAE   13.78  RMSE   65.38  Bias  -12.31  Đếm dư  17.3%
                         riêng 225 ảnh có lớp âm: MAE 9.13, Bias -7.63
m1m2_delta0.1_m3_gate    MAE   13.73  RMSE   65.37  Bias  -12.26  Đếm dư  17.4%
                         riêng 225 ảnh có lớp âm: MAE 8.85, Bias -7.34

Quét ngưỡng cổng an toàn (tỉ lệ hộp bị loại tối đa), MAE của m1m2_delta0.1_m3 có cổng:
  r_max 0.2: MAE 13.60, tắt lớp âm ở 22 ảnh
  r_max 0.3: MAE 13.66, tắt lớp âm ở 14 ảnh
  r_max 0.4: MAE 13.70, tắt lớp âm ở 9 ảnh
  r_max 0.5: MAE 13.73, tắt lớp âm ở 4 ảnh
  r_max 0.6: MAE 13.76, tắt lớp âm ở 2 ảnh
  r_max 0.7: MAE 13.77, tắt lớp âm ở 1 ảnh
  r_max 0.8: MAE 13.78, tắt lớp âm ở 0 ảnh
  r_max 1.0: MAE 13.78, tắt lớp âm ở 0 ảnh
```

#### summary_m1m2_delta0.15

```
m1m2_delta0.15 trên FSC-147 val: 1286 ảnh
M2 tìm được lớp âm ở 13.5% ảnh, trung bình 0.15 lớp âm/ảnh, ở các ảnh có lớp âm M2 loại trung bình 2.0 hộp

m1m2_delta0.15           MAE   13.90  RMSE   63.58  Bias   -4.27  Đếm dư  47.9%
                         riêng 174 ảnh có lớp âm: MAE 5.80, Bias -0.54
m1m2_delta0.15_m3        MAE   13.72  RMSE   65.42  Bias  -12.26  Đếm dư  17.7%
                         riêng 174 ảnh có lớp âm: MAE 5.36, Bias -4.02
m1m2_delta0.15_m3_gate   MAE   13.68  RMSE   65.40  Bias  -12.22  Đếm dư  17.7%
                         riêng 174 ảnh có lớp âm: MAE 5.07, Bias -3.72

Quét ngưỡng cổng an toàn (tỉ lệ hộp bị loại tối đa), MAE của m1m2_delta0.15_m3 có cổng:
  r_max 0.2: MAE 13.60, tắt lớp âm ở 14 ảnh
  r_max 0.3: MAE 13.63, tắt lớp âm ở 11 ảnh
  r_max 0.4: MAE 13.65, tắt lớp âm ở 7 ảnh
  r_max 0.5: MAE 13.68, tắt lớp âm ở 3 ảnh
  r_max 0.6: MAE 13.70, tắt lớp âm ở 2 ảnh
  r_max 0.7: MAE 13.70, tắt lớp âm ở 1 ảnh
  r_max 0.8: MAE 13.72, tắt lớp âm ở 0 ảnh
  r_max 1.0: MAE 13.72, tắt lớp âm ở 0 ảnh
```

#### summary_m1m2_delta0.2

```
m1m2_delta0.2 trên FSC-147 val: 1286 ảnh
M2 tìm được lớp âm ở 10.5% ảnh, trung bình 0.11 lớp âm/ảnh, ở các ảnh có lớp âm M2 loại trung bình 2.0 hộp

m1m2_delta0.2            MAE   13.86  RMSE   63.58  Bias   -4.20  Đếm dư  48.4%
                         riêng 135 ảnh có lớp âm: MAE 5.93, Bias -0.36
m1m2_delta0.2_m3         MAE   13.68  RMSE   65.42  Bias  -12.23  Đếm dư  17.7%
                         riêng 135 ảnh có lớp âm: MAE 5.44, Bias -3.88
m1m2_delta0.2_m3_gate    MAE   13.65  RMSE   65.40  Bias  -12.19  Đếm dư  17.7%
                         riêng 135 ảnh có lớp âm: MAE 5.11, Bias -3.56

Quét ngưỡng cổng an toàn (tỉ lệ hộp bị loại tối đa), MAE của m1m2_delta0.2_m3 có cổng:
  r_max 0.2: MAE 13.59, tắt lớp âm ở 10 ảnh
  r_max 0.3: MAE 13.61, tắt lớp âm ở 7 ảnh
  r_max 0.4: MAE 13.62, tắt lớp âm ở 6 ảnh
  r_max 0.5: MAE 13.65, tắt lớp âm ở 2 ảnh
  r_max 0.6: MAE 13.67, tắt lớp âm ở 1 ảnh
  r_max 0.7: MAE 13.67, tắt lớp âm ở 1 ảnh
  r_max 0.8: MAE 13.68, tắt lớp âm ở 0 ảnh
  r_max 1.0: MAE 13.68, tắt lớp âm ở 0 ảnh
```

#### summary_m1m2_delta0.4

```
m1m2_delta0.4 trên FSC-147 val: 1286 ảnh
M2 tìm được lớp âm ở 2.2% ảnh, trung bình 0.02 lớp âm/ảnh, ở các ảnh có lớp âm M2 loại trung bình 1.2 hộp

m1m2_delta0.4            MAE   13.72  RMSE   63.48  Bias   -3.99  Đếm dư  49.9%
                         riêng 28 ảnh có lớp âm: MAE 4.89, Bias +4.25
m1m2_delta0.4_m3         MAE   13.61  RMSE   65.46  Bias  -12.20  Đếm dư  17.3%
                         riêng 28 ảnh có lớp âm: MAE 2.32, Bias +0.18
m1m2_delta0.4_m3_gate    MAE   13.61  RMSE   65.46  Bias  -12.20  Đếm dư  17.3%
                         riêng 28 ảnh có lớp âm: MAE 2.32, Bias +0.18

Quét ngưỡng cổng an toàn (tỉ lệ hộp bị loại tối đa), MAE của m1m2_delta0.4_m3 có cổng:
  r_max 0.2: MAE 13.61, tắt lớp âm ở 0 ảnh
  r_max 0.3: MAE 13.61, tắt lớp âm ở 0 ảnh
  r_max 0.4: MAE 13.61, tắt lớp âm ở 0 ảnh
  r_max 0.5: MAE 13.61, tắt lớp âm ở 0 ảnh
  r_max 0.6: MAE 13.61, tắt lớp âm ở 0 ảnh
  r_max 0.7: MAE 13.61, tắt lớp âm ở 0 ảnh
  r_max 0.8: MAE 13.61, tắt lớp âm ở 0 ảnh
  r_max 1.0: MAE 13.61, tắt lớp âm ở 0 ảnh
```

#### summary_m1m2_K_neg1

```
m1m2_K_neg1 trên FSC-147 val: 1286 ảnh
M2 tìm được lớp âm ở 6.4% ảnh, trung bình 0.06 lớp âm/ảnh, ở các ảnh có lớp âm M2 loại trung bình 1.1 hộp

m1m2_K_neg1              MAE   13.73  RMSE   63.48  Bias   -4.01  Đếm dư  49.7%
                         riêng 82 ảnh có lớp âm: MAE 4.84, Bias +2.99
m1m2_K_neg1_m3           MAE   13.63  RMSE   65.46  Bias  -12.20  Đếm dư  17.5%
                         riêng 82 ảnh có lớp âm: MAE 2.76, Bias -0.73
m1m2_K_neg1_m3_gate      MAE   13.63  RMSE   65.46  Bias  -12.20  Đếm dư  17.5%
                         riêng 82 ảnh có lớp âm: MAE 2.76, Bias -0.73

Quét ngưỡng cổng an toàn (tỉ lệ hộp bị loại tối đa), MAE của m1m2_K_neg1_m3 có cổng:
  r_max 0.2: MAE 13.62, tắt lớp âm ở 1 ảnh
  r_max 0.3: MAE 13.62, tắt lớp âm ở 1 ảnh
  r_max 0.4: MAE 13.62, tắt lớp âm ở 1 ảnh
  r_max 0.5: MAE 13.63, tắt lớp âm ở 0 ảnh
  r_max 0.6: MAE 13.63, tắt lớp âm ở 0 ảnh
  r_max 0.7: MAE 13.63, tắt lớp âm ở 0 ảnh
  r_max 0.8: MAE 13.63, tắt lớp âm ở 0 ảnh
  r_max 1.0: MAE 13.63, tắt lớp âm ở 0 ảnh
```

#### summary_m1m2_neg_text_clip

```
m1m2_neg_text_clip trên FSC-147 val: 1286 ảnh
M2 tìm được lớp âm ở 6.0% ảnh, trung bình 0.06 lớp âm/ảnh, ở các ảnh có lớp âm M2 loại trung bình 1.6 hộp

m1m2_neg_text_clip       MAE   13.72  RMSE   63.48  Bias   -4.06  Đếm dư  49.1%
                         riêng 77 ảnh có lớp âm: MAE 4.73, Bias +2.21
m1m2_neg_text_clip_m3    MAE   13.65  RMSE   65.46  Bias  -12.26  Đếm dư  17.0%
                         riêng 77 ảnh có lớp âm: MAE 3.19, Bias -1.82
m1m2_neg_text_clip_m3_gate MAE   13.64  RMSE   65.46  Bias  -12.25  Đếm dư  17.0%
                         riêng 77 ảnh có lớp âm: MAE 3.03, Bias -1.65

Quét ngưỡng cổng an toàn (tỉ lệ hộp bị loại tối đa), MAE của m1m2_neg_text_clip_m3 có cổng:
  r_max 0.2: MAE 13.63, tắt lớp âm ở 4 ảnh
  r_max 0.3: MAE 13.63, tắt lớp âm ở 2 ảnh
  r_max 0.4: MAE 13.64, tắt lớp âm ở 1 ảnh
  r_max 0.5: MAE 13.64, tắt lớp âm ở 1 ảnh
  r_max 0.6: MAE 13.64, tắt lớp âm ở 1 ảnh
  r_max 0.7: MAE 13.65, tắt lớp âm ở 0 ảnh
  r_max 0.8: MAE 13.65, tắt lớp âm ở 0 ảnh
  r_max 1.0: MAE 13.65, tắt lớp âm ở 0 ảnh
M4 bỏ 5 lớp âm vì CLIP cho là giống lớp cần đếm
```

#### summary_m1m2_neg_text_clip_noveto

```
m1m2_neg_text_clip_noveto trên FSC-147 val: 1286 ảnh
M2 tìm được lớp âm ở 6.4% ảnh, trung bình 0.06 lớp âm/ảnh, ở các ảnh có lớp âm M2 loại trung bình 1.6 hộp

m1m2_neg_text_clip_noveto MAE   13.72  RMSE   63.48  Bias   -4.07  Đếm dư  49.0%
                         riêng 82 ảnh có lớp âm: MAE 4.56, Bias +2.07
m1m2_neg_text_clip_noveto_m3 MAE   13.65  RMSE   65.46  Bias  -12.27  Đếm dư  16.9%
                         riêng 82 ảnh có lớp âm: MAE 3.09, Bias -1.74
m1m2_neg_text_clip_noveto_m3_gate MAE   13.64  RMSE   65.46  Bias  -12.26  Đếm dư  16.9%
                         riêng 82 ảnh có lớp âm: MAE 2.93, Bias -1.59

Quét ngưỡng cổng an toàn (tỉ lệ hộp bị loại tối đa), MAE của m1m2_neg_text_clip_noveto_m3 có cổng:
  r_max 0.2: MAE 13.63, tắt lớp âm ở 4 ảnh
  r_max 0.3: MAE 13.63, tắt lớp âm ở 2 ảnh
  r_max 0.4: MAE 13.64, tắt lớp âm ở 1 ảnh
  r_max 0.5: MAE 13.64, tắt lớp âm ở 1 ảnh
  r_max 0.6: MAE 13.64, tắt lớp âm ở 1 ảnh
  r_max 0.7: MAE 13.65, tắt lớp âm ở 0 ảnh
  r_max 0.8: MAE 13.65, tắt lớp âm ở 0 ảnh
  r_max 1.0: MAE 13.65, tắt lớp âm ở 0 ảnh
M4 bỏ 0 lớp âm vì CLIP cho là giống lớp cần đếm
```

#### summary_m1m2_neg_text_confuser_llm

```
m1m2_neg_text_confuser_llm trên FSC-147 val: 1286 ảnh
M2 tìm được lớp âm ở 6.4% ảnh, trung bình 0.06 lớp âm/ảnh, ở các ảnh có lớp âm M2 loại trung bình 1.5 hộp

m1m2_neg_text_confuser_llm MAE   13.74  RMSE   63.48  Bias   -4.03  Đếm dư  49.3%
                         riêng 82 ảnh có lớp âm: MAE 4.93, Bias +2.76
m1m2_neg_text_confuser_llm_m3 MAE   13.65  RMSE   65.47  Bias  -12.21  Đếm dư  17.5%
                         riêng 82 ảnh có lớp âm: MAE 3.20, Bias -0.90
m1m2_neg_text_confuser_llm_m3_gate MAE   13.65  RMSE   65.47  Bias  -12.21  Đếm dư  17.5%
                         riêng 82 ảnh có lớp âm: MAE 3.20, Bias -0.90

Quét ngưỡng cổng an toàn (tỉ lệ hộp bị loại tối đa), MAE của m1m2_neg_text_confuser_llm_m3 có cổng:
  r_max 0.2: MAE 13.63, tắt lớp âm ở 5 ảnh
  r_max 0.3: MAE 13.63, tắt lớp âm ở 3 ảnh
  r_max 0.4: MAE 13.65, tắt lớp âm ở 1 ảnh
  r_max 0.5: MAE 13.65, tắt lớp âm ở 0 ảnh
  r_max 0.6: MAE 13.65, tắt lớp âm ở 0 ảnh
  r_max 0.7: MAE 13.65, tắt lớp âm ở 0 ảnh
  r_max 0.8: MAE 13.65, tắt lớp âm ở 0 ảnh
  r_max 1.0: MAE 13.65, tắt lớp âm ở 0 ảnh
```

#### summary_m1m2_neg_text_placeholder

```
m1m2_neg_text_placeholder trên FSC-147 val: 1286 ảnh
M2 tìm được lớp âm ở 6.4% ảnh, trung bình 0.06 lớp âm/ảnh, ở các ảnh có lớp âm M2 loại trung bình 2.1 hộp

m1m2_neg_text_placeholder MAE   13.75  RMSE   63.48  Bias   -4.08  Đếm dư  48.8%
                         riêng 82 ảnh có lớp âm: MAE 5.09, Bias +1.91
m1m2_neg_text_placeholder_m3 MAE   13.66  RMSE   65.47  Bias  -12.28  Đếm dư  16.8%
                         riêng 82 ảnh có lớp âm: MAE 3.21, Bias -1.99
m1m2_neg_text_placeholder_m3_gate MAE   13.64  RMSE   65.46  Bias  -12.27  Đếm dư  16.9%
                         riêng 82 ảnh có lớp âm: MAE 3.02, Bias -1.78

Quét ngưỡng cổng an toàn (tỉ lệ hộp bị loại tối đa), MAE của m1m2_neg_text_placeholder_m3 có cổng:
  r_max 0.2: MAE 13.61, tắt lớp âm ở 11 ảnh
  r_max 0.3: MAE 13.62, tắt lớp âm ở 6 ảnh
  r_max 0.4: MAE 13.64, tắt lớp âm ở 3 ảnh
  r_max 0.5: MAE 13.64, tắt lớp âm ở 2 ảnh
  r_max 0.6: MAE 13.66, tắt lớp âm ở 0 ảnh
  r_max 0.7: MAE 13.66, tắt lớp âm ở 0 ảnh
  r_max 0.8: MAE 13.66, tắt lớp âm ở 0 ảnh
  r_max 1.0: MAE 13.66, tắt lớp âm ở 0 ảnh
```

### FSC-147 test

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

#### Sai số theo mật độ (test)

# Phân tích lỗi FSC-147 test (1190 ảnh)

## 1. MAE và hướng lỗi theo số vật thật (GT)

Mỗi ô: MAE / Bias / % ảnh đếm dư / % ảnh đếm thiếu.

| Nhóm GT | Số ảnh | B1 | B2 | B3 | B1+M3 | B2+M3 | M1 | M1+M3 | M1+M2 | AutoNeg |
|---|---|---|---|---|---|---|---|---|---|---|
| 0-19 | 307 | 1.4 / +0.5 / 28% / 11% | 1.3 / +0.7 / 35% / 7% | 1.1 / +0.6 / 22% / 14% | 1.5 / -0.5 / 18% / 27% | 1.0 / -0.3 / 16% / 24% | 1.2 / +0.7 / 34% / 7% | 0.9 / -0.2 / 17% / 24% | 1.2 / +0.6 / 33% / 8% | 0.9 / -0.3 / 16% / 24% |
| 20-49 | 427 | 5.3 / +3.0 / 55% / 12% | 5.0 / +2.8 / 56% / 10% | 3.1 / +1.6 / 37% / 25% | 4.6 / -0.5 / 26% / 46% | 3.7 / -1.0 / 19% / 48% | 4.5 / +3.4 / 56% / 9% | 3.5 / -0.7 / 20% / 46% | 4.5 / +3.3 / 55% / 10% | 3.5 / -0.8 / 20% / 46% |
| 50-99 | 256 | 12.0 / +3.9 / 64% / 21% | 11.4 / +5.2 / 68% / 14% | 6.2 / +1.7 / 49% / 32% | 10.1 / -3.8 / 31% / 61% | 9.7 / -4.7 / 19% / 67% | 10.1 / +6.7 / 70% / 12% | 8.6 / -3.6 / 19% / 66% | 10.1 / +6.7 / 70% / 12% | 8.6 / -3.6 / 19% / 65% |
| 100-199 | 144 | 29.0 / -4.4 / 60% / 34% | 23.5 / +2.3 / 67% / 24% | 12.4 / +3.4 / 54% / 38% | 25.0 / -13.9 / 25% / 68% | 23.4 / -14.9 / 15% / 74% | 20.9 / +5.1 / 69% / 23% | 21.5 / -12.9 / 15% / 73% | 20.9 / +5.1 / 69% / 23% | 21.5 / -12.9 / 15% / 73% |
| 200-499 | 47 | 49.9 / -16.4 / 49% / 49% | 52.1 / -16.0 / 72% / 26% | 18.4 / +3.3 / 55% / 45% | 38.6 / -24.7 / 32% / 68% | 50.6 / -42.0 / 21% / 74% | 41.4 / -5.5 / 74% / 21% | 45.1 / -36.2 / 26% / 74% | 41.4 / -5.5 / 74% / 21% | 45.1 / -36.2 / 26% / 74% |
| 500+ | 9 | 823.8 / -761.8 / 44% / 56% | 593.7 / -512.8 / 56% / 44% | 557.4 / -446.6 / 67% / 33% | 773.9 / -763.0 / 11% / 89% | 587.3 / -583.3 / 11% / 89% | 595.2 / -512.3 / 56% / 44% | 585.9 / -581.9 / 11% / 89% | 595.2 / -512.3 / 56% / 44% | 586.0 / -582.0 / 11% / 89% |

## 2. Ảnh thưa và vừa (GT < 200) so với ảnh đông (GT >= 200)

| Phương pháp | MAE thưa | Bias thưa | Đếm dư % thưa | MAE đông | Bias đông | Đếm thiếu % đông |
|---|---|---|---|---|---|---|
| B1 | 8.76 | +1.57 | 50.3 | 174.27 | -136.20 | 50.0 |
| B2 | 7.80 | +2.72 | 54.1 | 139.11 | -95.82 | 28.6 |
| B3 | 4.46 | +1.58 | 37.7 | 105.07 | -69.00 | 42.9 |
| B1+M3 | 7.58 | -2.96 | 24.8 | 156.75 | -143.32 | 71.4 |
| B2+M3 | 6.80 | -3.40 | 17.8 | 136.86 | -129.00 | 76.8 |
| M1 | 6.94 | +3.62 | 54.6 | 130.45 | -86.98 | 25.0 |
| M1+M3 | 6.22 | -2.79 | 18.3 | 131.98 | -123.88 | 76.8 |
| M1+M2 | 6.94 | +3.55 | 54.0 | 130.45 | -86.98 | 25.0 |
| AutoNeg | 6.23 | -2.81 | 18.3 | 132.04 | -123.93 | 76.8 |

Ảnh đông chiếm 4.7% số ảnh, phần tổng sai số đến từ nhóm này: B1 50%, B2 47%, B3 54%, B1+M3 51%, B2+M3 50%, M1 48%, M1+M3 51%, M1+M2 48%, AutoNeg 51%.
Có 2 ảnh GT > 900, vượt số query của CountGD++ (900), nên B1/B2/M1 chắc chắn đếm thiếu ở các ảnh này.

## 3. Ảnh bị đếm dư nặng nhất

### B2 (top 15)

| Ảnh | Lớp | GT | B2 | Dư |
|---|---|---|---|---|
| 918 | sunglasses | 226 | 411 | +185 |
| 922 | sunglasses | 198 | 380 | +182 |
| 947 | sunglasses | 198 | 379 | +181 |
| 919 | sunglasses | 140 | 269 | +129 |
| 1094 | apple | 356 | 481 | +125 |
| 5247 | egg | 39 | 161 | +122 |
| 5513 | sunglasses | 141 | 242 | +101 |
| 5517 | sunglasses | 90 | 183 | +93 |
| 926 | sunglasses | 49 | 139 | +90 |
| 526 | apple | 548 | 637 | +89 |
| 950 | sunglasses | 88 | 171 | +83 |
| 6002 | lego | 36 | 118 | +82 |
| 1049 | apple | 621 | 703 | +82 |
| 5521 | sunglasses | 73 | 150 | +77 |
| 931 | sunglasses | 68 | 142 | +74 |

### B1 (top 15)

| Ảnh | Lớp | GT | B1 | Dư |
|---|---|---|---|---|
| 918 | sunglasses | 226 | 409 | +183 |
| 947 | sunglasses | 198 | 379 | +181 |
| 922 | sunglasses | 198 | 375 | +177 |
| 6002 | lego | 36 | 186 | +150 |
| 5513 | sunglasses | 141 | 277 | +136 |
| 5247 | egg | 39 | 172 | +133 |
| 919 | sunglasses | 140 | 265 | +125 |
| 1049 | apple | 621 | 739 | +118 |
| 1094 | apple | 356 | 470 | +114 |
| 5517 | sunglasses | 90 | 188 | +98 |
| 926 | sunglasses | 49 | 142 | +93 |
| 526 | apple | 548 | 641 | +93 |
| 950 | sunglasses | 88 | 179 | +91 |
| 5516 | sunglasses | 253 | 340 | +87 |
| 5521 | sunglasses | 73 | 150 | +77 |

#### summary_m1

```
m1 trên FSC-147 test: 1190 ảnh
M1 đổi mẫu so với B2 ở 20.2% ảnh

m1                           MAE   12.75  RMSE   99.17  Bias   -0.64  Đếm dư  55.4%
m1_m3                        MAE   12.14  RMSE   99.41  Bias   -8.49  Đếm dư  18.5%
b1_m3                        MAE   14.60  RMSE  127.82  Bias   -9.56  Đếm dư  25.0%
b2_m3                        MAE   12.92  RMSE  100.00  Bias   -9.31  Đếm dư  17.9%

Kiểm tra B2 chạy lại: khớp 100.0% ảnh, lệch trung bình 0.00
```

#### summary_m1m2

```
m1m2 trên FSC-147 test: 1190 ảnh
M2 tìm được lớp âm ở 7.3% ảnh, trung bình 0.07 lớp âm/ảnh, ở các ảnh có lớp âm M2 loại trung bình 0.8 hộp

m1m2                     MAE   12.75  RMSE   99.16  Bias   -0.71  Đếm dư  54.8%
                         riêng 87 ảnh có lớp âm: MAE 3.76, Bias +1.64
m1m2_m3                  MAE   12.15  RMSE   99.42  Bias   -8.51  Đếm dư  18.5%
                         riêng 87 ảnh có lớp âm: MAE 3.26, Bias -2.30
m1m2_m3_gate             MAE   12.15  RMSE   99.42  Bias   -8.51  Đếm dư  18.5%
                         riêng 87 ảnh có lớp âm: MAE 3.26, Bias -2.30

Quét ngưỡng cổng an toàn (tỉ lệ hộp bị loại tối đa), MAE của m1m2_m3 có cổng:
  r_max 0.2: MAE 12.14, tắt lớp âm ở 3 ảnh
  r_max 0.3: MAE 12.14, tắt lớp âm ở 2 ảnh
  r_max 0.4: MAE 12.14, tắt lớp âm ở 1 ảnh
  r_max 0.5: MAE 12.15, tắt lớp âm ở 0 ảnh
  r_max 0.6: MAE 12.15, tắt lớp âm ở 0 ảnh
  r_max 0.7: MAE 12.15, tắt lớp âm ở 0 ảnh
  r_max 0.8: MAE 12.15, tắt lớp âm ở 0 ảnh
  r_max 1.0: MAE 12.15, tắt lớp âm ở 0 ảnh
```

#### summary_m1m2_neg_text_clip

```
m1m2_neg_text_clip trên FSC-147 test: 1190 ảnh
M2 tìm được lớp âm ở 5.9% ảnh, trung bình 0.06 lớp âm/ảnh, ở các ảnh có lớp âm M2 loại trung bình 1.8 hộp

m1m2_neg_text_clip       MAE   12.76  RMSE   99.17  Bias   -0.76  Đếm dư  54.1%
                         riêng 70 ảnh có lớp âm: MAE 3.34, Bias +0.91
m1m2_neg_text_clip_m3    MAE   12.21  RMSE   99.42  Bias   -8.58  Đếm dư  18.4%
                         riêng 70 ảnh có lớp âm: MAE 3.66, Bias -3.03
m1m2_neg_text_clip_m3_gate MAE   12.18  RMSE   99.42  Bias   -8.55  Đếm dư  18.4%
                         riêng 70 ảnh có lớp âm: MAE 3.19, Bias -2.56

Quét ngưỡng cổng an toàn (tỉ lệ hộp bị loại tối đa), MAE của m1m2_neg_text_clip_m3 có cổng:
  r_max 0.2: MAE 12.16, tắt lớp âm ở 8 ảnh
  r_max 0.3: MAE 12.17, tắt lớp âm ở 5 ảnh
  r_max 0.4: MAE 12.17, tắt lớp âm ở 4 ảnh
  r_max 0.5: MAE 12.18, tắt lớp âm ở 3 ảnh
  r_max 0.6: MAE 12.18, tắt lớp âm ở 2 ảnh
  r_max 0.7: MAE 12.18, tắt lớp âm ở 2 ảnh
  r_max 0.8: MAE 12.18, tắt lớp âm ở 2 ảnh
  r_max 1.0: MAE 12.21, tắt lớp âm ở 0 ảnh
M4 bỏ 17 lớp âm vì CLIP cho là giống lớp cần đếm
```

## 3. Bộ dữ liệu khác (script của nhóm, cùng giao thức)

### PairTally (2 loại vật giống nhau trong mỗi ảnh)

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

### Tế bào máu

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

### OmniCount trái cây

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

### ShanghaiTech A (đám đông dày)

### shanghaitech_a: 182 mẫu

| Phương pháp | MAE | RMSE | NAE | Bias |
|---|---|---|---|---|
| B1 chỉ chữ | 140.52 | 274.93 | 0.234 | -119.64 |
| B2 + pseudo-exemplar | 113.62 | 229.18 | 0.192 | -75.32 |
| M1 | 114.23 | 230.58 | 0.193 | -76.37 |
| M1 + M3 | 172.27 | 299.06 | 0.315 | -171.39 |
| M1 + M3 + cổng M3 | 136.13 | 250.79 | 0.236 | -124.46 |
| M1 + M2 | 114.23 | 230.58 | 0.193 | -76.37 |
| M1 + M2 + M3 | 172.27 | 299.06 | 0.315 | -171.39 |
| M1 + M2 + M4 + M3 | 172.27 | 299.06 | 0.315 | -171.39 |
| AutoNeg-Count đầy đủ (M1-M4 + cổng an toàn) | 172.27 | 299.06 | 0.315 | -171.39 |
| AutoNeg-Count đầy đủ + cổng M3 | 136.13 | 250.79 | 0.236 | -124.46 |

- MAE(full) - MAE(b2) = +58.65, CI95 [+45.95, +71.75] -> có ý nghĩa
- MAE(full) - MAE(m1_m3) = +0.00, CI95 [+0.00, +0.00] -> chưa có ý nghĩa
- MAE(m4_m3) - MAE(m1m2_m3) = +0.00, CI95 [+0.00, +0.00] -> chưa có ý nghĩa
- MAE(m1m2_m3) - MAE(m1_m3) = +0.00, CI95 [+0.00, +0.00] -> chưa có ý nghĩa
- MAE(full_m3safe) - MAE(b2) = +22.51, CI95 [+14.07, +31.33] -> có ý nghĩa
- MAE(full_m3safe) - MAE(full) = -36.14, CI95 [-47.29, -25.94] -> có ý nghĩa
- MAE(m1_m3safe) - MAE(m1_m3) = -36.14, CI95 [-47.29, -25.94] -> có ý nghĩa
- M2 tìm được lớp âm ở 0/182 mẫu; M4 bỏ 0 lớp âm; cổng an toàn tắt lớp âm ở 0 mẫu

### ShanghaiTech B (đám đông thưa)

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

### CARPK (xe trong bãi)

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
