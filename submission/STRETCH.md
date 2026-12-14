# Phần mở rộng ST1 và ST2 · Lab Day 27

Chạy lại từ thư mục gốc của repo (sau `python run.py gen-data`):

```bash
python stretch/tune_trust.py     # ST1 -> stretch/results/st1_tune_trust.json
python stretch/hard_mining.py    # ST2 -> stretch/results/st2_hard_mining.json, fig_st2_hard_mining.png
```

Mọi phép đo dùng tập kiểm định thật chia theo cảnh, ngưỡng quyết định 0,5, cùng tổng trọng số huấn luyện và cùng luật chọn `α*` như CP5. Ngoài dữ liệu MSHV của tôi, tôi chạy thêm trên P1 và P2 để xem kết luận có lặp lại không.

## ST1 · Hiệu chỉnh ngưỡng Label Trust từ 60 mẫu kiểm tay

**Kết luận: trên dữ liệu của tôi, dò ngưỡng không làm thay đổi Recall đêm mưa (95,0 % → 95,0 %).** Nó chỉ có ích khi detector kiểm chứng (verifier) định vị kém hơn.

**Cách làm:** quét `min_iou` và `min_score` từ 0 đến 0,95 (bước 0,05), chỉ nhận cặp có `clean_precision_kept >= 0,98`, rồi chọn cặp giữ nhiều mẫu nhất. Khi nhiều cặp hoà nhau, lấy cặp gần tâm vùng hoà nhất để cách đều các mép.

| Dữ liệu MSHV | Ngưỡng (IoU; score) | Số mẫu giữ | Precision kiểm tay | `α*` | Recall đêm mưa | F1 ban ngày |
|---|---|---|---|---|---|---|
| Gốc, cố định | 0,60; 0,55 | 420 | 100 % | 0,10 | 95,0 % | 94,5 % |
| Gốc, tự dò | 0,40; 0,35 | 420 | 100 % | 0,10 | 95,0 % | 94,5 % |
| Verifier nhiễu thêm 20 px (mô phỏng), cố định | 0,60; 0,55 | 122 | 100 % | 0,10 | 95,0 % | 94,8 % |
| Verifier nhiễu thêm 20 px (mô phỏng), tự dò | 0,05; 0,35 | 418 | 100 % | 0,20 | 98,3 % | 93,4 % |

- **Vì sao không đổi:** mẫu sạch và mẫu lỗi tách nhau rất xa. Trong 60 mẫu kiểm tay, mẫu sạch có IoU thấp nhất là 0,80, còn mẫu lệch hộp hoặc thiếu vật cao nhất chỉ 0,06. Có tới 195 cặp ngưỡng cho cùng kết quả, và cặp cố định nằm trong vùng đó.
- **Khi nào có ích:** nếu verifier nhiễu thêm 20 px, ngưỡng cố định loại nhầm khoảng 300 mẫu sạch, còn tự dò giữ lại được gần hết. Dù vậy Recall chỉ tăng 3,3 điểm % (2 trên 60 mẫu dương), vì dữ liệu sim đã bù phần lớn. Trên P1, mức tăng là 1,7 điểm %; trên P2 không tăng.
- **Rủi ro của quy tắc "giữ nhiều nhất":** nó có thể đẩy `min_iou` xuống sát mép. Trên P1 (không thêm nhiễu), nó chọn 0,05 chỉ để giữ thêm 1 mẫu, mà mẫu đó không qua được ngưỡng cố định. Khi thêm nhiễu, tập giữ lại có 1–3 mẫu như vậy trên MSHV và P1, dù precision kiểm tay vẫn báo 100 %. 60 mẫu kiểm tay là quá ít để thấy các mẫu này.
- **Quyết định:** giữ ngưỡng cố định 0,60 và 0,55 cho `det-v2`. Nếu đổi verifier thì cần kiểm tay lại trước khi dò ngưỡng.

## ST2 · Hard-mining 50 % so với ngẫu nhiên 50 %

**Kết luận: hard-mining giữ F1 ban ngày tốt hơn, và lợi thế rõ dần khi `α` tăng. Đổi lại, trên dữ liệu của tôi nó cải thiện đêm mưa chậm hơn ở `α` = 0,10.**

**Cách làm:** kho sạch có 698 mẫu (291 AI sinh, 407 sim đã Targeted DR). Hard-mining giữ 349 mẫu có `|p − 0,5|` nhỏ nhất theo `v1`. Nhóm ngẫu nhiên cũng giữ 349 mẫu, lặp lại 30 lần để thấy độ dao động.

![Đường cong trộn α của hard-mining và chọn ngẫu nhiên](../stretch/results/fig_st2_hard_mining.png)

| `α` | Recall đêm mưa: mẫu khó | Recall đêm mưa: ngẫu nhiên (nhỏ nhất–lớn nhất) | F1 ban ngày: mẫu khó | F1 ban ngày: ngẫu nhiên (nhỏ nhất–lớn nhất) |
|---|---|---|---|---|
| 0,10 | 88,3 % | 94,5 % (91,7–95,0) | 95,6 % | 94,8 % (94,2–95,8) |
| 0,20 | 98,3 % | 98,3 % (98,3–98,3) | 94,2 % | 93,0 % (92,3–93,7) |
| 0,30 | 98,3 % | 98,4 % (98,3–100) | 92,5 % | 91,7 % (91,0–92,3) |
| 0,45 | 98,3 % | 99,3 % (98,3–100) | 91,7 % | 90,6 % (89,8–91,5) |
| 0,65 | 100 % | 100 % (100–100) | 90,3 % | 88,0 % (86,3–89,4) |
| 0,85 | 100 % | 100 % (100–100) | 85,8 % | 81,9 % (79,4–84,4) |

**Sau khi áp luật chọn `α*`** (F1 và Recall ban ngày không tụt quá 4 điểm %):

| Gói | Mẫu khó: `α*`, đêm mưa, F1 ban ngày | Ngẫu nhiên (trung bình 30 lần): đêm mưa, F1 ban ngày | Cả kho: `α*`, đêm mưa, F1 ban ngày |
|---|---|---|---|
| MSHV | 0,20; 98,3 %; 94,2 % | 95,7 %; 94,4 % | 0,10; 95,0 %; 94,5 % |
| P1 | 0,45; 96,7 %; 94,0 % | 94,6 %; 94,3 % | 0,20; 95,0 %; 95,1 % |
| P2 | 0,45; 98,3 %; 94,8 % | 96,9 %; 95,2 % | 0,20; 96,7 %; 95,2 % |

- **Lợi ích gián tiếp:** ở cùng `α`, hard-mining không hơn đáng kể về Recall đêm mưa. Nó cho phép dùng `α` cao hơn mà vẫn qua ràng buộc ban ngày, nhờ đó Recall đêm mưa sau khi chọn cao hơn 1,4–2,6 điểm % so với ngẫu nhiên trên cả ba gói.
- **Vì sao giữ được ban ngày:** nửa bị bỏ gồm hai phần: mẫu `v1` đoán đúng tự tin và mẫu `v1` đoán sai tự tin. Thêm lại từng phần ở `α` = 0,45 cho thấy chỉ phần thứ hai gây hại:

  | Tập huấn luyện tổng hợp (MSHV, `α` = 0,45) | F1 ban ngày | Độ lớn trọng số kênh ban ngày so với `v1` |
  |---|---|---|
  | Mẫu khó | 91,7 % | 0,91 |
  | Mẫu khó + mẫu `v1` sai tự tin (105) | 90,1 % | 0,74 |
  | Mẫu khó + mẫu `v1` đúng tự tin (244) | 92,2 % | 0,90 |

  `v1` chủ yếu dựa vào kênh ban ngày. Mẫu đêm mưa mà nó sai tự tin buộc mô hình giảm trọng số các kênh đó, nên ban ngày kém đi. P1 và P2 cho cùng chiều.
- **Mặt trái:** tên "mẫu khó" dễ gây hiểu nhầm. `|p − 0,5|` nhỏ chọn mẫu `v1` **phân vân**, và bỏ qua 105 mẫu `v1` sai tự tin. Chính các mẫu đó dạy nhiều nhất về đêm mưa: ở `α` = 0,10, thêm chúng vào nhóm mẫu khó thì Recall đêm mưa tăng từ 88,3 % lên 98,3 %, còn thêm mẫu `v1` đúng tự tin thì giảm xuống 83,3 %. P1 và P2 cho cùng chiều. Vậy cùng một nhóm mẫu vừa giúp đêm mưa vừa hại ban ngày, và hard-mining bỏ nhóm này nên đánh đổi theo hướng bảo vệ ban ngày.

## Công cụ kiểm chứng kèm theo (không thuộc ST1, ST2)

- `python stretch/verify_report.py`: đo lại các số trong `REPORT.md` không có sẵn trong `results/`.
- `python stretch/stress_recipe.py`: thử `build_v2_recipe` trên 9 kịch bản khó tự dựng, mỗi kịch bản 10 gói, mỗi gói có tập test riêng. Trung bình đạt 14,1/15 theo công thức điểm của `evaluate.py`; kịch bản yếu nhất là rớt tín hiệu 42 % (0,89/1, gói thấp nhất 0,57). Đây không phải gói Release Pack, nên chỉ là ước lượng.

## Giới hạn

- `α*` được chọn và đo trên cùng tập kiểm định. Đêm mưa chỉ có 60 mẫu dương, nên 1 mẫu tương đương 1,7 điểm %; chênh lệch 1–3 điểm % chưa đủ để kết luận chắc chắn.
- P1 và P2 sinh từ cùng bộ sinh dữ liệu với gói của tôi, nên chúng không thay được dữ liệu thật độc lập.
- Không thay đổi nào ở đây được đưa vào `starter/` hay `det-v2`. Trước khi dùng hard-mining, cần đo lại trên cảnh đêm mưa chưa từng dùng.
