# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603432
- **Họ và tên:** Nguyễn Văn Huy
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall đêm mưa sẽ **tăng giả**. Các khung liền kề trong cùng một cảnh gần giống nhau, nên khi chia theo khung, mô hình đã gặp bản gần trùng của mẫu kiểm định lúc huấn luyện. Nhóm đêm mưa có ít cảnh nên bị thổi phồng rõ. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Recall đêm mưa có thể tăng nhờ có thêm mẫu đúng miền, nhưng tăng ít hơn dữ liệu đã lọc vì nhãn ảo giác kéo lệch biên quyết định. Ban ngày sẽ giảm nhẹ, chủ yếu ở F1/Precision do báo động giả tăng. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không. Lặp lại chỉ tăng trọng số của 24 khung cũ, không thêm cảnh mới. Xét riêng nhóm này, lượng thông tin vẫn chỉ tương đương tối đa 24 mẫu; `ESS` của cả tập sẽ thấp hơn nhiều so với số lượt danh nghĩa. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Nhiễu khớp thống kê log thật (Targeted DR) tốt hơn, vì nó sửa đúng phần lệch thang đo và tỷ lệ rớt tín hiệu. Nhiễu quá rộng xoá phần lớn đặc trưng phân biệt hai lớp, nên có thể không hơn bao nhiêu so với dữ liệu mô phỏng gốc. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | `day_clear_f1` trên tập kiểm định thật sẽ giảm và cảnh báo sớm nhất, do Precision giảm khi báo động giả tăng. `day_clear_recall` có thể vẫn cao, nên chỉ nhìn Recall sẽ dễ bỏ sót. |

> **Nguồn số liệu:** số chính lấy từ `results/` (chạy `python run.py all`). Các phép đo bổ sung ở mục 3–6 (hậu quả của B2–B4, trộn `gen_pool` theo từng loại lỗi nhãn, thử 20 seed) chạy lại bằng `python stretch/verify_report.py`, kết quả lưu ở `stretch/results/report_checks.json`.

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = 96,7 %, đêm mưa `night_rain` = 61,7 %, `macro_recall` = 87,1 %.
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = 90,9 %, độ thổi phồng `optimism_gap` = +29,2 điểm %.
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`): 
  - **Điểm tổng che ca hiếm vì tỷ trọng mẫu:** Recall toàn tập vẫn đạt 89,5 % do `day_clear` chiếm 360/612 khung kiểm định, còn `night_rain` chỉ có 120. `macro_recall` (87,1 %) cũng chưa đủ rõ; phải nhìn riêng từng lát cắt mới thấy 61,7 %.
  - **Chia theo khung làm mô hình "gặp trước" cảnh kiểm định:** 216 cảnh nằm ở cả hai phía và 100 % khung kiểm định bị rò rỉ. Các khung cùng cảnh có nền gần như giống hệt, nên mô hình chỉ cần nhớ nền của cảnh.
  - **Vì sao đêm mưa bị nặng nhất:** khi chia đúng, tập huấn luyện chỉ có 2 cảnh đêm mưa (12 khung). Khi chia theo khung, nó được thấy khung của cả 22 cảnh. Ban ngày vốn đã có nhiều cảnh huấn luyện nên gần như không đổi (96,7 % so với 96,5 %).
  - **Giới hạn:** con số 90,9 % chỉ dựa trên 22 mẫu dương (bản chia đúng có 60), nên độ lớn chính xác của `optimism_gap` còn dao động.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | 640 | Sinh theo điều kiện đêm mưa, còn lẫn nhãn ảo giác, mẫu trùng và mẫu rò rỉ |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | Loại 220 (thiếu vật 73, lệch hộp 73, vật ma 74); còn 420 | Precision mẫu sạch trên tập kiểm tay = 100 % (40/40 mẫu được giữ đều sạch; 20/20 mẫu lỗi bị loại). Vì chỉ kiểm tay 40 mẫu được giữ, tỷ lệ lỗi thật vẫn có thể tới khoảng 7 % (độ tin cậy 95 %) |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | Loại 129 (rò rỉ 26, trùng lặp 103); còn 291 | Khử rò rỉ chạy trước khử trùng. Thử ngưỡng từ 0,90 đến 0,99 đều ra cùng kết quả, nên mức 0,95 không nhạy. Đo thử khi giữ lại mẫu rò rỉ: Recall đêm mưa ở `α` = 0,10–0,30 không đổi trên dữ liệu này, nhưng vẫn phải loại vì tập kiểm định không còn độc lập với dữ liệu huấn luyện |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | 215,3 | So với số lượt danh nghĩa = 852 lượt (chỉ bằng 25 %), thấp hơn cả 684 khung gốc. Trọng số dồn vào 12 khung của 2 cảnh đêm mưa, nên lặp lại không tạo thêm thông tin mới. Recall đêm mưa có tăng lên 80,0 % do đổi trọng số, nhưng vẫn kém 95,0 % của dữ liệu tổng hợp đã lọc |

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = 19,9 %, khoảng cách chuẩn L2 `mean_l2_gap` = 8,17.
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json` (`real_only`, `raw_sim`, `wide_dr`, `targeted_dr`): 

  | Cấu hình | Recall đêm mưa | Recall ban ngày | F1 ban ngày |
  |---|---|---|---|
  | `real_only` | 61,7 % | 96,7 % | 97,2 % |
  | `raw_sim` | 73,3 % | 46,1 % | 54,1 % |
  | `wide_dr` | 68,3 % | 96,1 % | 96,1 % |
  | `targeted_dr` | 98,3 % | 92,2 % | 91,2 % |

  - **`raw_sim` hỏng vì lệch miền:** trung bình kênh của sim lệch xa log thật (`mean_l2_gap` = 8,17), biên độ kênh cũng khác và sim không có rớt tín hiệu. Mô hình phải dung hoà hai miền khác thang đo nên biên quyết định bị kéo lệch. Hậu quả lộ ra ở ban ngày (Recall còn 46,1 %); nếu chỉ nhìn đêm mưa sẽ tưởng `raw_sim` có ích.
  - **`wide_dr` sửa được độ lệch tâm nhưng xoá mất tín hiệu:** rớt 78 % phần tử nghĩa là chỉ còn khoảng 22 % đặc trưng, lại thêm nhiễu ±340 % làm lẫn hai lớp. Ban ngày an toàn vì dữ liệu này gần như chỉ là nhiễu, nhưng đêm mưa học được rất ít. Chạy 20 seed, Recall đêm mưa dao động từ 60 % đến 80 %.
  - **`targeted_dr` tốt nhất ở đêm mưa** vì khớp đúng tâm, biên độ và tỷ lệ rớt tín hiệu của log thật (20 seed đều đạt 98,3 %). Cái giá là F1 ban ngày giảm 6,0 điểm % ở tỷ lệ trộn 0,30, nên cần ràng buộc bảo vệ ở CP5.

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = 0,10; các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4,0 %`): 0,20; 0,30; 0,45; 0,65; 0,85 (F1 ban ngày từ 92,9 % xuống 81,7 %, đều dưới mức tối thiểu 93,2 %). Riêng 0,20 và 0,30 vẫn qua được nếu chỉ xét Recall ban ngày (đường trong `fig_cp5_mixing.png`), chính F1 mới phát hiện báo động giả tăng (nếu không có tỷ lệ nào bị loại, ghi `không có` và đối chiếu thêm `precision` ban ngày trong `candidate_v2.json`).
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = 0,55 (FPR ban ngày = 3,3 %), sai số hiệu chuẩn `ECE` = 0,044. Ở ngưỡng 0,50, FPR ban ngày là 6,7 %, vượt mức 5 %. Nâng lên 0,55 đưa FPR về 3,3 %, đổi lại Recall đêm mưa giảm từ 95,0 % xuống 90,0 %.
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): đêm mưa = 61,7 %, F1 ban ngày = 97,2 %.
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = 71,7 %, F1 ban ngày = 71,0 %.
  - `det-v2` đã lọc + Targeted DR tại `α*`: đêm mưa = 95,0 %, F1 ban ngày = 94,5 % (ở ngưỡng 0,50; tại ngưỡng 0,55 lần lượt là 90,0 % và 95,5 %).
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành? 
  - 80 % tập test này là mẫu đêm mưa AI sinh, lấy từ chính kho dữ liệu dùng để huấn luyện. Nó đo mức độ mô hình khớp với bộ sinh ảnh, không đo khả năng hoạt động ngoài thực tế.
  - Nó chọn sai: điểm cao nhất (98,7 %) nằm ở α = 0,45–0,65, trong khi các mức này đã bị loại vì F1 ban ngày thật chỉ còn 90,9 % và 88,2 %. Ở α = 0,85 nó vẫn báo 96,2 % dù F1 ban ngày thật còn 81,7 %.
  - Vai trò của nhóm bảo vệ: Recall đêm mưa thật cũng tăng dần tới 100 % khi tăng `α`, nên nếu chỉ tối ưu ca hiếm thì luôn chọn `α` quá cao. Ràng buộc `day_clear` chặn điều đó: nó giữ `α*` ở 0,10. `macro_recall` không đủ chặt, vì nó cao nhất ở α = 0,20, là mức đã làm F1 ban ngày tụt quá 4 điểm %.
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa? 
  - **B1** (`audit.py`, `optimism_gap`): phép trừ bị ngược. Nếu không sửa, độ thổi phồng hiện là −29,2 thay vì +29,2 điểm %, dễ bị hiểu là chia theo khung "khắt khe hơn".
  - **B2** (`label_trust.py`, `box_area`): hai cạnh cùng âm nhân ra diện tích dương, nên hai hộp rời nhau vẫn có IoU khác 0. Đo bằng cách cài lại lỗi: 63/73 mẫu lệch hộp bị tính sai IoU (giá trị đúng là 0; giá trị sai từ −0,15 đến 0,41).
    - Kết quả lọc vẫn là 420 mẫu, vì ngưỡng 0,60 cao hơn mọi IoU sai. Đây là nhờ ngưỡng đủ chặt, không phải vì lỗi vô hại: hạ `min_iou` xuống 0,30 thì lọt 2 mẫu lỗi, xuống 0,10 thì lọt 7 mẫu, trong khi bản đã sửa vẫn giữ đúng 420.
    - Trường hợp xấu nhất, hai hộp rời hẳn nhau `[0,0,10,10]` và `[20,20,30,30]` được tính IoU = 1,0 và qua được mọi ngưỡng.
  - **B3** (`sim_adapt.py`, `channel_mean_std`): gộp cả ma trận thành một mean/std. Đây là lỗi gây hại nặng nhất khi đo bằng cách cài lại lỗi: `targeted_dr` chỉ đạt Recall đêm mưa 58,3 % (bản đã sửa: 98,3 %), thấp hơn cả `real_only` (61,7 %), và F1 ban ngày 79,6 % (bản đã sửa: 91,2 %).
    - Nguyên nhân: các kênh của sim rất khác nhau (mean từ −2,96 đến 3,07; std từ 0,19 đến 4,31), nhưng bản lỗi dùng chung mean 0,02 và std 2,27 cho mọi kênh. Phần lệch dương và âm triệt tiêu nhau nên con số gộp trông như không có lệch tâm.
    - Hậu quả: sau khi căn chỉnh, tâm dữ liệu sim vẫn cách log thật 3,02 (chuẩn L2), so với 0,09 ở bản đã sửa. Dữ liệu mang tên `targeted_dr` nhưng thực chất chưa về miền thật.
  - **B4** (`mixing.py`, `expected_calibration_error`): lấy trung bình đều giữa các khoảng xác suất. Nếu không sửa, `ECE` của `det-v2` bị báo 0,074 thay vì 0,044, vì các khoảng chỉ có 13–39 mẫu được tính ngang với khoảng có hơn 200 mẫu.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all` (dự đoán nào đúng, nào lệch, và vì sao, dựa trên số đo từ dữ liệu `MSHV` của bạn): 
  1. **Đúng.** Recall đêm mưa tăng giả 29,2 điểm % (61,7 % lên 90,9 %), vì tập huấn luyện đã thấy cả 22 cảnh đêm mưa.
  2. **Sai ở đêm mưa, đúng chiều ở ban ngày.** Tôi nghĩ Recall đêm mưa vẫn tăng nhẹ nhờ có thêm mẫu đúng miền. Đo riêng `gen_pool` chưa lọc ở α = 0,30, nó giảm từ 61,7 % xuống 46,7 %, Precision còn 36,4 %; F1 ban ngày giảm từ 97,2 % xuống 89,4 %.

     | Dữ liệu trộn (α = 0,30) | Số mẫu | Recall đêm mưa | Precision đêm mưa |
     |---|---|---|---|
     | Chỉ mẫu qua cổng nhãn | 420 | 98,3 % | 98,3 % |
     | Thêm mẫu thiếu vật | 493 | 73,3 % | 50,0 % |
     | Thêm mẫu lệch hộp | 493 | 75,0 % | 58,4 % |
     | Thêm mẫu vật ma | 494 | 58,3 % | 67,3 % |
     | Toàn bộ, chưa lọc | 640 | 46,7 % | 36,4 % |

     - **Chỗ tôi nghĩ sai:** tôi coi nhãn ảo giác như nhiễu ngẫu nhiên, chỉ làm giảm bớt lợi ích. Thực tế đây là lỗi có hệ thống: mẫu thiếu vật và lệch hộp đều mang nhãn 1 nhưng đặc trưng giống lớp 0, còn mẫu vật ma thì ngược lại. Mô hình học từ mẫu sạch đoán trái nhãn ở toàn bộ 220 mẫu này.
     - **Hậu quả:** 34 % mẫu dạy ngược đủ để đảo chiều trọng số của nhóm kênh đặc trưng đêm mưa (kênh 16–21): độ tương đồng cosine với mô hình học từ dữ liệu sạch là −0,67, trong khi `v1` là +0,88. Vì vậy thêm dữ liệu bẩn tệ hơn không thêm gì, ở cả 4 mức α đã thử (0,10–0,45).
     - Con số 71,7 % ở mục 5 là trộn cả `gen_pool` lẫn sim thô, nên không dùng để kết luận riêng cho `gen_pool`.
  3. **Đúng.** `ESS` chỉ 215,3 so với 852 lượt danh nghĩa. Dữ liệu của tôi có 12 khung đêm mưa để huấn luyện, không phải 24 như trong câu hỏi, nên thông tin thật còn ít hơn.
  4. **Đúng.** `targeted_dr` đạt 98,3 % so với 68,3 % của `wide_dr`. `wide_dr` cũng không hơn `raw_sim` ở đêm mưa (73,3 %), nhưng giữ ban ngày tốt hơn hẳn (96,1 % so với 46,1 %).
  5. **Đúng một phần.** F1 ban ngày giảm từ 97,2 % xuống 81,7 % ở α = 0,85. Nhưng tôi nghĩ Recall ban ngày vẫn cao, thực tế nó cũng giảm về 81,7 %: mẫu đêm mưa tổng hợp lấn át nên mô hình giảm trọng số các đặc trưng ban ngày, sinh cả báo động giả lẫn bỏ sót. F1 chỉ cảnh báo sớm hơn ở mức `α` thấp (0,20–0,30).
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`: 
  1. **Kiểm định lại trên cảnh đêm mưa thật chưa từng dùng.** `α*` và ngưỡng đều được chọn trên cùng tập kiểm định, nên 90,0 % có thể lạc quan. Tập này chỉ có 20 cảnh đêm mưa, cần tính khoảng tin cậy theo cảnh thay vì theo khung.
  2. **Phát lại nhật ký** của `v1` và `v2` trên cùng log thật, so sánh số lần bỏ sót và báo động giả theo từng lát cắt.
  3. **Kiểm thử vòng kín** trong mô phỏng: đo va chạm, khoảng cách dừng và số lần phanh nhầm, vì Recall theo khung không cho biết robot có dừng kịp hay không.
  4. **Cổng phát hành:** chỉ phát hành nếu đêm mưa tốt hơn `v1` rõ rệt, F1 ban ngày không tụt quá 4 điểm % và FPR ban ngày không quá 5 %. Sau đó chạy ngầm (shadow mode) trước khi cho điều khiển thật, có sẵn phương án quay về `v1`.
