# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Claude (Claude Code)
- Mục đích sử dụng (giải thích khái niệm, gợi ý cú pháp NumPy, rà lỗi test...): Claude được dùng nhiều, vượt quá mức tra cứu cú pháp:
  - Cài môi trường, sinh dữ liệu và chạy pipeline.
  - Soạn nháp 5 dự đoán ở mục 1 của báo cáo, sau khi đã đọc tài liệu lab và trước khi chạy thí nghiệm. Tôi đã đọc, đánh giá là hợp lý và quyết định giữ nguyên làm dự đoán của mình. Sau khi có kết quả, dự đoán 2 và 5 bị lệch, được giải thích ở mục 6 của báo cáo.
  - Viết mã trong `starter/` cho CP1–CP5, gồm sửa B1–B4 và hàm `build_v2_recipe`. Tôi đã kiểm tra lại sau mỗi lần hoàn thành TODO.
  - Chạy các phép đo bổ sung và soạn nháp `REPORT.md` cùng tệp này. Tôi đã review bản nháp `REPORT.md` và `REFLECTION.md`, đồng ý với các nội dung trong đó.
  - Viết mã phần mở rộng ST1, ST2 và hai script kiểm chứng trong `stretch/`, soạn nháp `STRETCH.md`.

## 2. Kiểm chứng độc lập

- Nêu ít nhất một kết quả hoặc đoạn mã bạn đã tự kiểm chứng bằng số đo / test (và nếu công cụ AI từng gợi ý sai, nêu rõ chỗ sai và cách phát hiện):

  **Tôi tự chạy lại** (bằng đoạn lệnh do Claude viết), đo trên 60 mẫu dương đêm mưa của tập kiểm định chia theo cảnh:

  | Cấu hình | Số mẫu phát hiện được | Recall đêm mưa |
  |---|---|---|
  | `v1`, không trộn (α = 0) | 37/60 | 61,7 % |
  | Trộn `gen_pool` chưa lọc (α = 0,30) | 28/60 | 46,7 % |
  | Trộn `gen_pool` đã qua `filter_label_trust` (α = 0,30) | 59/60 | 98,3 % |

  Kết quả khớp với mục 6 của báo cáo. Dữ liệu chưa lọc làm Recall giảm 15,0 điểm % so với `v1`, trái với giả định "tăng nhẹ" trong bản nháp dự đoán 2 của AI.

  **Claude chạy trong quá trình làm bài:**
  - **Test:** 25/25 test công khai đạt; `python evaluate.py` cho 69,53/70 trên P1, P2.
  - **Dự đoán sai được phát hiện bằng số đo:** dự đoán 2 (Claude soạn nháp, tôi đã duyệt và chọn làm dự đoán của mình) cho rằng trộn `gen_pool` chưa lọc vẫn làm tăng Recall đêm mưa. Đo riêng trên dữ liệu của tôi thì Recall giảm từ 61,7 % xuống 46,7 %. Dự đoán 5 (Recall ban ngày vẫn cao) cũng sai một phần. Cả hai được giữ nguyên ở mục 1 và giải thích ở mục 6 của báo cáo.
  - **`build_v2_recipe`:** được thử trên 90 gói tự dựng từ `data/generate.py` (9 kịch bản khó, dùng seed chưa từng dùng để tinh chỉnh), mỗi gói có tập test riêng: trung bình 14,1/15. Chạy lại bằng `python stretch/stress_recipe.py`. Các kịch bản này chỉ mô phỏng theo mô tả trong đề, không bảo đảm kết quả trên gói Release Pack.
