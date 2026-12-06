# Quyết định giai đoạn mô hình

Cả nhóm chốt ngày 06/12/2026. Đây là bản cuối: ai làm khác thì báo nhóm trước. Chỉ R1 sửa file này, qua PR.
Cách chạy, cấu trúc `runs/` và quy tắc test niêm phong: [src/models/README.md](../src/models/README.md).
Kế hoạch đầy đủ (việc từng ngày của mỗi vai, quy ước, khung báo cáo, checklist nộp, rủi ro): [model_plan.md](model_plan.md).

## Phân vai

| Vai | Người | Việc chính |
|---|---|---|
| R1 | Phúc | Dữ liệu, split, gói ảnh, khung báo cáo, file dùng chung, phân tích lỗi chung |
| R2 | Học | Công cụ đánh giá, baseline, review và merge PR, chạy test duy nhất một lần, bảng so sánh |
| R3 | Khải | HOG + SVM, kiểm tra lối tắt độ sáng |
| R4 | Minh | ResNet-18 (cần GPU mạnh nhất nhóm hoặc Kaggle/Colab) |
| R5 | Loan | CLIP + head, rà soát chéo số liệu cuối cùng |

File mỗi vai được sửa: bảng phân vai trong [src/models/README.md](../src/models/README.md#phân-vai).
Lab 03 (hạn 11/12) không giao cho Phúc và Học.

## Mốc thời gian

| Ngày | Việc |
|---|---|
| 06/12 | Gắn tag `data-v1`. Từ đây số liệu chính thức chỉ chạy trên dữ liệu này |
| 09/12, 23:59 | Đóng băng mọi mô hình vào `runs/<model>/frozen/` và `frozen_main/`. Sau mốc này không ai sửa mô hình |
| 10/12 | Học chạy test đúng một lần (tag `models-frozen`) |
| 10–11/12 | Viết phần kết quả, phân tích lỗi, ghép báo cáo |
| 12/12 | Rà soát và nộp. Không thêm thí nghiệm |

## Dữ liệu

1. **Ảnh train cách ảnh val/test dưới 40 m: loại khỏi train**, giữ nguyên val/test. Đã áp dụng trong `split_v1.csv`. 47 ảnh bị loại, trong đó 19 ảnh có nhãn 0/1 (2 ảnh Bị chặn); train còn 2.509 ảnh. Lý do: hai ảnh gần nhau gần như cùng một cảnh, giữ lại thì kết quả val/test đẹp giả.
2. **61 ảnh bơm chưa kiểm tra chéo và 2 ô chờ xác nhận: giữ nhãn gốc**, ghi vào mục hạn chế. Lần kiểm tra chéo trước giữ nguyên 92% nhãn gốc.
3. **Chỉ dùng bộ ảnh `crops_v1`** (ảnh gốc từ server gán nhãn, trên Drive chung). Không tự tải hay dựng lại ảnh từ Mapillary, không dùng embedding cũ trong `data/raw/embeddings/`. Ảnh dựng lại lệch bản gốc 1,35–1,5 mức xám. Danh sách md5: [data/splits/crops_v1_md5.csv](../data/splits/crops_v1_md5.csv).
   - `crops_v1_trainval.zip`: cả nhóm. `crops_v1_test.zip`: chỉ Học.
4. **Không làm bản ảnh thu nhỏ chung** (`crops_224`, `crops_384`). Mỗi mô hình resize trong code lúc đọc ảnh, cả lúc train lẫn trong `predict.py`, để tiền xử lý lúc train và lúc test giống nhau.
5. **Đã cố định trong code:** không lật ảnh ngang; mô hình embedding dùng CLIP, không dùng DINOv2 (ảnh bơm đã được chọn bằng DINOv2); metric chính macro-F1; ngưỡng chọn trên val bằng `choose_threshold()`; test khóa trong code; định dạng file trong `runs/`.

## Mô hình và đánh giá

6. **Test cả hai biến thể dữ liệu.** Mỗi mô hình đóng băng hai thư mục: `runs/<model>/frozen/` (train_all, `--subset all`) và `runs/<model>/frozen_main/` (train_main, `--subset main`). Baseline cũng có hai bản. Mô hình để demo chọn theo macro-F1 val, trước khi mở test. Lý do: 83% ảnh Bị chặn của train là ảnh bơm; "bơm ảnh có giúp không" là một câu hỏi chính của báo cáo, và val chỉ có 35 ảnh dương.
7. **CLIP:** encoder `openai/clip-vit-base-patch16` (ViT-B/16). Thử hai head: Logistic (một lớp Linear) và MLP một lớp ẩn, chọn theo val; nếu chênh nhau nằm trong khoảng tin cậy thì lấy Logistic. Tên trong báo cáo theo head được chọn (`CLIP + Logistic` hoặc `CLIP + MLP`). ViT-L/14 chỉ thử nếu dư thời gian và tính vào giới hạn tune.
8. **HOG + SVM có hai biến thể trên cùng đặc trưng HOG:** SVM tuyến tính bằng `SGDClassifier(loss="hinge")`, ghi `history.csv` theo epoch (đây là learning curve theo epoch của báo cáo); và SVC kernel RBF, vẽ learning curve theo kích thước tập train và ghi rõ vì sao không có epoch. Bản đóng băng chọn theo val.
9. **`predict.py` nằm ở `src/models/<model>/predict.py`** với hai hàm `load(frozen_dir)` và `predict(items)`, như khung code hiện có. Trọng số (`.pt`, `.joblib`) để trong thư mục frozen (git tự bỏ qua) và upload lên Drive chung; `config.yaml` của thư mục frozen ghi link Drive và md5 của file trọng số.
10. **Giới hạn tune:** HOG + SVM và CLIP tối đa khoảng 30 cấu hình, ResNet-18 khoảng 10–15 lượt. Mọi lượt ghi vào `tuning_log.csv`. Hai cấu hình chênh nhau trong khoảng tin cậy bootstrap của val thì lấy cấu hình đơn giản hơn.

## Báo cáo và sản phẩm

11. **Báo cáo viết hai bản, tiếng Anh và tiếng Việt; nộp bản tiếng Anh.** Bản tiếng Anh là bản chính: số liệu và hình chốt ở bản tiếng Anh. Chủ mục nào viết cả hai bản của mục đó: `docs/model_report/sections/` (tiếng Việt) và `docs/model_report/sections_en/` (tiếng Anh). Hình xuất cả hai ngôn ngữ từ `plots.py`.
12. **Không deploy lên server.** Hạn 12/12 chỉ gồm báo cáo mô hình. Demo chạy trên localhost bằng `app/` (FastAPI), dùng `predict.py` của mô hình được chọn.
13. **Bỏ ảnh tự chụp** (đề cương hứa ít nhất 100 ảnh). Ghi trong mục hạn chế là thay đổi so với đề cương, kèm lý do. Ảnh đưa vào báo cáo không được lộ mặt người hay biển số và ghi "© Mapillary contributors, CC BY-SA 4.0".
14. **Test niêm phong:** không ai đặt `TEST_UNSEALED=1`, xem ảnh test hay tính số trên test trước 10/12. Xem kết quả test rồi thì không tune lại; nhãn test nghi sai chỉ ghi nhận trong phân tích lỗi.

## Việc phát sinh từ các quyết định

| Người | Việc | File |
|---|---|---|
| Phúc | Đã xong 06/12: tag `data-v1`; `references.bib`, khung bản tiếng Anh, mục Giới thiệu, mục 1, phương pháp mục 6, nháp mục 7, script `src/models/error_analysis.py` (PR #9). Còn lại: điền bảng tiền xử lý từ R3–R5; sau 10/12 chạy phân tích lỗi trên test, viết số liệu mục 6 và hoàn thiện mục 7 | `docs/model_report/` |
| Học | Review và merge PR #8, #9, #10. PR #10 (Phúc làm, theo thỏa thuận) đã sửa `evaluate_test.py` đọc cả `frozen/` và `frozen_main/`, và `plots.py` có `lang="en"`, `x="train_size"`, màu cho CLIP + Logistic. Chạy baseline hai bản (`--subset all`, `--subset main`) | `src/models/evaluate_test.py`, `src/models/plots.py` |
| Loan | Đổi `clip_model` sang `openai/clip-vit-base-patch16`; thêm lựa chọn head Logistic | `configs/models/clip_probe.yaml`, `src/models/clip_probe/` |
| Khải | Thêm biến thể `SGDClassifier(loss="hinge")` bên cạnh SVC | `configs/models/hog_svm.yaml`, `src/models/hog_svm/` |
| Chưa giao | Gắn mô hình được chọn vào `/api/predict` của `app/` để demo localhost (hiện trả 503). Chốt người làm sau 12/12 | `app/main.py` |

## Bắt đầu làm

1. `git pull`
2. Cài môi trường: `pip install -r requirements.txt` (torch bản CUDA cài riêng theo máy), rồi `nbstripout --install` (bắt buộc, xóa output notebook khi commit).
3. Giải nén `crops_v1_trainval.zip` vào `data/crops/`, ghi đè ảnh cũ nếu có.
4. `python data/crops/check_md5_trainval.py`: phải báo 0 file thiếu hoặc khác.
5. Tách nhánh của vai mình từ `main` (`r1-data`, `r2-eval`, `r3-hog-svm`, `r4-cnn`, `r5-clip`), làm xong mở PR vào `main`.

## Quy tắc để không conflict

- Mỗi người chỉ sửa file của vai mình. Cần đổi file của người khác thì nhắn chủ file hoặc mở issue.
- File dùng chung (`requirements.txt`, `.gitignore`, `.gitattributes`, `src/models/README.md`, file này, `references.bib`) chỉ Phúc sửa. Cần thêm thư viện thì nhắn Phúc.
- Không push thẳng `main`. Mọi thay đổi vào bằng PR; Học review và merge.
- Commit bảng và cấu hình trong `runs/`; không commit trọng số, embedding hay ảnh.
- Không đổi `split_v1.csv` sau tag `data-v1`.
