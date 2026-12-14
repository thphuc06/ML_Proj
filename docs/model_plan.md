# Kế hoạch giai đoạn mô hình — Nhóm 11 (hạn nộp 18/12, dời từ 12/12)

Bản kế hoạch soạn ngày 4/12, cập nhật ngày 6/12 theo các quyết định cả nhóm đã chốt.
Khi hai file khác nhau, [model_decisions.md](model_decisions.md) là bản đúng. Cách chạy code, cấu trúc `runs/` và quy tắc test niêm phong: [src/models/README.md](../src/models/README.md).
Ô `[x]` là việc đã xong (cập nhật 14/12 theo nội dung repo và báo cáo).

## 1. Tình trạng

Dữ liệu đã khóa ngày 6/12 (tag `data-v1`). Code mô hình bắt đầu được ngay; số liệu chính thức chạy trên `data-v1`.

- Nhãn: `data/splits/split_v1.csv`, gộp nhãn cuối bộ chính và 2.000 ảnh bơm (nhãn v2). Ảnh "Không đủ thông tin" (I) đã loại. Đã loại khỏi train 47 ảnh cách ảnh val/test dưới 40 m (19 ảnh có nhãn 0/1).
- Số ảnh dùng được (ảnh / Bị chặn): train 2.509 / 695 (bộ chính 1.114 / 118, ảnh bơm 1.395 / 577), val 242 / 35, test 459 / 47. Chia theo đường: train 85 đường, val 3, test 4.
- Ảnh: bộ `crops_v1` (ảnh cắt gốc từ server gán nhãn) trên Drive, kèm danh sách md5 `data/splits/crops_v1_md5.csv`.
- Đề cương đã định 3 họ mô hình (HOG + SVM, CNN fine-tune, embedding pretrained + bộ phân loại tuyến tính), baseline lớp đa số và macro-F1 làm metric chính.

**Sáu điểm từ báo cáo dữ liệu mà mọi mô hình phải tính tới:**
- Train có 27,7% ảnh dương, val 14,5%, test 10,2%. Ngưỡng quyết định phải chọn trên val; loss của train và val không so trực tiếp được.
- 83% ảnh dương của train là ảnh bơm, khác miền với bộ chính (AUC phân loại miền 0,70–0,95). Mỗi mô hình chạy thêm biến thể chỉ train trên bộ chính.
- Ảnh Bị chặn tối hơn (AUC độ sáng 0,37). Phải kiểm tra mô hình có học lối tắt theo độ sáng không.
- Không dùng DINOv2 cho mô hình embedding. Ảnh bơm được chọn bằng DINOv2 + logistic, nên ảnh dương của train đã thiên về chính embedding này; kết quả sẽ đẹp giả. Dùng CLIP như đề cương.
- Test chỉ có 47 ảnh dương nên khoảng tin cậy rộng. Báo cáo bootstrap theo đường và không kết luận từ chênh lệch nhỏ.
- Val chỉ có 35 ảnh dương. Thử quá nhiều cấu hình rồi chọn cái cao nhất trên val sẽ khớp nhầm vào val; số lượt tune có giới hạn (mục 4.3).

Còn nợ theo đề cương nhưng không chặn báo cáo mô hình: rà soát nội dung nhạy cảm trước khi demo, ghi chú việc bỏ 100 ảnh tự chụp, gắn mô hình vào app chạy localhost (mục 6).

## 2. Lịch 4/12–12/12

Mốc cứng là 23:59 ngày 9/12: sau đó không ai sửa mô hình, và R2 chạy test đúng một lần vào 10/12. Ngày 12/12 chỉ để rà soát và nộp, không thêm thí nghiệm.

| Ngày | Việc |
|---|---|
| 4/12 | [x] Khung code cho 5 vai (PR #6) |
| 6/12 | [x] Chốt quyết định, tag `data-v1`, bộ ảnh `crops_v1`, khung báo cáo song ngữ |
| 6–9/12 | [x] R3–R5 huấn luyện và tune trên train/val; R2 review và merge PR |
| 8/12 | [x] Mốc cảnh báo: mỗi mô hình phải có `history.csv` đầu tiên |
| 9/12, tối | [x] R2 lập bảng so sánh trên val, chọn mô hình cho demo; 23:59 đóng băng mọi mô hình |
| 10/12 | [x] Tag `models-frozen`; R2 chạy test một lần (21:31–21:44, `runs/test/run_metadata.json`) |
| 10–14/12 | [x] Viết phần kết quả, phân tích lỗi, ghép báo cáo |
| 12/12 → 18/12 | Rà soát và nộp bản tiếng Anh. Hạn nộp dời sang 18/12. Phân tích lỗi, Hạn chế và rà số xong 14/12 (PR #24–#26); còn nộp |

## 3. Chia việc theo vai trò

Mỗi vai sở hữu riêng một nhóm file và một phần báo cáo. Không ai sửa file của vai khác; cần đổi thì mở issue hoặc nhắn chủ file. Ba vai mô hình (R3–R5) chỉ đọc dữ liệu qua `data.py` và chỉ xuất kết quả theo định dạng ở mục 4.5, nên làm song song hoàn toàn. Danh sách file chính xác của từng vai: bảng phân vai trong `src/models/README.md`.

| Vai | Người | Mục báo cáo viết (cả bản tiếng Việt và tiếng Anh) |
|---|---|---|
| R1. Dữ liệu và ghép báo cáo | Phúc | Giới thiệu bài toán; Dữ liệu và cách đánh giá; Phân tích lỗi chung; Hạn chế |
| R2. Đánh giá, baseline, gác cổng test | Học | Kết quả và so sánh; Overfitting/underfitting tổng hợp |
| R3. HOG + SVM | Khải | Mục HOG + SVM; kiểm tra lối tắt độ sáng |
| R4. ResNet-18 | Minh | Mục ResNet-18 (có sơ đồ kiến trúc) |
| R5. CLIP + head | Loan | Mục CLIP; rà soát chéo số liệu báo cáo |

R4 cần GPU mạnh nhất nhóm (hoặc Kaggle/Colab). R3 chạy CPU được. R5 chạy CPU được với CLIP ViT-B/16 (khoảng 0,19 giây/ảnh), chỉ cần GPU nếu thử ViT-L/14.

### R1. Dữ liệu và ghép báo cáo (Phúc)
- [x] Chốt quyết định với nhóm; sinh `data/splits/split_v1.csv` (cột: item, file, split, street_id, label, phase, stratum, is_main), ghi md5, tag `data-v1`.
- [x] Lấy ảnh cắt gốc từ server, đóng gói `crops_v1_trainval.zip` và `crops_v1_test.zip` kèm danh sách md5 và script kiểm tra. Không làm bản ảnh thu nhỏ chung (quyết định 4).
- [x] `src/models/data.py`: `load_split(split, subset="all"|"main")` và Dataset PyTorch trả về (ảnh, nhãn, item); gọi với test báo lỗi trừ khi đặt `TEST_UNSEALED=1`.
- [x] File dùng chung `requirements.txt`, `.gitignore`, `references.bib`; chặn đưa lên Git trọng số, embedding và tấm ảnh val/test. Ai cần thêm thư viện thì nhắn R1.
- [x] Khung LaTeX `docs/model_report/` song ngữ (`main.tex`, `main_en.tex`, mỗi vai một cặp file trong `sections/` và `sections_en/`), build bằng `sh make.sh` hoặc `sh make.sh en`.
- [x] Viết Giới thiệu bài toán và Dữ liệu và cách đánh giá: bảng split v1, lý do của tỷ lệ, việc loại ảnh gần val/test, hai biến thể train, cách đánh giá. Phần EDA chỉ dẫn tới báo cáo dữ liệu.
- [x] Công cụ phân tích lỗi `src/models/error_analysis.py`, phương pháp của mục Phân tích lỗi, nháp mục Hạn chế.
- [x] Khi R3–R5 gửi số: điền bảng tiền xử lý theo mô hình (PR #15, #17, #18).
- [x] 10–11/12 (xong 14/12, PR #24): Phân tích lỗi chung sau khi có dự đoán test (`TEST_UNSEALED=1 python src/models/error_analysis.py --split test`): tấm ảnh các ca sai của cả 3 mô hình, xếp theo loại (xe cạnh lối đi còn trống, lối hẹp, bị che, góc nhìn khó, ảnh tối), có giả thuyết vì sao sai. Ảnh đưa vào báo cáo không được lộ mặt người hay biển số (làm mờ nếu còn rõ) và ghi "© Mapillary contributors, CC BY-SA 4.0". Thấy nhãn test nghi sai thì chỉ ghi nhận, không sửa.
- [x] 11–12/12 (xong 14/12): Hoàn thiện mục Hạn chế, ghép báo cáo, chạy checklist trước khi nộp (mục 5), build PDF.
- [ ] Nộp bản tiếng Anh (`docs/model_report/model_report_en.pdf`) trước hạn 18/12.

### R2. Đánh giá, baseline, gác cổng test (Học)
- [x] `eval.py`: accuracy, precision/recall/F1 từng lớp, macro-F1, PR-AUC (Average Precision), confusion matrix; `choose_threshold()` chọn ngưỡng tối đa macro-F1 trên val; bootstrap theo đường (1.000 lần) cho khoảng tin cậy 95%; bootstrap ghép cặp cho hiệu macro-F1 giữa hai mô hình (căn cứ để nói mô hình nào hơn). Có sẵn từ khung PR #6, Học review.
- [x] `plots.py`: learning curve, confusion matrix, đường PR cùng một kiểu hình; có `lang="en"` và `x="train_size"` (PR #10). R3–R5 gọi hàm này, không tự vẽ kiểu riêng.
- [x] `evaluate_test.py` đọc `runs/*/frozen/` và `runs/*/frozen_main/` (PR #10).
- [x] Review PR #8, #9, #10 (đặc biệt #10, vì Phúc sửa file của Học).
- [x] Baseline lớp đa số hai bản (`--subset all` và `--subset main`), đóng băng vào `runs/baseline/frozen/` và `frozen_main/`.
- [x] 6–9/12: Review và merge PR của R3–R5: đúng định dạng đầu ra, có `config.yaml`, không đọc test.
- [x] 9/12, tối: Trước khi mở test, lập bảng so sánh trên val (3 mô hình × 2 biến thể + baseline) và chốt mô hình cho demo theo val. Chạy lại `predict.py` của từng mô hình trên val ở máy mình, so với `preds_val.csv` của chủ mô hình để chắc trọng số và tiền xử lý không lệch khi chuyển máy.
- [x] 10/12: Sau tag `models-frozen`, chạy test một lần cho 3 mô hình, 2 biến thể và baseline. Chỉ R2 chạy test. Đo thời gian dự đoán mỗi ảnh của cả 3 mô hình trên cùng một máy (CPU; thêm GPU nếu máy có).
- [x] 10–11/12: Bảng so sánh chính, confusion matrix từng mô hình, khoảng tin cậy; recall lớp Bị chặn ở ngưỡng đã chọn và đường PR; bảng train/val/test cho kết luận overfitting/underfitting. Kết quả theo từng đường chỉ báo khi đường đó đủ ảnh dương. Báo R1 và R3 khi `runs/test/<model>/{all,main}/preds_test.csv` đã có.

### R3. HOG + SVM (Khải)
- [x] Đặc trưng HOG trên ảnh xám đã resize (thử 128 và 256), có thể nối histogram màu HSV; StandardScaler fit trên train.
- [x] Hai biến thể: SVM tuyến tính huấn luyện bằng `SGDClassifier(loss="hinge")` theo epoch (learning curve theo epoch), và SVC kernel RBF (learning curve theo số ảnh train, `plot_learning_curves(..., x="train_size")`). Tune C, gamma, class_weight bằng Grid Search với `PredefinedSplit` trên val, không dùng CV ngẫu nhiên vì sẽ trộn đường.
- [x] Chạy biến thể chỉ train trên bộ chính (`--subset main`) với cấu hình tốt nhất.
- [x] Baseline độ sáng: logistic chỉ trên độ sáng trung bình ảnh, chạy trên val.
- [x] 9/12, 23:59: Đóng băng `runs/hog_svm/frozen/` và `frozen_main/`.
- [x] 10–11/12: Viết mục HOG + SVM; dùng dự đoán test của cả 3 mô hình để tính F1 theo nhóm độ sáng (kiểm tra lối tắt; bảng `by_brightness.csv` của `error_analysis.py` dùng được).

### R4. ResNet-18 (Minh)
- [x] Kiểm tra ngay `torch.cuda.is_available()` trên máy; không được thì dùng Kaggle/Colab.
- [x] ResNet-18 pretrained ImageNet (torchvision), thay lớp cuối bằng 1 logit. Loss BCEWithLogits có `pos_weight`; AdamW; learning rate riêng cho backbone và head; scheduler cosine; early stopping theo macro-F1 val.
- [x] Tune kích thước đầu vào (224 so với 384, vì lối hẹp có thể mất khi thu nhỏ), learning rate, weight decay, mức augmentation, có/không đóng băng các khối đầu. Random Search khoảng 10–15 lượt, ghi log từng lượt.
- [x] Biến thể chỉ train trên bộ chính; nếu kịp, chạy 3 seed cho cấu hình cuối và báo trung bình ± độ lệch trên val.
- [x] 9/12, 23:59: Đóng băng `runs/cnn/frozen/` và `frozen_main/` (trọng số `.pt`, cấu hình, ngưỡng).
- [x] 10–11/12: Viết mục ResNet-18: sơ đồ kiến trúc, số tham số (đếm bằng code, không chép), hàm kích hoạt (ReLU, sigmoid ở đầu ra), nhận xét learning curve, 3–5 ca sai riêng của mô hình.

### R5. CLIP + head (Loan)
- [x] Đổi `clip_model` trong `configs/models/clip_probe.yaml` sang `openai/clip-vit-base-patch16` (ViT-B/16).
- [x] Trích embedding một lần cho mọi ảnh train và val của `split_v1` từ `crops_v1` (không dùng embedding cũ trong `data/raw/embeddings/`), khóa theo mã item; chưa trích ảnh test, test chạy qua `predict.py` ngày 10/12; ghi rõ tên checkpoint. ViT-L/14 chỉ thử nếu dư thời gian.
- [x] Head viết bằng PyTorch để có learning curve theo epoch: Logistic (một lớp Linear) và MLP một lớp ẩn (ReLU, dropout). Loss BCE có trọng số lớp, Adam, weight decay. Random Search lr, weight decay, số nơ-ron ẩn, dropout. Chọn head theo val; chênh nhau trong khoảng tin cậy thì lấy Logistic.
- [x] Biến thể chỉ train trên bộ chính.
- [x] 9/12, 23:59: Đóng băng `runs/clip_probe/frozen/` và `frozen_main/`.
- [x] 10–11/12: Viết mục CLIP (trích dẫn CLIP). Có sơ đồ kiến trúc (ảnh → encoder CLIP đóng băng → embedding → Linear → ReLU → Dropout → Linear → sigmoid, hoặc chỉ Linear → sigmoid nếu chọn Logistic), số tham số đếm bằng code, tách rõ phần encoder (không train) và phần head (có train), hàm kích hoạt.
- [x] 11/12 (R1 làm thay ngày 14/12): Rà soát chéo: mọi số trong báo cáo phải khớp với file trong `runs/`. R5 là người kiểm tra cuối vì không viết các mục kết quả chung.

## 4. Quy ước chung (cả nhóm theo, ai làm khác phải báo)

Các quy ước này là "hợp đồng" giữa các vai. Giữ đúng thì R2 ghép kết quả và R1 ghép báo cáo mà không phải sửa code của ai.

### 4.1 Dữ liệu
- Lớp dương là 1 = Bị chặn, 0 = Còn lối đi. Ảnh "Không đủ thông tin" (I) bị loại.
- Chỉ đọc dữ liệu qua `data.py`. Mọi `config.yaml` ghi md5 của `split_v1.csv` (`runlog` tự ghi).
- Hai biến thể dữ liệu: train_all (`--subset all`, bộ chính + ảnh bơm) và train_main (`--subset main`, chỉ bộ chính). Val dùng chung cho cả hai.
- Tỷ lệ chia là hệ quả của việc chia theo đường, không phải chọn trước: 78/8/14 (train/val/test, tính cả ảnh bơm) và 61/13/25 nếu chỉ tính bộ chính.

### 4.2 Đầu vào và augmentation
- Ảnh gốc là ảnh cắt 640×640. Mỗi mô hình tự resize và chuẩn hóa trong code, cả lúc train và trong `predict.py`, và ghi rõ trong config.
- Không lật ngang: vỉa hè luôn nằm bên phải ảnh do quy tắc cắt, lật sẽ tạo cảnh không có trong dữ liệu thật.
- Mô hình học sâu nên có dao động độ sáng/tương phản, để giảm nguy cơ học lối tắt theo độ sáng.

### 4.3 Metric và ngưỡng
- Metric chính: macro-F1 (theo đề cương). Báo kèm precision, recall, F1 của lớp Bị chặn, PR-AUC và accuracy. Accuracy phải ghi chú: luôn đoán 0 đã đạt 85,5% trên val và 89,8% trên test.
- Recall của lớp Bị chặn được nêu riêng trong thảo luận, vì một ảnh bị chặn bị bỏ sót là một điểm không được rà soát.
- Ngưỡng chọn trên val bằng `choose_threshold()` (tối đa macro-F1), rồi đóng băng. Mọi số trên test dùng ngưỡng này.
- Mô hình cho demo được chọn theo macro-F1 trên val, không theo test.
- Giới hạn tune: R3 và R5 tối đa khoảng 30 cấu hình, R4 khoảng 10–15 lượt. Khi hai cấu hình chênh nhau trong khoảng tin cậy bootstrap của val, chọn cấu hình đơn giản hơn.
- `score` luôn theo chiều càng cao càng nghiêng Bị chặn. SVM dùng `decision_function`, mô hình mạng dùng xác suất sau sigmoid.

### 4.4 Learning curve
- Đề bắt buộc vẽ Loss và Accuracy trên train và val theo từng epoch. Nhóm vẽ thêm macro-F1 vì accuracy gần như không đổi khi dữ liệu lệch lớp.
- Metric của train tính lại ở chế độ eval cuối mỗi epoch, không lấy trung bình chạy trong lúc train có augmentation.
- Train có 27,7% dương, val 14,5%, nên loss train và val lệch nhau một phần do phân phối. Nhận xét phải nêu điều này trước khi kết luận overfitting.
- SVC kernel RBF không có epoch: vẽ learning curve theo kích thước tập train và ghi rõ lý do; đường theo epoch lấy từ biến thể SGD hinge.

### 4.5 Định dạng đầu ra của mỗi lượt chạy
Mỗi lượt chạy nằm trong `runs/<model>/<run_id>/`. Bản cuối copy sang `runs/<model>/frozen/` (train_all) và `runs/<model>/frozen_main/` (train_main).

| File | Nội dung |
|---|---|
| `config.yaml` | seed, siêu tham số, kích thước ảnh, biến thể dữ liệu (`subset`), md5 split, Git commit, GPU |
| `history.csv` | epoch, train_loss, val_loss, train_acc, val_acc, train_macro_f1, val_macro_f1, lr |
| `preds_val.csv` | item, street_id, label, score, pred |
| `metrics_val.json` | ngưỡng và output của `eval.py` trên val |
| `runs/<model>/tuning_log.csv` | mỗi dòng một cấu hình đã thử và macro-F1 val của nó |
| `src/models/<model>/predict.py` | `load(frozen_dir)` và `predict(items) -> scores`; R2 gọi lúc chạy test, sau này gắn vào app |

Trọng số (`.pt`, `.joblib`) và embedding (`.npy`) không đưa lên Git: để trong thư mục frozen (Git tự bỏ qua) và upload lên Drive chung. `config.yaml` của thư mục frozen ghi link Drive và md5 của file trọng số, để R2 và bước gắn vào app lấy đúng bản.

### 4.6 Test niêm phong
- Không ai xem ảnh, nhãn hay tính bất kỳ số nào trên test trước 10/12. `crops_v1_test.zip` chỉ đưa cho R2.
- Test chạy một lần sau tag `models-frozen`. Kết quả test không dẫn tới tune lại. Nếu phát hiện bug phải chạy lại, báo cáo ghi rõ đây là kết quả sau sửa.
- Không sửa nhãn test sau khi đã xem dự đoán (theo đề cương). Nhãn nghi sai chỉ được nêu trong phân tích lỗi.
- Seed mặc định 42. `pip_freeze.txt` và tên GPU được ghi tự động vào mỗi lượt chạy.

### 4.7 Trình bày
- Tên mô hình dùng thống nhất trong mọi hình và bảng: HOG + SVM, ResNet-18, CLIP + MLP hoặc CLIP + Logistic (theo head R5 chọn), Baseline lớp đa số.
- Hình có chú thích bên dưới; bảng có tiêu đề bên trên và đơn vị (%, số ảnh, giây). Văn phong khoa học, không dùng văn nói.
- Hình xuất PDF vector từ `plots.py`, cùng màu cho cùng mô hình ở mọi hình; bản tiếng Anh dùng `lang="en"`.
- Trích dẫn dùng chung `docs/model_report/references.bib` (đã có HOG, SVM, ResNet, ImageNet, CLIP, Adam, AdamW, bootstrap, Mapillary). Ai thêm nguồn mới thì nhắn R1 thêm vào file này, không tạo file riêng.

### 4.8 Git
- Mỗi vai làm trên nhánh riêng (`r1-...`, `r2-eval`, `r3-hog-svm`, `r4-cnn`, `r5-clip`), mở PR vào `main`. R2 review và merge; không ai push thẳng `main`.
- File dùng chung (`requirements.txt`, `.gitignore`, `.gitattributes`, `references.bib`, `src/models/README.md`, `docs/model_decisions.md`, file này) chỉ R1 sửa.
- Hai tag mốc: `data-v1` (đã gắn ngày 6/12) và `models-frozen` (R2, sau 23:59 ngày 9/12).

### 4.9 File Python và notebook
- Code train, tune và dự đoán viết bằng file `.py` trong `src/models/<model>/` (`train.py`, `predict.py`), chạy từ gốc repo bằng `python src/models/<model>/train.py --config configs/models/<model>.yaml`. Không train trong notebook.
- Notebook chỉ để xem kết quả: mỗi vai một file `notebooks/<model>_results.ipynb`, đọc `runs/`, import hàm từ `src/models/`, vẽ hình cho báo cáo. Đề cương hứa nộp "experiment notebooks", nên các notebook này được nộp kèm.
- Notebook không được commit kèm output. Mỗi người chạy `nbstripout --install` một lần trên máy mình để tự xóa output khi commit, tránh lộ ảnh hoặc số test.
- Chạy trên Kaggle/Colab: clone repo rồi gọi script bằng `!python ...`, không chép code vào cell.

## 5. Khung báo cáo theo đề `ml-model.pdf`

Báo cáo viết hai bản, nộp bản tiếng Anh (`sh docs/model_report/make.sh en`). Mỗi mục của đề có đúng một người viết. Mục của từng mô hình do chủ mô hình viết trong file riêng, theo cùng một dàn ý để đọc ba mô hình như nhau.

Không lặp lại báo cáo dữ liệu. EDA đã nộp, nên báo cáo mô hình chỉ viết những gì mới ở giai đoạn này: split khóa cuối, tiền xử lý riêng cho mô hình, huấn luyện, kết quả, phân tích lỗi. Phân phối nhãn, đồng thuận người gán, chất lượng ảnh, trùng lặp, khác biệt miền của ảnh bơm: không trình bày lại. Khi cần một số liệu EDA để giải thích kết quả (ví dụ ảnh Bị chặn tối hơn khi bàn về lối tắt độ sáng), nhắc trong một câu và dẫn tới báo cáo dữ liệu, không chép lại bảng hay hình.

| Mục của đề | Nội dung cụ thể của nhóm | Người viết | Nguồn số liệu |
|---|---|---|---|
| Giới thiệu bài toán | Phân loại nhị phân Còn lối đi / Bị chặn và câu hỏi chính (mô hình nào tốt nhất trên đường chưa thấy); dẫn tới đề cương và báo cáo dữ liệu. **Đã viết.** | R1 | Đề cương |
| Tổng quan dữ liệu: tỷ lệ chia | Bảng số ảnh của split v1 và lý do của tỷ lệ; cách chia và ảnh bơm chỉ nhắc một câu, dẫn báo cáo dữ liệu. **Đã viết.** | R1 | `split_v1.csv` |
| Tổng quan dữ liệu: tiền xử lý | Việc loại 47 ảnh gần val/test (đã viết) và bảng tiền xử lý riêng từng mô hình (resize, chuẩn hóa, augmentation) | R1 (R3–R5 gửi dòng của mình) | `config.yaml` |
| Lựa chọn mô hình và lý do | Mỗi mô hình trả lời một câu hỏi khác (đặc trưng thủ công / học end-to-end / chuyển giao từ pretrain lớn), đúng như đề cương | R3, R4, R5 mỗi người một đoạn | Đề cương |
| Kiến trúc chi tiết (DL) | Sơ đồ kiến trúc, số tham số (tổng và số được train), hàm kích hoạt cho ResNet-18 và head của CLIP | R4, R5 | Đếm bằng code |
| Cấu hình huấn luyện | Loss và lý do (hinge, BCE có trọng số lớp), optimizer, learning rate, scheduler, siêu tham số, phương pháp tune và không gian tìm kiếm | R3, R4, R5 | `config.yaml`, `tuning_log.csv` |
| Learning curves | Loss, accuracy, macro-F1 theo epoch trên train/val; nhận xét hội tụ, dao động | R3, R4, R5 | `history.csv` qua `plots.py` |
| Đánh giá trên test | Bảng metric có khoảng tin cậy; confusion matrix từng mô hình; lớp bị sai nhiều nhất | R2 | `runs/test/` |
| Overfitting / underfitting | Bảng train/val/test cho từng mô hình; kết luận trạng thái và biện pháp đã dùng (early stopping, dropout, weight decay, augmentation) | R2 (biện pháp do R3–R5 cung cấp) | `runs/` |
| Phân tích ca sai | Ví dụ ảnh cụ thể theo loại lỗi, giả thuyết; kiểm tra lối tắt độ sáng | R1 (chung), R3 (độ sáng) | `runs/error_analysis/` |
| So sánh | Bảng các mô hình × hai biến thể dữ liệu + baseline; mô hình chọn cho demo và lý do | R2 | `runs/test/` |
| Trích dẫn, kiểm tra cuối | `references.bib` dùng chung; đối chiếu mọi số với file kết quả | R1 (ghép), R5 (đối chiếu) | Toàn bộ |

Dàn ý chung cho mục mỗi mô hình (đã có sẵn trong file khung của từng người): (1) lý do chọn, (2) kiến trúc hoặc đặc trưng, (3) tiền xử lý riêng, (4) loss và optimizer, (5) siêu tham số và cách tune, (6) learning curve kèm nhận xét, (7) kết quả val của hai biến thể dữ liệu, (8) 3–5 ca sai riêng.

**Checklist trước khi nộp** (R1 chạy ngày 14/12, R5 đối chiếu số)
- [x] Có đủ 3 mô hình, mỗi mô hình có lý do chọn.
- [x] ResNet-18 và head CLIP có sơ đồ kiến trúc, số tham số, hàm kích hoạt; có trích dẫn nguồn.
- [x] Mỗi mô hình có loss và lý do, optimizer, learning rate, scheduler (có hay không), bảng siêu tham số, phương pháp tune.
- [x] Mỗi mô hình có learning curve Loss và Accuracy theo epoch trên train và val, kèm nhận xét hội tụ và dao động.
- [x] Bảng metric trên test có Accuracy, Precision, Recall, F1, khoảng tin cậy; mỗi mô hình có confusion matrix.
- [x] Kết luận overfitting/underfitting cho từng mô hình và biện pháp đã dùng.
- [x] Có ví dụ ảnh cụ thể bị dự đoán sai, kèm giả thuyết; ảnh không lộ mặt người hay biển số, có ghi công Mapillary.
- [x] Có bảng so sánh các mô hình và baseline, nêu mô hình chọn cho demo (chọn theo val).
- [x] Mọi hình có chú thích bên dưới; mọi bảng có tiêu đề bên trên và đơn vị.
- [x] Mọi số trong báo cáo khớp với file trong `runs/`. Đối chiếu ngày 14/12 (R1 làm thay R5): mục Kết quả, Phân tích lỗi và Hạn chế bằng script; ba mục mô hình bằng tính lại từ `runs/` (khoảng 430 số). Đã sửa: 2 giá trị p làm tròn sai và 1 câu mô tả learning curve ở HOG + SVM; 3 câu diễn đạt ở ResNet-18; 2 câu mô tả loss val ở CLIP. Chưa kiểm được từ repo: số tham số encoder CLIP (khớp cấu hình công bố) và sai lệch $2{,}2\times10^{-16}$ giữa train.py và predict.py của HOG + SVM (trọng số không có trong repo).
- [x] Phần dữ liệu không lặp lại EDA; mục hạn chế có việc bỏ ảnh tự chụp, nhãn có nhiễu, test chỉ 47 ảnh dương.
- [x] Văn phong khoa học, không dùng văn nói; tên mô hình thống nhất theo 4.7 (tên baseline trong bảng mục Kết quả đã thống nhất ngày 14/12).
- [x] Bản tiếng Anh và tiếng Việt có cùng số liệu; nộp bản tiếng Anh.

## 6. Quyết định đã chốt (6/12)

Chi tiết và lý do: [model_decisions.md](model_decisions.md).

| # | Vấn đề | Đã chốt |
|---|---|---|
| D1 | 47 ảnh train cách val/test dưới 40 m | Loại khỏi train (19 ảnh có nhãn 0/1, mất chưa tới 1% train); val/test giữ nguyên |
| D2 | 61 ảnh bơm chưa kiểm tra chéo và 2 ô chờ xác nhận | Giữ nhãn gốc, ghi vào hạn chế |
| D3 | Bản ảnh dùng để train | Ảnh cắt gốc từ server gán nhãn (`crops_v1`). Server đã xóa sau khi lưu trữ toàn bộ |
| D4 | Lật ngang khi augmentation | Không |
| D5 | Encoder cho mô hình embedding | CLIP ViT-B/16, không dùng DINOv2 |
| D6 | Ngôn ngữ báo cáo | Hai bản tiếng Anh và tiếng Việt; nộp bản tiếng Anh |
| D7 | Hạn 12/12 có gồm deploy không | Không. 12/12 chỉ nộp báo cáo mô hình; demo chạy localhost bằng `app/` |
| D8 | Ảnh tự chụp và rà soát nội dung nhạy cảm | Bỏ ảnh tự chụp, ghi trong mục hạn chế. Rà soát nội dung nhạy cảm vẫn làm trước khi demo |
| D9 | Phân vai | Phúc R1, Học R2, Khải R3, Minh R4, Loan R5 |

Còn mở: ai gắn mô hình vào app demo (chốt sau 12/12); chia Lab 03 (hạn 11/12) giữa Khải, Minh và Loan.

## 7. Rủi ro và phương án dự phòng

Quy tắc chung: ngày chạy test (10/12) không lùi. Mô hình nào trễ thì nộp cấu hình tốt nhất đã có lúc 23:59 ngày 9/12.

| Rủi ro | Dấu hiệu | Phương án |
|---|---|---|
| GPU của R4 không chạy được bản PyTorch đang dùng | `torch.cuda.is_available()` trả False hoặc lỗi CUDA | Kiểm tra ngay; dự phòng bằng Kaggle hoặc Colab (GPU miễn phí) với `crops_v1_trainval.zip` |
| Một mô hình trễ mốc đóng băng | 8/12 chưa có `history.csv` đầu tiên | Báo nhóm ngay 8/12; giảm số lượt tune, giữ cấu hình mặc định hợp lý |
| Tune quá tay, kết quả khớp nhầm vào val | Val rất cao nhưng test thấp hơn hẳn | Giới hạn số lượt tune (4.3); báo cáo thẳng chênh lệch val–test là một kết quả |
| Kết quả gần baseline | Macro-F1 test gần mức baseline | Vẫn là kết quả hợp lệ; phân tích theo mức đồng thuận nhãn khoảng 0,6 và các loại lỗi; không tune trên test |
| Phát hiện bug sau khi chạy test | Số test bất thường, `predict.py` lệch `preds_val.csv` | Sửa, chạy lại, ghi rõ trong báo cáo (4.6) |
| Trùng lịch với Lab 03 (hạn 11/12) | Người viết báo cáo 10–11/12 cũng làm Lab 03 | Không giao Lab 03 cho R1 và R2, hai vai bận nhất ngày 10–11/12 |
