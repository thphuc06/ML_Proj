# Giai đoạn mô hình

Năm người làm song song, mỗi người chỉ sửa file của mình. Mọi lệnh chạy từ thư mục gốc của repo.
Các quyết định cả nhóm đã chốt, mốc thời gian và việc của từng người: [docs/model_decisions.md](../../docs/model_decisions.md). Kế hoạch đầy đủ: [docs/model_plan.md](../../docs/model_plan.md).

## Phân vai

| Vai | Người | Phụ trách | File sở hữu |
|---|---|---|---|
| R1 | Phúc | Dữ liệu, split, khung báo cáo, phân tích lỗi | `src/models/{__init__,make_split,data,error_analysis}.py`, `tests/test_error_analysis.py`, `data/splits/`, `docs/model_report/{main.tex,main_en.tex,make.sh,references.bib}`, `docs/model_report/{sections,sections_en}/{01_dulieu,06_phantichloi,07_hanche}.tex` |
| R2 | Học | Đánh giá | `src/models/{eval,plots,runlog,baseline,evaluate_test}.py`, `tests/test_eval.py`, `notebooks/comparison_results.ipynb`, `runs/baseline/`, `runs/test/`, `docs/model_report/{sections,sections_en}/05_ketqua.tex` |
| R3 | Khải | HOG + SVM | `src/models/hog_svm/`, `configs/models/hog_svm.yaml`, `notebooks/hog_svm_results.ipynb`, `runs/hog_svm/`, `docs/model_report/{sections,sections_en}/02_hog_svm.tex` |
| R4 | Minh | ResNet-18 | `src/models/cnn/`, `configs/models/cnn.yaml`, `notebooks/cnn_results.ipynb`, `runs/cnn/`, `docs/model_report/{sections,sections_en}/03_cnn.tex` |
| R5 | Loan | CLIP + head | `src/models/clip_probe/`, `configs/models/clip_probe.yaml`, `notebooks/clip_probe_results.ipynb`, `runs/clip_probe/`, `docs/model_report/{sections,sections_en}/04_clip.tex` |

File dùng chung (`requirements.txt`, `.gitignore`, `.gitattributes`, file này, `docs/model_decisions.md`): chỉ R1 sửa, bằng PR nhỏ riêng. Cần thêm thư viện thì nhắn R1. `docs/model_report/model_report.pdf` và `model_report_en.pdf` cũng chỉ R1 commit: người khác build để xem thì không commit PDF.

## Cài đặt (mỗi người một lần)

```bash
.venv/Scripts/pip install -r requirements.txt
.venv/Scripts/nbstripout --install        # bắt buộc: xóa output notebook trước khi commit
```

`.gitattributes` chỉ khai báo filter `nbstripout`; chưa chạy lệnh trên thì output (có thể chứa ảnh val/test) vẫn bị commit.

Ảnh không có trong git: giải nén `crops_v1_trainval.zip` (Drive chung) vào `data/crops/` rồi chạy `python data/crops/check_md5_trainval.py` (cột `file` của split là đường dẫn tương đối tới `data/crops/`). Không tạo bản thu nhỏ `data/crops_224/`, `data/crops_384/`: nếu thư mục đó tồn tại, `data.image_root(image_size)` sẽ đọc nó thay cho ảnh gốc. Mỗi mô hình resize trong code. Bản torch CUDA cài riêng theo máy.

## Lệnh chạy

```bash
python src/models/make_split.py                 # sinh lại data/splits/split_v1.csv và .md5 (chỉ R1)
python src/models/baseline.py                   # baseline lớp đa số trên val
python src/models/hog_svm/train.py --subset all
python src/models/cnn/train.py --subset main
python src/models/clip_probe/train.py --config configs/models/clip_probe.yaml
python -m pytest tests                          # eval, plots, evaluate_test; không đọc dữ liệu test
sh docs/model_report/make.sh en                 # bản tiếng Anh (bản nộp); bỏ en để build bản tiếng Việt. Git Bash, XeLaTeX
```

Ba file `train.py` hiện là khung: phần riêng của mô hình nằm trong `fit()` và đang `raise NotImplementedError` (sau khi đã tạo thư mục lượt chạy; xóa thư mục thừa đó đi). `fit()` chỉ cần trả về điểm số cho các ảnh val; phần chọn ngưỡng, lưu dự đoán, chỉ số và vẽ learning curve đã có sẵn.

## Quy ước

- Nhãn 1 = "Bị chặn". `score` càng cao càng nghiêng về 1; `pred = score >= threshold`.
- Ngưỡng chọn trên val bằng macro-F1 (`eval.choose_threshold`), không bao giờ chọn trên test.
- Không lật ảnh ngang ở bất kỳ bước nào: ảnh luôn nhìn về phía phải xe.
- Khoảng tin cậy dùng bootstrap theo đường. Val có 3 đường, test 4 đường, nên khoảng này rất thô.
- Trọng số lưu dạng `.pt`, `.joblib` hoặc `.npy` (đã được gitignore). Đuôi khác sẽ lọt vào git.
- Không đổi `split_v1.csv` giữa chừng; `config.yaml` của mỗi lượt chạy ghi md5 của split.

## Một lượt chạy

```text
runs/<model>/
├── tuning_log.csv              mỗi dòng một lần thử, qua mọi lượt chạy
├── <YYYYmmdd-HHMM>/
│   ├── config.yaml             cấu hình + git commit, md5 split, Python, torch, GPU
│   ├── pip_freeze.txt
│   ├── history.csv             epoch, train_loss, val_loss, train_acc, val_acc, train_macro_f1, val_macro_f1, lr
│   ├── preds_val.csv           item, street_id, label, score, pred
│   ├── metrics_val.json        threshold và các chỉ số
│   ├── learning_curves.pdf
│   └── model.pt | head.pt | model.joblib
├── frozen/                     bản sao của lượt được chọn, train_all (config.yaml, metrics_val.json, trọng số)
└── frozen_main/                như trên, train_main (--subset main)
```

Nên commit code trước khi chạy: `config.yaml` ghi `git_dirty: true` nếu còn thay đổi chưa commit. Bảng và cấu hình trong `runs/` được commit; trọng số thì không, nên gửi cho nhóm theo kênh khác.

## Quy tắc test niêm phong

- `load_split("test")` và `predict` trên ảnh test báo `PermissionError` nếu chưa đặt `TEST_UNSEALED=1`.
- Không đặt biến này khi phát triển, tune hay vẽ hình. Không mở ảnh test để xem.
- Chỉ mở một lần, sau khi nhóm đã đóng băng mọi mô hình vào `runs/<model>/frozen/` (train_all) và `runs/<model>/frozen_main/` (train_main). `subset` trong `config.yaml` phải khớp tên thư mục, nếu không script dừng trước khi đọc test:

```bash
TEST_UNSEALED=1 python src/models/evaluate_test.py     # kết quả ở runs/test/<model>/{all,main}/
```

- Đã xem kết quả test thì không quay lại chỉnh mô hình.
- Đây là rào chắn trong code, không phải mã hóa: `split_v1.csv` vẫn chứa nhãn test, không đọc trực tiếp file này để lấy test.
