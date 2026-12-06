# Giai đoạn mô hình

Năm người làm song song, mỗi người chỉ sửa file của mình. Mọi lệnh chạy từ thư mục gốc của repo.

## Phân vai

| Vai | Phụ trách | File sở hữu |
|---|---|---|
| R1 | Dữ liệu, split, khung báo cáo | `src/models/{__init__,make_split,data}.py`, `data/splits/`, `docs/model_report/{main.tex,make.sh}`, `docs/model_report/sections/{01_dulieu,06_phantichloi,07_hanche}.tex` |
| R2 | Đánh giá | `src/models/{eval,plots,runlog,baseline,evaluate_test}.py`, `tests/test_eval.py`, `notebooks/comparison_results.ipynb`, `runs/baseline/`, `docs/model_report/sections/05_ketqua.tex` |
| R3 | HOG + SVM | `src/models/hog_svm/`, `configs/models/hog_svm.yaml`, `notebooks/hog_svm_results.ipynb`, `runs/hog_svm/`, `docs/model_report/sections/02_hog_svm.tex` |
| R4 | ResNet-18 | `src/models/cnn/`, `configs/models/cnn.yaml`, `notebooks/cnn_results.ipynb`, `runs/cnn/`, `docs/model_report/sections/03_cnn.tex` |
| R5 | CLIP + MLP | `src/models/clip_probe/`, `configs/models/clip_probe.yaml`, `notebooks/clip_probe_results.ipynb`, `runs/clip_probe/`, `docs/model_report/sections/04_clip.tex` |

File dùng chung (`requirements.txt`, `.gitignore`, `.gitattributes`, file này): báo nhóm trước khi sửa, sửa bằng PR nhỏ riêng.

## Cài đặt (mỗi người một lần)

```bash
.venv/Scripts/pip install -r requirements.txt
.venv/Scripts/nbstripout --install        # bắt buộc: xóa output notebook trước khi commit
```

`.gitattributes` chỉ khai báo filter `nbstripout`; chưa chạy lệnh trên thì output (có thể chứa ảnh val/test) vẫn bị commit.

Ảnh không có trong git: đặt ở `data/crops/` (cột `file` của split là đường dẫn tương đối tới đây). Có thể tạo sẵn bản thu nhỏ `data/crops_224/`, `data/crops_384/` với cùng cấu trúc con; `data.image_root(image_size)` sẽ dùng bản đó. Bản thu nhỏ phải đủ mọi ảnh. Bản torch CUDA cài riêng theo máy.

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
└── frozen/                     bản sao của lượt được chọn (config.yaml, metrics_val.json, trọng số)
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
