# Error analysis: test, train variant main

Models: CLIP + MLP (test/clip_probe/main/preds_test.csv), ResNet-18 (test/cnn/main/preds_test.csv), HOG + SVM (test/hog_svm/main/preds_test.csv)

## by_count

|   n_wrong |   images |   blocked |   passable |
|----------:|---------:|----------:|-----------:|
|         0 |      323 |         3 |        320 |
|         1 |       96 |        17 |         79 |
|         2 |       30 |        18 |         12 |
|         3 |       10 |         9 |          1 |

## single_model

| model      |   images |   fp |   fn |
|:-----------|---------:|-----:|-----:|
| CLIP + MLP |       51 |   44 |    7 |
| ResNet-18  |       13 |    7 |    6 |
| HOG + SVM  |       32 |   28 |    4 |

## by_street

| street_id      |   images |   blocked |   fp_clip_probe |   fn_clip_probe |   fp_cnn |   fn_cnn |   fp_hog_svm |   fn_hog_svm |
|:---------------|---------:|----------:|----------------:|----------------:|---------:|---------:|-------------:|-------------:|
| Hai Bà Trưng   |      137 |        16 |              11 |              12 |        6 |        8 |           15 |            9 |
| Lý Thường Kiệt |      205 |        10 |              20 |               7 |        3 |        6 |           12 |            5 |
| Nơ Trang Long  |       70 |         9 |              17 |               2 |        2 |        7 |           11 |            4 |
| Trần Phú       |       47 |        12 |               8 |               6 |        0 |        6 |            1 |            8 |

## by_brightness

| brightness_group   | range   |   images |   blocked |   fp_clip_probe |   fn_clip_probe |   fp_cnn |   fn_cnn |   fp_hog_svm |   fn_hog_svm |   macro_f1_clip_probe |   macro_f1_cnn |   macro_f1_hog_svm |
|:-------------------|:--------|---------:|----------:|----------------:|----------------:|---------:|---------:|-------------:|-------------:|----------------------:|---------------:|-------------------:|
| Q1 (darkest)       | 29-86   |      115 |        18 |              14 |               8 |        2 |       10 |           15 |           10 |                 0.68  |          0.756 |              0.629 |
| Q2                 | 86-104  |      115 |        17 |              16 |              13 |        1 |       11 |            6 |            7 |                 0.533 |          0.721 |              0.77  |
| Q3                 | 104-124 |      114 |         9 |              18 |               4 |        5 |        5 |           11 |            7 |                 0.6   |          0.698 |              0.547 |
| Q4 (brightest)     | 124-231 |      115 |         3 |               8 |               2 |        3 |        1 |            7 |            2 |                 0.56  |          0.741 |              0.57  |

## by_obstacle

| obstacle              | obstacle_en            |   blocked |   fn_clip_probe |   fn_cnn |   fn_hog_svm |
|:----------------------|:-----------------------|----------:|----------------:|---------:|-------------:|
| Xe máy đậu            | Parked motorbikes      |        32 |              19 |       18 |           17 |
| Hàng hóa / quầy hàng  | Goods / stalls         |        19 |               8 |       12 |           11 |
| Khác                  | Other                  |        10 |               6 |        9 |            6 |
| (không ghi)           | (not tagged)           |         2 |               1 |        0 |            2 |
| Bàn ghế quán          | Café tables and chairs |         1 |               1 |        1 |            0 |
| Rào chắn / công trình | Barriers / works       |         1 |               1 |        1 |            1 |
