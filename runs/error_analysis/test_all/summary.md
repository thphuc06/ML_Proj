# Error analysis: test, train variant all

Models: CLIP + MLP (test/clip_probe/all/preds_test.csv), ResNet-18 (test/cnn/all/preds_test.csv), HOG + SVM (test/hog_svm/all/preds_test.csv)

## by_count

|   n_wrong |   images |   blocked |   passable |
|----------:|---------:|----------:|-----------:|
|         0 |      370 |         7 |        363 |
|         1 |       55 |        15 |         40 |
|         2 |       21 |        13 |          8 |
|         3 |       13 |        12 |          1 |

## single_model

| model      |   images |   fp |   fn |
|:-----------|---------:|-----:|-----:|
| CLIP + MLP |       21 |   17 |    4 |
| ResNet-18  |        5 |    4 |    1 |
| HOG + SVM  |       29 |   19 |   10 |

## by_street

| street_id      |   images |   blocked |   fp_clip_probe |   fn_clip_probe |   fp_cnn |   fn_cnn |   fp_hog_svm |   fn_hog_svm |
|:---------------|---------:|----------:|----------------:|----------------:|---------:|---------:|-------------:|-------------:|
| Hai Bà Trưng   |      137 |        16 |              18 |               6 |        6 |        6 |           11 |           11 |
| Lý Thường Kiệt |      205 |        10 |               2 |               7 |        3 |        3 |            3 |            7 |
| Nơ Trang Long  |       70 |         9 |               3 |               2 |        0 |        5 |            9 |            5 |
| Trần Phú       |       47 |        12 |               1 |               8 |        1 |        6 |            2 |           11 |

## by_brightness

| brightness_group   | range   |   images |   blocked |   fp_clip_probe |   fn_clip_probe |   fp_cnn |   fn_cnn |   fp_hog_svm |   fn_hog_svm |   macro_f1_clip_probe |   macro_f1_cnn |   macro_f1_hog_svm |
|:-------------------|:--------|---------:|----------:|----------------:|----------------:|---------:|---------:|-------------:|-------------:|----------------------:|---------------:|-------------------:|
| Q1 (darkest)       | 29-86   |      115 |        18 |               9 |               6 |        3 |        6 |            9 |           14 |                 0.768 |          0.841 |              0.571 |
| Q2                 | 86-104  |      115 |        17 |               6 |              10 |        0 |       10 |            8 |           10 |                 0.693 |          0.767 |              0.673 |
| Q3                 | 104-124 |      114 |         9 |               4 |               6 |        3 |        3 |            4 |            7 |                 0.664 |          0.819 |              0.608 |
| Q4 (brightest)     | 124-231 |      115 |         3 |               5 |               1 |        4 |        1 |            4 |            3 |                 0.686 |          0.711 |              0.484 |

## by_obstacle

| obstacle              | obstacle_en            |   blocked |   fn_clip_probe |   fn_cnn |   fn_hog_svm |
|:----------------------|:-----------------------|----------:|----------------:|---------:|-------------:|
| Xe máy đậu            | Parked motorbikes      |        32 |              13 |       15 |           21 |
| Hàng hóa / quầy hàng  | Goods / stalls         |        19 |               7 |        7 |           14 |
| Khác                  | Other                  |        10 |               5 |        6 |            8 |
| (không ghi)           | (not tagged)           |         2 |               2 |        0 |            2 |
| Bàn ghế quán          | Café tables and chairs |         1 |               1 |        1 |            1 |
| Rào chắn / công trình | Barriers / works       |         1 |               1 |        1 |            1 |
