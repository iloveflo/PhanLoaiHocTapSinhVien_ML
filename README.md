# 🎓 Student Academic Status Classification
> **Advanced Multi-Class Classification Pipeline** | Macro F1 ≥ 0.88

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-3.x-green)](https://lightgbm.readthedocs.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.x-orange)](https://xgboost.readthedocs.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-red)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📋 Mục lục

1. [Tổng quan bài toán](#-tổng-quan-bài-toán)
2. [Kiến trúc Pipeline](#-kiến-trúc-pipeline)
3. [Cấu trúc dữ liệu](#-cấu-trúc-dữ-liệu)
4. [Cài đặt môi trường](#-cài-đặt-môi-trường)
5. [Các thư viện sử dụng](#-các-thư-viện-sử-dụng)
6. [Cấu hình tham số](#%EF%B8%8F-cấu-hình-tham-số)
7. [Chi tiết từng bước xử lý](#-chi-tiết-từng-bước-xử-lý)
   - [Bước 1: Load dữ liệu](#bước-1-load-dữ-liệu)
   - [Bước 2: Xử lý văn bản nâng cao](#bước-2-xử-lý-văn-bản-nâng-cao)
   - [Bước 3: Feature Engineering dữ liệu bảng](#bước-3-feature-engineering-dữ-liệu-bảng)
   - [Bước 4: Chuẩn bị Dataset](#bước-4-chuẩn-bị-dataset)
   - [Bước 5: Ensemble Learning với Stacking](#bước-5-ensemble-learning-với-stacking)
   - [Bước 6: Tối ưu hóa ngưỡng quyết định](#bước-6-tối-ưu-hóa-ngưỡng-quyết-định)
   - [Bước 7: Huấn luyện cuối cùng](#bước-7-huấn-luyện-cuối-cùng)
   - [Bước 8: Dictionary Override](#bước-8-dictionary-override)
   - [Bước 9: Lưu kết quả](#bước-9-lưu-kết-quả)
8. [Những điểm cải tiến nổi bật](#-những-điểm-cải-tiến-nổi-bật)
9. [Lưu ý kỹ thuật quan trọng](#-lưu-ý-kỹ-thuật-quan-trọng)
10. [Kết quả mong đợi](#-kết-quả-mong-đợi)

---

## 🎯 Tổng quan bài toán

Đây là bài toán **phân loại đa lớp (multi-class classification)** nhằm dự đoán tình trạng học tập (`Academic_Status`) của sinh viên dựa trên nhiều nguồn dữ liệu kết hợp.

### Đặc trưng đầu vào

| Nhóm | Đặc trưng |
|------|-----------|
| 🧑 Thông tin cá nhân | Tuổi, giới tính, địa chỉ, quê quán |
| 📅 Điểm danh | Tỉ lệ chuyên cần từng môn học |
| ❌ Số môn trượt | `Count_F` - số môn điểm F |
| 💰 Tài chính | `Tuition_Debt` - nợ học phí |
| 📝 Văn bản | `Advisor_Notes` - ghi chú của cố vấn học tập |
| 📄 Văn bản | `Personal_Essay` - bài luận cá nhân |

### Nhãn đầu ra (3 lớp)

```
0 → Normal   (Bình thường)
1 → Warning  (Cảnh báo học vụ)
2 → Dropout  (Nguy cơ bỏ học)
```

### Mục tiêu hiệu suất

```
Macro F1 Score ≥ 0.88
```

---

## 🏗️ Kiến trúc Pipeline

```
┌─────────────────────────────────────────────────────────────┐
│                       LOAD DATA                             │
│              train.csv  +  test.csv                         │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│               XỬ LÝ VĂN BẢN NÂNG CAO                       │
│  • clean_text_ultimate() – chuẩn hóa teen code              │
│  • TF-IDF: 4000 (1-2gram) + 2000 (3gram) + 1000 (char)     │
│  • Text Meta-features: LR + NB + Ridge → 9 columns          │
│  • Sentiment Analysis: 5 chỉ số                             │
│  • Text Statistics: độ dài, số câu, tỉ lệ...               │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│            FEATURE ENGINEERING DỮ LIỆU BẢNG                │
│  • Student ID features                                       │
│  • Attendance: 200+ features (ngưỡng, xu hướng, chuỗi...)  │
│  • English Level encoding                                    │
│  • Count_F transformations (log, sqrt, bin...)              │
│  • Tuition_Debt transformations                             │
│  • Interaction Features (2-way & 3-way)                     │
│  • Categorical Encoding (Label, Freq, Target)               │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                  CHUẨN BỊ DATASET                           │
│  • Drop columns không cần thiết                             │
│  • IterativeImputer (MICE) để điền giá trị thiếu           │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│            LEVEL-1: 9 BASE MODELS (5-Fold CV)               │
│                                                             │
│  LGBM ──┐                                                   │
│  LGBM2 ─┤                                                   │
│  XGB ───┤                                                   │
│  XGB2 ──┼──► VotingClassifier (weighted soft voting)       │
│  CatBoost┤         ↓                                        │
│  CatBoost2┤    OOF Predictions (n_train × 3)               │
│  RF ────┤                                                   │
│  ET ────┤                                                   │
│  HGB ───┘                                                   │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│           LEVEL-2: META-LEARNER STACKING                    │
│  Input: OOF predictions (n_train × 27)                      │
│  • Meta-learner 1: LogisticRegression                       │
│  • Meta-learner 2: LightGBM (nhỏ)                          │
│  Blend: 30% Stacking + 70% Voting                           │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│           TỐI ƯU NGƯỠNG QUYẾT ĐỊNH                         │
│  Coarse Grid (step=0.02) → Fine Grid (step=0.002)           │
│  → Nelder-Mead Optimization                                 │
│  Tìm T2, T1 maximize Macro F1                               │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│             FINAL TRAINING + DICTIONARY OVERRIDE            │
│  • Fit trên 100% train data                                 │
│  • Predict test, áp dụng ngưỡng tối ưu                     │
│  • Ghi đè bằng từ điển Advisor_Notes (3 mức confidence)    │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
                   submission.csv
```

---

## 📂 Cấu trúc dữ liệu

```
project/
│
├── train.csv              # Dữ liệu huấn luyện (có cột Academic_Status)
├── test.csv               # Dữ liệu kiểm tra (không có nhãn)
├── submission.csv         # File kết quả dự đoán (output)
│
├── main.py                # Script chính
└── README.md
```

### Định dạng file đầu vào

**`train.csv`**

| Cột | Kiểu | Mô tả |
|-----|------|-------|
| `Student_ID` | string | Mã sinh viên (vd: `20210001`) |
| `Gender` | string | Giới tính |
| `Hometown` | string | Quê quán |
| `Current_Address` | string | Địa chỉ hiện tại |
| `Admission_Mode` | string | Hình thức nhập học |
| `Club_Member` | string | Tham gia câu lạc bộ |
| `Age` | int | Tuổi |
| `English_Level` | string | Trình độ tiếng Anh (A1–C2, IELTS...) |
| `Training_Score` | float | Điểm rèn luyện |
| `Count_F` | int | Số môn điểm F |
| `Tuition_Debt` | float | Nợ học phí |
| `Att_Subject_*` | float | Điểm danh từng môn học |
| `Advisor_Notes` | string | Ghi chú của cố vấn học tập |
| `Personal_Essay` | string | Bài luận cá nhân |
| `Academic_Status` | int | **Nhãn (0/1/2)** – chỉ có trong train |

**`submission.csv`** (output)

| Cột | Mô tả |
|-----|-------|
| `Student_ID` | Mã sinh viên |
| `Academic_Status` | Nhãn dự đoán (0, 1 hoặc 2) |

---

## 🚀 Cài đặt môi trường

### Yêu cầu

- Python 3.9+
- RAM khuyến nghị: ≥ 16GB (do IterativeImputer và CatBoost)

### Cài đặt

```bash
# Clone repository
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

# Tạo môi trường ảo
python -m venv venv
source venv/bin/activate        # Linux/macOS
# hoặc: venv\Scripts\activate   # Windows

# Cài đặt thư viện
pip install -r requirements.txt
```

### `requirements.txt`

```
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.2.0
lightgbm>=3.3.0
xgboost>=1.7.0
catboost>=1.1.0
scipy>=1.9.0
```

### Chạy chương trình

```bash
python main.py
```

---

## 📦 Các thư viện sử dụng

### Xử lý dữ liệu

| Thư viện | Mục đích |
|----------|----------|
| `pandas` | Xử lý DataFrame – đọc CSV, tạo cột, nhóm dữ liệu |
| `numpy` | Tính toán ma trận và số học |
| `re` | Biểu thức chính quy để làm sạch văn bản |
| `scipy.stats` | Tính skewness và kurtosis của phân phối |

### Machine Learning

| Thư viện | Mục đích |
|----------|----------|
| `sklearn.model_selection` | `StratifiedKFold`, `cross_val_predict` |
| `sklearn.feature_extraction` | `TfidfVectorizer` |
| `sklearn.preprocessing` | `LabelEncoder`, `StandardScaler` |
| `sklearn.metrics` | `f1_score`, `classification_report` |
| `sklearn.linear_model` | `LogisticRegression`, `RidgeClassifier` |
| `sklearn.naive_bayes` | `MultinomialNB` |
| `sklearn.svm` | `SVC` |
| `sklearn.ensemble` | `VotingClassifier`, `RandomForestClassifier`, `ExtraTreesClassifier`, `HistGradientBoostingClassifier` |
| `sklearn.impute` | `IterativeImputer` |

### Gradient Boosting chuyên dụng

| Thư viện | Đặc điểm |
|----------|----------|
| `LightGBM` | Cực nhanh, leaf-wise growth, hiệu quả cao |
| `XGBoost` | Mạnh mẽ, kinh điển, level-wise growth |
| `CatBoost` | Tốt với biến phân loại, ít cần tuning |

### Tối ưu hóa

| Thư viện | Mục đích |
|----------|----------|
| `scipy.optimize.minimize` | Thuật toán Nelder-Mead tối ưu ngưỡng quyết định |

---

## ⚙️ Cấu hình tham số

Toàn bộ tính năng nâng cao được điều khiển bằng **6 cờ cấu hình (configuration flags)**:

```python
USE_ADVANCED_TEXT_FEATURES    = True   # Tạo thêm đặc trưng thống kê văn bản
USE_WINSORIZING               = True   # Xử lý outlier bằng cắt percentile [5%, 95%]
USE_ITERATIVE_IMPUTER         = True   # Dùng MICE thay vì mean imputation
TUNE_CLASS_WEIGHTS            = False  # Tự động tìm class weights tốt nhất (chậm)
USE_DUAL_META_LEARNER         = True   # Dùng 2 meta-learner (LR + LightGBM)
USE_NELDER_MEAD_OPTIMIZATION  = True   # Tinh chỉnh ngưỡng bằng Nelder-Mead
```

### Mô tả chi tiết từng cờ

#### `USE_ADVANCED_TEXT_FEATURES`
Khi bật, tạo thêm các cột:
- `Note_Length_Log`, `Essay_Length_Log` – log của độ dài văn bản
- `Essay_Sentence_Count`, `Note_Sentence_Count` – số câu
- `Text_has_{keyword}` – binary (0/1) cho các từ khóa tiêu cực: `không`, `chán`, `mệt`, `buồn`, `lo lắng`

#### `USE_WINSORIZING`
Với mỗi cột điểm danh: cắt các giá trị nằm ngoài khoảng `[5th percentile, 95th percentile]`. Đồng thời tạo cột `{col}_outlier` và `Att_Outlier_Count`.

#### `USE_ITERATIVE_IMPUTER`
Dùng **MICE (Multiple Imputation by Chained Equations)** – mỗi cột NaN được dự đoán bằng hồi quy từ các cột khác, lặp `max_iter=10` vòng. Chính xác hơn nhưng tốn RAM và thời gian hơn `SimpleImputer`.

#### `TUNE_CLASS_WEIGHTS`
Khi bật, brute-force thử 5 tổ hợp trọng số khác nhau trên 5-fold CV với LGBM đơn giản, chọn tổ hợp có Macro F1 cao nhất. Mặc định `False` để tiết kiệm thời gian.

#### `USE_DUAL_META_LEARNER`
Khi bật, sử dụng cả `LogisticRegression` và `LightGBM` nhỏ trong tầng stacking Level-2, sau đó lấy trung bình dự đoán `(0.5 × LR + 0.5 × LGB)`.

#### `USE_NELDER_MEAD_OPTIMIZATION`
Sau bước Fine Grid Search, tiếp tục tinh chỉnh ngưỡng bằng thuật toán tối ưu hóa liên tục Nelder-Mead (không cần gradient). Thông số: `xatol=1e-4`, `fatol=1e-5`.

---

## 🔍 Chi tiết từng bước xử lý

### Bước 1: Load dữ liệu

```python
train = pd.read_csv('train.csv')
test  = pd.read_csv('test.csv')

# Ghép train + test để xử lý đồng nhất
df_all = pd.concat([train.drop('Academic_Status', axis=1), test], axis=0)
```

> 💡 **Kỹ thuật chuẩn trong Kaggle**: Ghép train và test trước khi xử lý để tránh phải viết code hai lần và đảm bảo nhất quán. Tách lại bằng `df_all[:n_train]` và `df_all[n_train:]`.

---

### Bước 2: Xử lý văn bản nâng cao

#### 2.1. Làm sạch văn bản – `clean_text_ultimate()`

Hàm chuẩn hóa văn bản tiếng Việt qua 4 bước:

1. Chuyển về chữ thường (lowercase)
2. Map từ teen code / viết tắt sang từ chuẩn

```
'k', 'ko', 'kg'  →  'không'
'hoc'            →  'học'
'rot', 'roi'     →  'rớt'
'mk', 'mik'      →  'mình'
'zui'            →  'vui'
'bùn'            →  'buồn'
... (từ điển đầy đủ)
```

3. Loại bỏ dấu câu và số
4. Chuẩn hóa khoảng trắng

#### 2.2. Cột văn bản tổng hợp – `Full_Text`

```python
df_all['Full_Text'] = (
    Advisor_Notes * 4 +    # Trọng số 4x vì thông tin chuyên môn, trực tiếp
    Personal_Essay * 1     # Trọng số 1x
).apply(clean_text_ultimate)
```

#### 2.3. TF-IDF Feature Extraction (7000 features)

| Vectorizer | Features | N-gram | Mục đích |
|-----------|----------|--------|----------|
| `tfidf_12` | 4000 | 1-2 từ | Từ đơn và cụm 2 từ: "học tốt", "bỏ thi" |
| `tfidf_3` | 2000 | 3 từ | Cụm 3 từ: "không chịu học" |
| `tfidf_char` | 1000 | 3-5 ký tự | Bắt typo và biến thể chính tả |

> Tất cả dùng `sublinear_tf=True` – dùng `log(TF)` thay vì TF thẳng.

#### 2.4. Text Meta-features (9 cột)

Dùng `cross_val_predict` (8-fold OOF) để tránh data leakage:

| Mô hình | Output |
|---------|--------|
| `LogisticRegression` (C=0.2, saga) | `Text_LR_Prob_0/1/2` |
| `MultinomialNB` (alpha=0.02) | `Text_NB_Prob_0/1/2` |
| `RidgeClassifier` (alpha=0.8) + softmax | `Text_Ridge_Prob_0/1/2` |

Ensemble văn bản:
```
Text_Ensemble_Prob_i = 0.35 × LR + 0.35 × NB + 0.30 × Ridge
```

#### 2.5. Phân tích cảm xúc (Sentiment Analysis)

```python
# Từ khóa tiêu cực (28 từ):
negative_keywords = ['rớt', 'buồn', 'không', 'thấp', 'kém', 'yếu', 
                     'vắng', 'nghỉ', 'bỏ', 'thiếu', 'muộn', ...]

# Từ khóa tích cực (22 từ):
positive_keywords = ['tốt', 'khá', 'giỏi', 'cao', 'chăm', 'siêng', 
                     'cố gắng', 'nỗ lực', ...]
```

Các chỉ số được tính:

| Chỉ số | Công thức |
|--------|-----------|
| `Negative_Keywords` | Đếm từ khóa tiêu cực |
| `Positive_Keywords` | Đếm từ khóa tích cực |
| `Sentiment_Ratio` | `Positive / (Negative + 1)` |
| `Sentiment_Diff` | `Positive - Negative` |
| `Sentiment_Score` | `Positive - 2 × Negative` |
| `Warning_Keywords` | Đếm từ cảnh báo học thuật |
| `Encouragement_Keywords` | Đếm từ khuyến khích |
| `Text_Risk_Score` | `Warning × 2 - Encouragement` |

---

### Bước 3: Feature Engineering dữ liệu bảng

#### 3.1. Đặc trưng từ Student_ID

```python
Enroll_Year            = int(Student_ID[:4])          # Năm nhập học
Years_In_School        = 2024 - Enroll_Year           # Số năm đã học
Student_Number         = int(Student_ID[4:])          # Số thứ tự
Student_Number_Mod_10  = Student_Number % 10
Student_Number_Mod_100 = Student_Number % 100
```

#### 3.2. Xử lý điểm danh (200+ đặc trưng)

**Thống kê cơ bản:**
```
Att_Mean_All, Att_Median, Att_Std, Att_Min, Att_Max, Att_Range, Att_CV
```

**Thống kê nâng cao:**
```
Att_Skew, Att_Kurt, Att_Q1, Att_Q3, Att_IQR
```

**Đặc trưng ngưỡng (13 ngưỡng × 4 chỉ số = 52 cột):**
```python
thresholds = [15, 20, 25, 30, 40, 50, 60, 70, 75, 80, 85, 90, 95]

# Với mỗi ngưỡng t:
Att_Below_t       # Số môn điểm danh < t
Att_Above_t       # Số môn điểm danh >= t
Att_Ratio_Below_t # Tỉ lệ môn < t
Att_Ratio_Above_t # Tỉ lệ môn >= t
```

**Đặc trưng đặc biệt:**
```
Att_Zero_Count      # Số môn điểm danh = 0 (nghỉ hoàn toàn)
Att_Perfect_Count   # Số môn điểm danh = 100
Att_Missing_Count   # Số môn thiếu dữ liệu
Att_Missing_Ratio   # Tỉ lệ môn thiếu
```

**Pattern liên tiếp:**
```
Att_Consecutive_Low   # Chuỗi dài nhất có điểm danh < 70% (dấu hiệu nguy hiểm)
Att_Consecutive_High  # Chuỗi dài nhất có điểm danh >= 80% (dấu hiệu tốt)
```

**Pattern thời gian (Temporal Analysis):**
```
Att_Q1_Mean ... Att_Q4_Mean     # Trung bình theo quý
Att_Seg1_Mean ... Att_Seg8_Mean # Trung bình theo 8 đoạn
Att_Trend_Q2_Q1, Q3_Q2, Q4_Q3  # Xu hướng giữa các quý
Att_Trend_Overall               # Q4 - Q1 (tổng thể)
Att_Trend_H2_H1                 # Học kỳ 2 vs học kỳ 1
Att_Slope                       # Hệ số góc hồi quy tuyến tính
Att_Acceleration                # Đang tăng tốc hay giảm tốc?
Att_Volatility                  # Std / Mean
Att_Recent_10_Mean              # Trung bình 10 môn gần nhất
Att_Recent_5_Mean               # Trung bình 5 môn gần nhất
Att_Recent_3_Mean               # Trung bình 3 môn gần nhất
Att_Recent_Decline              # Mean_All - Recent_10_Mean
Att_Recent_Decline_5            # Mean_All - Recent_5_Mean
```

#### 3.3. Trình độ Tiếng Anh

```python
english_mapping = {
    'A1': 1, 'A2': 2, 'B1': 3, 'B2': 4, 'C1': 5, 'C2': 6,
    'TOEIC': 3.5, 'IELTS': 5.5, 'TOEFL': 5, 'Unknown': 0
}
```

#### 3.4. Đặc trưng từ Count_F

```python
Has_F             = (Count_F > 0).astype(int)
Count_F_Squared   = Count_F ** 2
Count_F_Sqrt      = np.sqrt(Count_F)
Count_F_Log1p     = np.log1p(Count_F)
Fail_Per_Year     = Count_F / Years_In_School
Fail_Rate         = Count_F / total_subjects
```

**Phân nhóm (Binning):**
```
F_Bin_0    : Count_F = 0        (không trượt)
F_Bin_1    : Count_F = 1
F_Bin_2    : Count_F = 2
F_Bin_3_4  : Count_F ∈ [3, 4]
F_Bin_5_7  : Count_F ∈ [5, 7]
F_Bin_8plus: Count_F ≥ 8       (nguy hiểm nghiêm trọng)
```

#### 3.5. Đặc trưng tương tác (Interaction Features)

**Tương tác 2 chiều:**
```python
F_times_Att         = Count_F × Att_Mean_All
F_times_Trend       = Count_F × Att_Trend_Overall
Debt_times_F        = Tuition_Debt × Count_F
Debt_times_Att      = Tuition_Debt × (100 - Att_Mean_All)
```

**Tương tác 3 chiều:**
```python
Debt_F_Att   = Tuition_Debt × Count_F × (100 - Att_Mean_All) / 1e6
F_Att_Trend  = Count_F × Att_Mean_All × Att_Trend_Overall
F_Att_Recent = Count_F × Att_Recent_Decline × Att_Recent_Decline_5
```

**Điểm rủi ro tổng hợp:**
```python
Risk_Score = (Count_F × 3
            + (100 - Att_Mean_All) / 7
            + Tuition_Debt / 1e6
            + Att_Recent_Decline / 4
            + Att_Consecutive_Low × 0.7
            - Att_Consecutive_High × 0.3)
```

#### 3.6. Encoding biến phân loại

| Loại encoding | Cột áp dụng | Ý nghĩa |
|---------------|-------------|---------|
| Label Encoding | Gender, Hometown, Current_Address, Admission_Mode, Club_Member | Số nguyên 0, 1, 2... |
| Frequency Encoding | Như trên | Tần suất xuất hiện |
| Target Encoding | Trừ Club_Member | Mean của Academic_Status theo nhóm |

```python
Away_From_Home = (Hometown != Current_Address).astype(int)
```

---

### Bước 4: Chuẩn bị Dataset

```python
# Drop các cột đã được xử lý thành features
drop_cols = ['Student_ID', 'Advisor_Notes', 'Personal_Essay', 
             'Full_Text', 'English_Level', *att_cols, *cat_cols]

X_final      = df_all[:n_train].drop(drop_cols)
y_final      = train['Academic_Status']
X_test_final = df_all[n_train:].drop(drop_cols)
```

**Điền giá trị thiếu:**
```python
# IterativeImputer (MICE) – chỉ fit trên train để tránh data leakage
imputer = IterativeImputer(max_iter=10, random_state=42)
X_final      = imputer.fit_transform(X_final)
X_test_final = imputer.transform(X_test_final)
```

---

### Bước 5: Ensemble Learning với Stacking

#### 5.1. Class Weights

```python
class_weights = {
    0: 1.0,  # Normal  – chiếm đa số
    1: 3.5,  # Warning – ít hơn
    2: 8.0   # Dropout – rất ít, quan trọng nhất
}
```

#### 5.2. 9 Base Models (Level-1)

| Mô hình | Tham số chính | Trọng số Voting |
|---------|---------------|-----------------|
| LightGBM | lr=0.015, leaves=45, n_est=1500 | 2.0 |
| LightGBM 2 | lr=0.018, leaves=50, seed=123 | 1.8 |
| XGBoost | lr=0.015, depth=9, n_est=1500 | 2.0 |
| XGBoost 2 | lr=0.018, depth=8, seed=123 | 1.8 |
| CatBoost | lr=0.015, depth=9, l2=2 | 1.9 |
| CatBoost 2 | depth=8, l2=3, seed=123 | 1.7 |
| Random Forest | n_est=1000, depth=24 | 0.8 |
| Extra Trees | n_est=1000, depth=24 | 0.8 |
| HistGradBoost | max_iter=500, lr=0.05 | 1.2 |

#### 5.3. 5-Fold Stratified Cross-Validation

```
Fold 1: [████████████████░░░░] → OOF predictions fold 1
Fold 2: [████████░░░░████████] → OOF predictions fold 2
Fold 3: [████░░░░████████████] → ...
Fold 4: [░░░░████████████████] → ...
Fold 5: [████████████░░░░████] → ...
```

#### 5.4. Meta-Learner Stacking (Level-2)

```python
# Input: OOF predictions của 9 mô hình
meta_features_train.shape  # (n_train, 27)  = 9 models × 3 classes

# 2 Meta-learners
meta1 = LogisticRegression(C=0.1, class_weight='balanced', solver='saga')
meta2 = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=20)

# Blend cuối
meta_oof_combined = 0.5 × LR_OOF + 0.5 × LGB_OOF
oof_preds_blended = 0.3 × meta_oof_combined + 0.7 × voting_OOF
```

---

### Bước 6: Tối ưu hóa ngưỡng quyết định

**Logic phân loại tùy chỉnh:**
```
if P(class=2) >= T2  →  Dự đoán: Dropout (2)
elif P(class=1) >= T1 →  Dự đoán: Warning (1)
else                  →  Dự đoán: Normal  (0)
```

**3 bước tối ưu:**

```
Bước 1 – Coarse Grid Search:
  T2, T1 ∈ [0.1, 0.6), bước = 0.02
  ~625 tổ hợp
  ↓
Bước 2 – Fine Grid Search:
  T2 ∈ [best_T2 ± 0.04], bước = 0.002
  T1 ∈ [best_T1 ± 0.04], bước = 0.002
  ↓
Bước 3 – Nelder-Mead:
  Tối ưu hóa liên tục, không cần gradient
  xatol=1e-4, fatol=1e-5
```

**Vectorized prediction (tối ưu tốc độ):**
```python
mask2 = probs[:, 2] >= t2
mask1 = (~mask2) & (probs[:, 1] >= t1)
preds = np.where(mask2, 2, np.where(mask1, 1, 0))
```

---

### Bước 7: Huấn luyện cuối cùng

```python
# 1. Fit trên 100% train data
voting_clf.fit(X_final, y_final, sample_weight=sample_weights)

# 2. Predict test với 9 mô hình riêng lẻ
test_probs_voting = weighted_average(test_individual, voting_weights)

# 3. Tạo meta features cho test
meta_features_test = np.hstack([test_individual[name] for name in models])

# 4. Meta-learner predict
test_probs_meta = 0.5 * meta1.predict_proba(meta_features_test) \
                + 0.5 * meta2.predict_proba(meta_features_test)

# 5. Blend
test_probs = 0.3 * test_probs_meta + 0.7 * test_probs_voting

# 6. Áp dụng ngưỡng tối ưu
test_predictions = [2 if p[2] >= T2 else 1 if p[1] >= T1 else 0
                    for p in test_probs]
```

---

### Bước 8: Dictionary Override

Ý tưởng: Nếu trong tập train, một `Advisor_Notes` nhất định **luôn** đi kèm với cùng một nhãn → dùng như "từ điển tra cứu" để ghi đè dự đoán mô hình.

**Phát hiện mâu thuẫn:** Loại bỏ các ghi chú có nhiều hơn 1 nhãn khác nhau khỏi từ điển.

**3 mức confidence:**

| Mức | Điều kiện | Hành động |
|-----|-----------|-----------|
| **High** | Xuất hiện ≥ 3 lần, cùng nhãn | Ghi đè **vô điều kiện** |
| **Medium** | Xuất hiện 2 lần, cùng nhãn | Ghi đè khi `model_confidence < 0.65` |
| **Low** | Xuất hiện 1 lần | Ghi đè khi `model_confidence < 0.45` |

```python
model_confidence = test_probs[idx][current_pred]  # Xác suất lớp được chọn
```

---

### Bước 9: Lưu kết quả

```python
submission = pd.DataFrame({
    'Student_ID': test_ids,
    'Academic_Status': test_predictions
})
submission.to_csv('submission.csv', index=False)
```

---

## 🚀 Những điểm cải tiến nổi bật

| # | Cải tiến | Chi tiết |
|---|----------|----------|
| 1 | **Trọng số văn bản 4×** | `Advisor_Notes` nhân 4 lần (vs 3× trước đó) |
| 2 | **7000 TF-IDF features** | Tăng từ 5300 lên 7000, thêm trigram và char n-gram |
| 3 | **Teen code dictionary mở rộng** | Bổ sung nhiều viết tắt, typo phổ biến hơn |
| 4 | **Sentiment Analysis 5 chỉ số** | `Neg`, `Pos`, `Ratio`, `Diff`, `Score` |
| 5 | **Class weights cải tiến** | Dropout weight: 7.0 → **8.0** |
| 6 | **12 ngưỡng điểm danh** | Thêm ngưỡng 95% (vs 11 ngưỡng trước đó) |
| 7 | **Outlier Detection + Winsorizing** | Hệ thống xử lý ngoại lệ với `Att_Outlier_Count` |
| 8 | **Consecutive High Streak** | `Att_Consecutive_High` – đặc trưng mới |
| 9 | **Fine Grid Search 0.002** | Coarse-to-Fine: 10× chính xác hơn |
| 10 | **Dictionary Override 3 mức** | High/Med/Low confidence (vs 2 mức trước) |
| 11 | **Tương tác 3 chiều** | `Debt_F_Att`, `F_Att_Trend`, `F_Att_Recent` |
| 12 | **Dual Meta-Learner** | LR + LightGBM trong tầng stacking |
| 13 | **Nelder-Mead Optimization** | Tinh chỉnh ngưỡng liên tục sau grid search |
| 14 | **Iterative Imputer (MICE)** | Điền missing value thông minh hơn mean |
| 15 | **Training Score transformations** | Thêm `Squared`, `Log` để bắt quan hệ phi tuyến |

---

## 🛡️ Lưu ý kỹ thuật quan trọng

### 1. Tránh Data Leakage

```python
# ✅ ĐÚNG: chỉ fit trên train
imputer.fit(X_train)
X_train = imputer.transform(X_train)
X_test  = imputer.transform(X_test)   # KHÔNG fit lại

# ✅ ĐÚNG: OOF predictions cho text meta-features
oof_probs = cross_val_predict(model, X_text_train, y, cv=8, method='predict_proba')

# ✅ ĐÚNG: Target encoding chỉ dùng nhãn train
target_map = train.groupby(col)['Academic_Status'].mean()
```

### 2. Stratified K-Fold

Đảm bảo mỗi fold có **tỉ lệ 3 lớp giống nhau** – đặc biệt quan trọng khi dữ liệu mất cân bằng (imbalanced).

### 3. OOF Predictions

Out-Of-Fold = dự đoán cho mỗi mẫu khi nó **không nằm trong tập training** của fold đó. Không bị data leakage, phản ánh chính xác hiệu năng thực tế.

### 4. Softmax cho RidgeClassifier

```python
# RidgeClassifier trả về decision_function, không phải probability
scores = ridge.decision_function(X)
probs  = np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)  # softmax
```

### 5. Sparse Matrix với hstack

```python
from scipy.sparse import hstack

# Ghép 3 TF-IDF matrices mà không cần chuyển về dense
X_text = hstack([tfidf_12_matrix, tfidf_3_matrix, tfidf_char_matrix])
```

### 6. Vectorized Threshold

```python
# ✅ Nhanh hơn hàng trăm lần so với for loop
mask2 = probs[:, 2] >= t2
mask1 = (~mask2) & (probs[:, 1] >= t1)
preds = np.where(mask2, 2, np.where(mask1, 1, 0))
```

---

## 📊 Kết quả mong đợi

| Metric | Giá trị kỳ vọng |
|--------|----------------|
| CV Macro F1 (OOF) | 0.880 – 0.895 |
| Kaggle Macro F1 | 0.880 – 0.890+ |

### Phân phối dự đoán điển hình

```
Class 0 (Normal)  : ████████████████████ ~60-70%
Class 1 (Warning) : ████████ ~20-25%
Class 2 (Dropout) : ████ ~8-15%
```

---

## 📄 License

Dự án này được phân phối theo giấy phép MIT. Xem file [LICENSE](LICENSE) để biết thêm chi tiết.

---

<div align="center">
  <strong>Made with ❤️ for Vietnamese Student Support</strong><br>
  <sub>Phân loại tình trạng học tập để hỗ trợ sinh viên kịp thời</sub>
</div>