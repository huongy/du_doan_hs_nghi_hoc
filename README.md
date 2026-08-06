# 🎓 Student Performance Prediction using Machine Learning

Ứng dụng dự đoán kết quả học tập của học sinh bằng Machine Learning, được phát triển bằng **Python** và **Streamlit**. Hệ thống cho phép nhập thông tin học sinh, dự đoán điểm cuối kỳ (G3) và đánh giá mức độ rủi ro học tập thông qua giao diện trực quan.

---

## 📌 Giới thiệu

Đây là đồ án môn **Kỹ nghệ tri thức và Học máy** với mục tiêu ứng dụng Machine Learning để dự đoán kết quả học tập của học sinh dựa trên dữ liệu thực tế từ bộ dữ liệu **Student Performance** của **UCI Machine Learning Repository**.

Thông qua việc phân tích dữ liệu và huấn luyện mô hình, hệ thống hỗ trợ giáo viên hoặc nhà quản lý giáo dục phát hiện sớm học sinh có nguy cơ đạt kết quả học tập thấp.

---

## 🚀 Tính năng

- Dự đoán điểm cuối kỳ (G3) của học sinh.
- Đánh giá mức độ:
  - ✅ An toàn
  - ⚠️ Nguy cơ trượt
- Giao diện Web xây dựng bằng Streamlit.
- Phân tích dữ liệu trực quan bằng biểu đồ.
- Hỗ trợ nhập dữ liệu trực tiếp từ giao diện.

---

## 🛠️ Công nghệ sử dụng

| Công nghệ | Mục đích |
|-----------|----------|
| Python | Ngôn ngữ lập trình |
| Pandas | Xử lý dữ liệu |
| NumPy | Tính toán |
| Scikit-learn | Huấn luyện mô hình Machine Learning |
| Streamlit | Xây dựng giao diện Web |
| Matplotlib | Vẽ biểu đồ |
| Joblib | Lưu và tải mô hình |

---

## 📂 Dataset

Nguồn dữ liệu:

> Student Performance Dataset  
> UCI Machine Learning Repository

Thông tin:

- Khoảng **395 học sinh**
- File dữ liệu: `student-mat.csv`
- Biến mục tiêu:
  - `G3` (Điểm cuối kỳ)

Các đặc trưng sử dụng:

- Sex
- Age
- Study Time
- Failures
- Absences
- G1
- G2

---

## ⚙️ Quy trình xây dựng mô hình

### 1. Thu thập dữ liệu

- Student Performance Dataset
- Định dạng CSV

### 2. Tiền xử lý

- Làm sạch dữ liệu
- Chuẩn hóa dữ liệu bằng `StandardScaler`
- Mã hóa dữ liệu bằng `OneHotEncoder`
- Sử dụng `ColumnTransformer`

### 3. Chia dữ liệu

- Train: 80%
- Test: 20%

### 4. Huấn luyện

Mô hình sử dụng:

```
Linear Regression
```

Pipeline:

```
Input Data
      │
Preprocessing
      │
StandardScaler
      │
OneHotEncoder
      │
Linear Regression
      │
Prediction
```

### 5. Đánh giá mô hình

Các chỉ số:

- MAE
- MSE
- R² Score

Kết quả:

| Metric | Value |
|---------|-------|
| MAE | ≈ 1.35 |
| MSE | ≈ 4.52 |
| R² | ≈ 0.78 |

---

## 🖥️ Giao diện

Ứng dụng gồm:

### Trang nhập liệu

Cho phép nhập:

- Giới tính
- Tuổi
- Thời gian học
- Số lần trượt
- Số ngày nghỉ
- Điểm G1
- Điểm G2

Sau đó nhấn:

```
Predict
```

để nhận kết quả dự đoán.

---

### Trang phân tích

Hiển thị:

- Histogram phân bố điểm G3
- Bar Chart phân loại học sinh theo mức điểm

---

## 📁 Cấu trúc dự án

```text
Student-Performance-Prediction/
│
├── app.py
├── train_model.py
├── model_pipeline.pkl
├── student-mat.csv
├── requirements.txt
├── README.md
│
└── images/
```

---


## 📊 Machine Learning Pipeline

```text
Dataset
   │
   ▼
Data Cleaning
   │
   ▼
Feature Selection
   │
   ▼
Data Preprocessing
   │
   ▼
Train/Test Split
   │
   ▼
Linear Regression
   │
   ▼
Model Evaluation
   │
   ▼
Streamlit Deployment
```

---

## 📈 Kết quả

- Dự đoán điểm G3 với độ chính xác khá tốt.
- Sai số trung bình khoảng **1.35 điểm**.
- Mô hình giải thích được khoảng **78%** biến thiên của dữ liệu.

---

## 🔮 Hướng phát triển

- Logistic Regression
- Random Forest
- XGBoost
- LightGBM
- Neural Network
- Cross Validation
- Hyperparameter Tuning

---

## 📚 Tài liệu tham khảo

- UCI Machine Learning Repository
- Scikit-learn Documentation
- Streamlit Documentation

---

## ⭐ License

Project được thực hiện phục vụ mục đích học tập tại **Trường Đại học Mỏ - Địa chất**.
