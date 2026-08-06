import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# 1. Đọc dữ liệu
df = pd.read_csv("student-mat.csv", sep=';')
df.columns = df.columns.str.strip()  # Xóa khoảng trắng ở tên cột nếu có

print(df.head())
print(df.info())

# 2. Chọn các đặc trưng đầu vào và đầu ra
features = ['sex', 'age', 'studytime', 'failures', 'absences', 'G1', 'G2']
X = df[features]
y = df['G3']

# 3. Tách tập huấn luyện và kiểm tra (80/20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Tiền xử lý
num_cols = ['age', 'studytime', 'failures', 'absences', 'G1', 'G2']
cat_cols = ['sex']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
    ]
)

# 5. Tạo pipeline mô hình
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])

# 6. Huấn luyện mô hình
model.fit(X_train, y_train)

# 7. Dự đoán và đánh giá mô hình trên tập test
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Đánh giá mô hình:")
print(f"MAE (Sai số tuyệt đối trung bình): {mae:.2f}")
print(f"MSE (Sai số bình phương trung bình): {mse:.2f}")
print(f"R² (Hệ số xác định): {r2:.2f}")


# 8. Lưu mô hình đã huấn luyện
joblib.dump(model, 'model_pipeline.pkl')
print(" Mô hình đã được huấn luyện và lưu thành công.")

