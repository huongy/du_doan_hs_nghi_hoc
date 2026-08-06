import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt

# Load mô hình đã huấn luyện
model = joblib.load('model_pipeline.pkl')

st.title(' Dự đoán nguy cơ học sinh bỏ học')

# Giao diện nhập liệu
st.header(" Nhập thông tin học sinh")
sex = st.selectbox('Giới tính', ['F', 'M'])
age = st.number_input('Tuổi', min_value=10, max_value=25, value=17)
studytime = st.slider('Thời gian học mỗi tuần (1-4)', 1, 4, 2)
failures = st.slider('Số lần trượt trước đó', 0, 4, 0)
absences = st.number_input('Số buổi nghỉ học', min_value=0, value=4)
G1 = st.slider('Điểm kỳ 1 (G1)', 0, 20, 10)
G2 = st.slider('Điểm kỳ 2 (G2)', 0, 20, 10)

# Khi người dùng ấn nút "Dự đoán"
if st.button(' Dự đoán'):
    # Tạo DataFrame đầu vào đúng cấu trúc
    input_data = pd.DataFrame([[sex, age, studytime, failures, absences, G1, G2]],
                              columns=['sex', 'age', 'studytime', 'failures', 'absences', 'G1', 'G2'])

    # Dự đoán
    prediction = model.predict(input_data)[0]

    # Đánh giá kết quả
    if prediction < 10:
        result_text = f" Dự đoán: **{prediction:.1f} điểm** → **Nguy cơ trượt** ❌"
    else:
        result_text = f" Dự đoán: **{prediction:.1f} điểm** → **An toàn** 🎉"

    st.markdown(result_text)


st.header(" Phân tích dữ liệu học sinh")

# Đọc dữ liệu gốc
df = pd.read_csv("student-mat.csv", sep=';')
df.columns = df.columns.str.strip()

# Biểu đồ 1: Phân bố điểm G3
st.subheader(" Phân bố điểm G3 của học sinh")
fig1, ax1 = plt.subplots()
ax1.hist(df['G3'], bins=21, color='skyblue', edgecolor='black')
ax1.set_xlabel('Điểm G3')
ax1.set_ylabel('Số học sinh')
ax1.set_title('Biểu đồ phân bố điểm G3')
st.pyplot(fig1)

# Biểu đồ 2: Phân bố học sinh theo nhóm điểm
st.subheader(" Phân loại học sinh theo mức điểm")

# Tạo cột phân loại mức điểm
def categorize(score):
    if score < 10:
        return 'Yếu'
    elif score < 13:
        return 'Trung bình'
    elif score < 16:
        return 'Khá'
    else:
        return 'Giỏi'

df['Phân loại'] = df['G3'].apply(categorize)

# Vẽ biểu đồ
fig3, ax3 = plt.subplots()
df['Phân loại'].value_counts().reindex(['Yếu', 'Trung bình', 'Khá', 'Giỏi']).plot(kind='bar', color='mediumseagreen', ax=ax3)
ax3.set_xlabel('Mức điểm')
ax3.set_ylabel('Số học sinh')
ax3.set_title('Phân bố học sinh theo mức điểm G3')
st.pyplot(fig3)

