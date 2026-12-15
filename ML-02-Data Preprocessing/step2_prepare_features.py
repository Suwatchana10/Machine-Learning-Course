import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

IN_PATH = r"E:\clustering\results\features_clean.csv"
OUT_DIR = r"E:\clustering\results"
os.makedirs(OUT_DIR, exist_ok=True)

# 1. อ่านไฟล์ที่ทำความสะอาดแล้วจาก Step 1
df = pd.read_csv(IN_PATH)

# 2. เลือกเฉพาะคอลัมน์ตัวเลขที่เป็นฟีเจอร์อิเล็กโทรด EEG
feature_cols = df.select_dtypes(include=[np.number]).columns.tolist()
X = df[feature_cols].copy()

# 3. จัดการค่า inf / -inf และค่าว่าง (NaN) ถ้ามี
X = X.replace([np.inf, -np.inf], np.nan)
missing_count = int(X.isna().sum().sum())
if missing_count > 0:
  X = X.fillna(X.median())

# 4. ปรับสเกลข้อมูลด้วย StandardScaler (ค่าเฉลี่ย ~ 0, ส่วนเบี่ยงเบนมาตรฐาน ~ 1)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5. แปลงกลับเป็นตารางแล้วบันทึกเป็นไฟล์กลางสำหรับ Step ถัดไป
scaled_df = pd.DataFrame(X_scaled, columns=feature_cols)
save_path = os.path.join(OUT_DIR, "features_scaled.csv")
scaled_df.to_csv(save_path, index=False)

print("Step 2 เสร็จแล้ว!")
print("จำนวนฟีเจอร์ที่ใช้:", len(feature_cols))
print("จำนวนค่าว่างที่จัดการ:", missing_count)
print("ขนาดข้อมูลหลังปรับสเกล:", scaled_df.shape)
print("บันทึกไฟล์ไปที่:", save_path)