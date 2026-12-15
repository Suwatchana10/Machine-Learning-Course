import os
import pandas as pd

FILE_PATH = r"E:\clustering\features_raw.csv\features_raw.csv"
OUT_DIR = r"E:\clustering\results"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(FILE_PATH)
df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

save_path = os.path.join(OUT_DIR, "features_clean.csv")
df.to_csv(save_path, index=False)

print("Step 1 เสร็จแล้ว!")
print("ขนาดข้อมูลหลังล้างคอลัมน์ Unnamed:", df.shape)
print("จำนวนค่าว่างทั้งหมด:", int(df.isna().sum().sum()))
print("บันทึกไฟล์ไปที่:", save_path)