import pandas as pd

# แก้ชื่อไฟล์ท้ายสุดให้ตรงกับไฟล์ที่อยู่ข้างในโฟลเดอร์ features_raw.csv นะครับ
file_path = r"E:\clustering\features_raw.csv\features_raw.csv"

df = pd.read_csv(file_path)

print("ขนาดข้อมูล (แถว, คอลัมน์):", df.shape)
print("\nชื่อคอลัมน์ทั้งหมด:")
print(df.columns.tolist())
print("\nตัวอย่าง 5 แถวแรก:")
print(df.head())
