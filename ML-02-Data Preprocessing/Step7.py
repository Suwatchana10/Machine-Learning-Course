import os
import pandas as pd
import matplotlib.pyplot as plt

# 1. กำหนด Path ของไฟล์ผลลัพธ์จาก Step 3 (ไดร์ฟ E)
RESULT_PATH = r"E:\clustering\results\cluster_result.csv"
OUT_DIR = r"E:\clustering\figures"
os.makedirs(OUT_DIR, exist_ok=True)

# 2. โหลดข้อมูลผลลัพธ์ที่มีค่า pc1, pc2, cluster_k2 และ cluster_k5 อยู่แล้ว
df = pd.read_csv(RESULT_PATH)

# 3. สร้างกราฟเปรียบเทียบ 2 รูปคู่กัน (ซ้าย: k=2, ขวา: k=5)
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# --- กราฟซ้าย: K-Means Clusters k=2 (PCA 2D) ---
for c in sorted(df["cluster_k2"].unique()):
    sub = df[df["cluster_k2"] == c]
    axes[0].scatter(
        sub["pc1"], sub["pc2"],
        s=15, alpha=0.75,
        label=f"Cluster {c} (n={len(sub)})"
    )
axes[0].set_title("K-Means Clusters k=2 (PCA 2D)", fontsize=12)
axes[0].set_xlabel("PC 1")
axes[0].set_ylabel("PC 2")
axes[0].grid(True, linestyle='--', alpha=0.3)
axes[0].legend(loc="upper left", frameon=True)

# --- กราฟขวา: K-Means Clusters k=5 (PCA 2D) ---
for c in sorted(df["cluster_k5"].unique()):
    sub = df[df["cluster_k5"] == c]
    axes[1].scatter(
        sub["pc1"], sub["pc2"],
        s=15, alpha=0.75,
        label=f"Cluster {c} (n={len(sub)})"
    )
axes[1].set_title("K-Means Clusters k=5 (PCA 2D)", fontsize=12)
axes[1].set_xlabel("PC 1")
axes[1].set_ylabel("PC 2")
axes[1].grid(True, linestyle='--', alpha=0.3)
axes[1].legend(loc="upper left", frameon=True)

# 4. ปรับระยะห่างและบันทึกรูปภาพ
plt.tight_layout()
save_path = os.path.join(OUT_DIR, "pca_kmeans_k2_vs_k5.png")
plt.savefig(save_path, dpi=300)
plt.show()

print(f"บันทึกกราฟสำเร็จที่: {save_path}")
