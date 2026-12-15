
# ML-02-Clustering

โปรเจกต์ Python สำหรับจัดกลุ่มข้อมูลฟีเจอร์สัญญาณ EEG จำนวน 32 ช่องสัญญาณด้วยอัลกอริทึม K-Means ครอบคลุมตั้งแต่การทำความสะอาดข้อมูล การปรับสเกลฟีเจอร์ การจัดกลุ่มคลัสเตอร์ การประเมินผล การปรับจูนพารามิเตอร์ ไปจนถึงการสร้างกราฟและบันทึกผลลัพธ์เป็นไฟล์ `.csv` และ `.png`[cite: 17, 19, 20, 21, 22, 23, 24]

## ข้อมูลและการตั้งค่าการทดลอง (Dataset and Experiment Setup)

| รายการ (Setting) | รายละเอียด (Value) |
| :--- | :--- |
| ชุดข้อมูล (Dataset) | `features_raw.csv` (ข้อมูลฟีเจอร์ EEG ที่ยังไม่มีป้ายกำกับ / unlabeled) |
| จำนวนข้อมูล (Samples) | `8,064` แถว |
| จำนวนฟีเจอร์ (Features) | `32` คอลัมน์ตัวเลขของช่องสัญญาณ EEG (`Fp1` ถึง `O2` หลังลบคอลัมน์ `Unnamed: 32`) |
| การปรับสเกล (Scaling) | `StandardScaler` (ค่าเฉลี่ยประมาณ 0, ส่วนเบี่ยงเบนมาตรฐานประมาณ 1) |
| อัลกอริทึม (Algorithm) | `K-Means`, `n_init=10`, `random_state=42` |
| โมเดลที่ทดลอง (Models) | `k = 5` (โมเดลหลัก) และ `k = 2` |
| การเลือกจำนวนคลัสเตอร์ `k` | วิธี Elbow (`inertia`) ร่วมกับ `silhouette_score` ช่วง `k = 2–10` |
| การลดมิติเพื่อพล็อตกราฟ | PCA เหลือ 2 มิติ (`PC1` 59.00% + `PC2` 22.78% = อธิบายความแปรปรวนได้ `81.78%`)[cite: 17, 19, 20, 21] |

## โครงสร้างโปรเจกต์ (Project Structure)

```text
clustering/
├── step1_load_data_2.py        # ตรวจสอบขนาดข้อมูล ชื่อคอลัมน์ และตัวอย่างแถวแรกจาก CSV ดิบ
├── step1_load_clean_2.py       # ลบคอลัมน์ Unnamed -> บันทึกเป็น results/features_clean.csv
├── step2_prepare_features_2.py # จัดการค่า inf/NaN และปรับสเกล -> บันทึกเป็น results/features_scaled.csv
├── step3_k_mean_2.py           # คำนวณ Elbow + K-Means (k=2, k=5) + PCA -> บันทึกเป็น results/cluster_result.csv
├── step4_evaluation_2.py       # คำนวณค่าประเมินภายในและสรุปขนาดคลัสเตอร์ -> บันทึกเป็น results/evaluation.csv
├── step5_tune_kmean_2.py       # ทดสอบกริดพารามิเตอร์และความเสถียรข้าม seed -> บันทึกเป็น results/tuning_*.csv
├── step6_plot_mydata_2.py      # พล็อตกราฟผลการจูนและความเสถียร -> บันทึกเป็น figures/9_tuning_scaler_k.png, figures/11_tuning_stability.png
├── Step7.py                    # พล็อตกราฟเปรียบเทียบคลัสเตอร์ k=2 และ k=5 บน PCA 2D -> บันทึกเป็น figures/pca_kmeans_k2_vs_k5.png
├── results/                    # โฟลเดอร์เก็บไฟล์ผลลัพธ์ .csv
└── figures/                    # โฟลเดอร์เก็บไฟล์กราฟ .png
```[cite: 17, 18, 19, 20, 21, 22, 23, 24]

## วิธีติดตั้งและรันโค้ด (How to Run)

ติดตั้งไลบรารีที่จำเป็นก่อน (หากเก็บไฟล์ CSV ไว้คนละพาธ ให้แก้ `FILE_PATH` / `file_path` ในสคริปต์ Step 1 ให้ตรงกับเครื่องของคุณ)[cite: 17, 18, 23]:

```bash
pip install numpy pandas scikit-learn matplotlib
```

รันไฟล์ตามลำดับขั้นตอนนี้[cite: 17, 18, 19, 20, 21, 22, 23, 24]:

```bash
python step1_load_data_2.py
python step1_load_clean_2.py
python step2_prepare_features_2.py
python step3_k_mean_2.py
python step4_evaluation_2.py
python step5_tune_kmean_2.py
python step6_plot_mydata_2.py
python Step7.py
```

## ผลการแบ่งกลุ่มคลัสเตอร์ (Clustering Performance)

| โมเดล (Model) | จำนวนสมาชิกแต่ละคลัสเตอร์ | Silhouette | Davies-Bouldin | Calinski-Harabasz |
| :--- | :--- | :---: | :---: | :---: |
| K-Means, `k = 5` | Cluster 0: 3,446 · Cluster 1: 3,668 · Cluster 2: 61 · Cluster 3: 257 · Cluster 4: 632 | `0.1730` | `1.1977` | `2267.02` |
| K-Means, `k = 2` | Cluster 0: 7,673 · Cluster 1: 391 | `0.5628` | `0.9027` | `1970.40` |[cite: 20, 21]

**สรุปผล:** เมื่อใช้ `k = 2` ได้ค่า Silhouette (`0.5628`) และ Davies-Bouldin (`0.9027`) ที่แยกกลุ่มได้ดีกว่า `k = 5` (`0.1730` และ `1.1977`) โดยข้อมูลส่วนใหญ่ (`7,673` จาก `8,064` แถว) อยู่ใน Cluster 0 และมี `391` แถวแยกเป็นอีกกลุ่มหนึ่ง[cite: 17, 20, 21]

![K-Means Clusters k=2 vs k=5](figures/pca_kmeans_k2_vs_k5.png)

| **กราฟ PCA เปรียบเทียบ K-Means (`k = 2`) และ K-Means (`k = 5`)**<br>ข้อมูลกระจุกตัวหนาแน่นใกล้จุดศูนย์กลางและมีหางกระจายยาวตามแนวแกน โดย PCA 2 มิติอธิบายความแปรปรวนรวมได้ 81.78%[cite: 20, 24] |
| :--- |

## การปรับจูนพารามิเตอร์ของ K-Means (Fine-Tuning K-Means Parameters)

| พารามิเตอร์ (Parameter) | ค่าที่นำมาทดสอบ | ผลกระทบต่อผลลัพธ์ |
| :--- | :--- | :--- |
| `scaler` | `standard`, `minmax`, `robust` | ส่งผลต่อความไวต่อสเกลและค่า Silhouette / Inertia ในแต่ละค่า `k` |
| `n_clusters` | `2, 3, 4, 5, 6` | ค่า `k` ที่มากขึ้นช่วยให้ Inertia ลดลงและซอยกลุ่มย่อยตามหางข้อมูล |
| `n_init` | `1, 10, 20` | ค่า `n_init` ที่สูงขึ้นช่วยลดความแปรปรวนเมื่อเปลี่ยน `random_state` |
| `init` | `k-means++`, `random` | `k-means++` มีแนวโน้มให้ผลลัพธ์สม่ำเสมอมากกว่าการสุ่มเริ่มต้นแบบ `random` |
| `max_iter` | `10, 100, 300` | กำหนดจำนวนรอบสูงสุดในการอัปเดตจุดศูนย์กลางคลัสเตอร์ |
| `algorithm` | `lloyd`, `elkan` | ใช้วิธีคำนวณระยะห่างที่ต่างกันเพื่อให้ได้ผลลัพธ์การจัดกลุ่ม |[cite: 22]

### การตั้งค่าที่ดีที่สุดแยกตาม Scaler และ `k` (เรียงตาม Silhouette)

| Scaler | `k` | `init` | `n_init` | `max_iter` | `algorithm` | Inertia | `n_iter` | เวลา (วินาที) | Silhouette |
| :--- | :---: | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| `minmax` | 2 | `k-means++` | 10 | 300 | `lloyd` | 1097.05 | 8 | 0.1374 | 0.5266 |
| `minmax` | 3 | `random` | 20 | 10 | `lloyd` | 894.94 | 10 | 0.0929 | 0.5151 |
| `minmax` | 4 | `random` | 1 | 10 | `lloyd` | 851.74 | 10 | 0.0092 | 0.2093 |
| `minmax` | 5 | `k-means++` | 1 | 10 | `lloyd` | 695.71 | 10 | 0.0116 | 0.1726 |
| `minmax` | 6 | `random` | 1 | 10 | `lloyd` | 633.87 | 10 | 0.0096 | 0.1720 |
| `robust` | 2 | `k-means++` | 1 | 300 | `lloyd` | 288261.68 | 49 | 0.0551 | 0.6242 |
| `robust` | 3 | `random` | 20 | 10 | `lloyd` | 206503.10 | 10 | 0.1065 | 0.6204 |
| `robust` | 4 | `random` | 20 | 10 | `lloyd` | 173280.28 | 10 | 0.0766 | 0.2250 |
| `robust` | 5 | `k-means++` | 20 | 10 | `lloyd` | 148856.39 | 10 | 0.1366 | 0.2064 |
| `robust` | 6 | `k-means++` | 1 | 10 | `lloyd` | 132384.04 | 10 | 0.0151 | 0.2074 |
| `standard` | 2 | `k-means++` | 20 | 300 | `lloyd` | 207366.38 | 51 | 0.1896 | 0.5628 |
| `standard` | 3 | `random` | 20 | 10 | `lloyd` | 161332.69 | 10 | 0.0585 | 0.5656 |
| `standard` | 4 | `k-means++` | 1 | 10 | `lloyd` | 153582.82 | 10 | 0.0118 | 0.3304 |
| `standard` | 5 | `random` | 1 | 10 | `lloyd` | 125572.77 | 10 | 0.0140 | 0.1879 |
| `standard` | 6 | `random` | 1 | 300 | `lloyd` | 110790.85 | 44 | 0.0229 | 0.1734 |[cite: 23]

### ความเสถียรเมื่อทดลอง 10 Random Seeds (`standard` scaler, `k = 5`)

| `init` | `n_init` | Inertia (ค่าเฉลี่ย ± ส่วนเบี่ยงเบนมาตรฐาน) | Silhouette (ค่าเฉลี่ย ± ส่วนเบี่ยงเบนมาตรฐาน) |
| :--- | :---: | :---: | :---: |
| `k-means++` | 1 | `122051.526 ± 230.9078` | `0.1622 ± 0.0049` |
| `k-means++` | 10 | `121427.255 ± 0.9100` | `0.1736 ± 0.0002` |
| `k-means++` | 20 | `121426.499 ± 0.5469` | `0.1735 ± 0.0001` |
| `random` | 1 | `122121.422 ± 70.2252` | `0.1604 ± 0.0027` |
| `random` | 10 | `121899.085 ± 248.9039` | `0.1664 ± 0.0038` |
| `random` | 20 | `121721.915 ± 310.1240` | `0.1691 ± 0.0046` |[cite: 23]

**ข้อสรุป:** การใช้ `k-means++` ร่วมกับ `n_init = 10` หรือ `20` ให้ความแปรปรวนข้าม seed ต่ำมาก (`inertia std` น้อยกว่า `1.0`) ในขณะที่การสุ่มเริ่มต้นแบบ `random` มีความแกว่งมากกว่า[cite: 23]

![Grid Search Scaler and k](figures/9_tuning_scaler_k.png)

| **เปรียบเทียบ Scaler และจำนวนคลัสเตอร์ `k`**<br>แสดงค่า Silhouette, Inertia และเวลาประมวลผลของ `standard`, `minmax` และ `robust` เมื่อ `k = 2` ถึง `6`[cite: 23] |
| :--- |

![Stability over 10 Seeds](figures/11_tuning_stability.png)

| **ความเสถียรเมื่อทดสอบ 10 Seeds**<br>แสดงค่าเฉลี่ยและส่วนเบี่ยงเบนมาตรฐานของ Inertia และ Silhouette ตาม `init` และ `n_init` (ใช้ `standard` scaler, `k = 5`)[cite: 23] |
| :--- |

## ไฟล์ผลลัพธ์ที่สร้างขึ้น (Generated Output Files)

* `results/features_clean.csv` — ข้อมูลที่ทำความสะอาดและลบคอลัมน์ `Unnamed` แล้ว
* `results/features_scaled.csv` — ฟีเจอร์ที่ผ่านการปรับสเกลด้วย `StandardScaler`
* `results/elbow_result.csv` — ค่า Inertia และ Silhouette สำหรับ `k = 2–10`
* `results/cluster_result.csv` — ผลการจัดกลุ่ม (`k = 5`, `k = 2`) พร้อมพิกัด PCA 2 มิติ (`pc1`, `pc2`)
* `results/cluster_centers.csv` — จุดศูนย์กลางคลัสเตอร์ที่แปลงกลับเป็นสเกลเริ่มต้นของข้อมูล (`k = 5`)
* `results/evaluation.csv`, `results/cluster_summary_k5.csv`, `results/cluster_summary_k2.csv` — ค่าประเมินผลภายในและสรุปจำนวนสมาชิกในแต่ละคลัสเตอร์
* `results/tuning_result.csv`, `results/tuning_best_per_k.csv`, `results/tuning_stability.csv`, `results/cluster_result_tuned.csv` — ผล Grid Search ความเสถียรข้าม seed และผลการจัดกลุ่มหลังจูนพารามิเตอร์
* `figures/9_tuning_scaler_k.png`, `figures/11_tuning_stability.png`, `figures/pca_kmeans_k2_vs_k5.png` — กราฟที่สร้างจาก `step6_plot_mydata_2.py` และ `Step7.py`[cite: 17, 19, 20, 21, 22, 23, 24]
