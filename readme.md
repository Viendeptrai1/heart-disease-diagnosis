# BÁO CÁO CUỐI KỲ
# DỰ ĐOÁN BỆNH TIM MẠCH BẰNG PHƯƠNG PHÁP KẾT HỢP MÁY HỌC VỚI FEATURE ENGINEERING NÂNG CAO

---

## TÓM TẮT

**Vấn đề:** Bệnh tim mạch (Cardiovascular Disease - CVD) là nguyên nhân gây tử vong hàng đầu trên thế giới. Việc dự đoán sớm nguy cơ mắc bệnh tim mạch dựa trên dữ liệu lâm sàng là rất quan trọng để can thiệp kịp thời.

**Mục tiêu:** Xây dựng mô hình Machine Learning kết hợp (Ensemble) với Feature Engineering nâng cao có khả năng dự đoán chính xác nguy cơ mắc bệnh tim mạch.

**Các bước chính:**
1. Phân tích khám phá dữ liệu (EDA) và tiền xử lý
2. Feature Engineering nâng cao: Derived Features, Binning, K-Modes Clustering
3. Huấn luyện và đánh giá 10 mô hình đơn lẻ (Single Models)
4. Xây dựng 4 mô hình kết hợp (Ensemble Models)
5. So sánh với phương pháp baseline

**Đóng góp chính:** 
- Đề xuất phương pháp Feature Engineering nâng cao với 3 kỹ thuật: Derived Features (BMI, MAP), Binning (age_bin, bmi_class, map_class), và K-Modes Clustering
- Stacking Ensemble đạt F1-score **72.83%**, cải thiện **+1.17%** so với baseline
- Phương pháp đề xuất vượt trội hơn baseline ở hầu hết các mô hình

---

## 1. GIỚI THIỆU

### 1.1. Vấn đề và bài toán

Bệnh tim mạch (Cardiovascular Disease - CVD) là nguyên nhân gây tử vong hàng đầu trên toàn cầu, chiếm khoảng 31% tổng số ca tử vong mỗi năm. Việc phát hiện sớm nguy cơ mắc bệnh tim mạch là yếu tố then chốt giúp bác sĩ đưa ra các biện pháp phòng ngừa và điều trị kịp thời.

**Bài toán đặt ra:** Cho một tập dữ liệu gồm các thông tin sức khỏe của bệnh nhân (tuổi, huyết áp, cholesterol, BMI, thói quen sinh hoạt, v.v.), hãy xây dựng mô hình dự đoán xem bệnh nhân có nguy cơ mắc bệnh tim mạch hay không.

Đây là bài toán **phân loại nhị phân** (Binary Classification) với:
- **Đầu vào (X):** Vector đặc trưng $\mathbf{x} = (x_1, x_2, ..., x_n)$ chứa các chỉ số sức khỏe
- **Đầu ra (y):** Nhãn $y \in \{0, 1\}$, trong đó 0 = không mắc bệnh, 1 = mắc bệnh

### 1.2. Các phương pháp Machine Learning đã được sử dụng

Trong lĩnh vực dự đoán bệnh tim mạch, các phương pháp ML phổ biến gồm:

| Phương pháp | Cách tiếp cận | Ưu điểm | Nhược điểm |
|-------------|---------------|---------|------------|
| Logistic Regression | Mô hình tuyến tính | Đơn giản, dễ giải thích | Không bắt được quan hệ phi tuyến |
| Decision Tree | Chia không gian đệ quy | Trực quan, không cần chuẩn hóa | Dễ overfitting |
| Random Forest | Ensemble của nhiều cây | Giảm overfitting, robust | Khó giải thích, chậm |
| SVM | Tìm siêu phẳng tách biệt | Hiệu quả với dữ liệu cao chiều | Chậm với dữ liệu lớn |
| XGBoost/LightGBM | Gradient Boosting | Hiệu suất cao, xử lý tốt imbalanced data | Nhiều siêu tham số |
| Neural Network | Học biểu diễn phi tuyến | Bắt được pattern phức tạp | Cần nhiều dữ liệu, black-box |

### 1.3. Lý do đề xuất phương pháp mới

Mỗi mô hình đơn lẻ đều có ưu và nhược điểm riêng. Ngoài ra, **chất lượng của features đầu vào** ảnh hưởng rất lớn đến hiệu suất mô hình. Chúng tôi đề xuất:

1. **Feature Engineering nâng cao:** Tạo các features mới có ý nghĩa y khoa (MAP, BMI classification, Age binning, K-Modes clustering)
2. **Ensemble Methods:** Kết hợp nhiều mô hình để tận dụng thế mạnh của từng loại

**Lý do chọn các kỹ thuật Feature Engineering:**
- **MAP (Mean Arterial Pressure):** Chỉ số y khoa quan trọng, phản ánh tốt hơn tình trạng huyết áp
- **Binning:** Chuyển đổi biến liên tục thành categorical, giúp mô hình bắt được các ngưỡng y khoa
- **K-Modes Clustering:** Phát hiện các nhóm bệnh nhân tương tự dựa trên các yếu tố nguy cơ

### 1.4. Tổng quan các bước của mô hình đề xuất

```mermaid
flowchart TD
    A[Dữ liệu thô] --> B[Tiền xử lý dữ liệu]
    B --> C[Feature Engineering Nâng cao]
    C --> C1[Derived Features]
    C --> C2[Binning]
    C --> C3[K-Modes Clustering]
    C1 & C2 & C3 --> D[17 Features]
    D --> E[Train/Val/Test Split]
    E --> F[Huấn luyện Single Models]
    F --> G[Xây dựng Ensemble Models]
    G --> H[Đánh giá và So sánh]
```

---

## 2. CÔNG VIỆC LIÊN QUAN (Related Work)

### 2.1. Logistic Regression

**Ý tưởng chính:** Mô hình hóa xác suất thuộc lớp dương bằng hàm sigmoid:

$$P(y=1|\mathbf{x}) = \sigma(\mathbf{w}^T\mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^T\mathbf{x} + b)}}$$

**Hàm mất mát (Binary Cross-Entropy):**

$$\mathcal{L}(\mathbf{w}) = -\frac{1}{N}\sum_{i=1}^{N}[y_i\log(\hat{y}_i) + (1-y_i)\log(1-\hat{y}_i)]$$

**Kết quả (Proposed):** Accuracy = 73.46%, F1 = 71.38%, AUC = 79.79%

**Ưu điểm:** Đơn giản, nhanh, dễ triển khai, có thể giải thích được

**Nhược điểm:** Giả định quan hệ tuyến tính giữa features và log-odds

### 2.2. Decision Tree

**Ý tưởng chính:** Chia không gian đặc trưng thành các vùng con bằng cách tìm điểm chia tối ưu theo tiêu chí Gini hoặc Entropy.

**Chỉ số Gini Impurity:**

$$Gini(D) = 1 - \sum_{k=1}^{K} p_k^2$$

**Information Gain (Entropy):**

$$Entropy(D) = -\sum_{k=1}^{K} p_k \log_2(p_k)$$

$$IG(D, A) = Entropy(D) - \sum_{v \in Values(A)} \frac{|D_v|}{|D|} Entropy(D_v)$$

**Kết quả (Proposed):** Accuracy = 72.34%, F1 = 70.78%, AUC = 78.15%

### 2.3. Random Forest

**Ý tưởng chính:** Ensemble của nhiều Decision Tree được huấn luyện trên các bootstrap samples khác nhau.

**Công thức dự đoán (Hard Voting):**

$$\hat{y} = \text{mode}(\{h_1(\mathbf{x}), h_2(\mathbf{x}), ..., h_B(\mathbf{x})\})$$

**Kết quả (Proposed):** Accuracy = 73.94%, F1 = 72.59%, AUC = 80.43%

### 2.4. Support Vector Machine (SVM)

**Ý tưởng chính:** Tìm siêu phẳng tách biệt tối ưu có margin lớn nhất giữa hai lớp.

**Bài toán tối ưu (Soft Margin SVM):**

$$\min_{\mathbf{w}, b, \xi} \frac{1}{2}\|\mathbf{w}\|^2 + C\sum_{i=1}^{N}\xi_i$$

$$\text{subject to: } y_i(\mathbf{w}^T\mathbf{x}_i + b) \geq 1 - \xi_i, \quad \xi_i \geq 0$$

**Kernel RBF:**

$$K(\mathbf{x}_i, \mathbf{x}_j) = \exp\left(-\gamma\|\mathbf{x}_i - \mathbf{x}_j\|^2\right)$$

**Kết quả (SVM RBF, Proposed):** Accuracy = 73.57%, F1 = 71.59%, AUC = 79.11%

### 2.5. XGBoost

**Ý tưởng chính:** Gradient Boosting với các kỹ thuật tối ưu hóa (regularization, histogram-based splitting).

**Objective Function:**

$$\mathcal{L}(\phi) = \sum_{i=1}^{N} l(y_i, \hat{y}_i) + \sum_{k=1}^{K}\Omega(f_k)$$

Trong đó $\Omega(f) = \gamma T + \frac{1}{2}\lambda\sum_{j=1}^{T}w_j^2$ là regularization term.

**Kết quả (Proposed):** Accuracy = 73.91%, F1 = 72.49%, AUC = 80.55%

### 2.6. LightGBM

**Ý tưởng chính:** Gradient Boosting với Gradient-based One-Side Sampling (GOSS) và Exclusive Feature Bundling (EFB).

**Kết quả (Proposed):** Accuracy = 73.99%, F1 = **72.70%**, AUC = **80.53%**

**Nhận xét:** LightGBM đạt hiệu suất cao nhất trong các single models.

### 2.7. K-Nearest Neighbors (KNN)

**Ý tưởng chính:** Dự đoán dựa trên nhãn của k láng giềng gần nhất.

$$\hat{y} = \text{mode}(\{y_j : \mathbf{x}_j \in N_k(\mathbf{x})\})$$

**Khoảng cách Euclidean:**

$$d(\mathbf{x}_i, \mathbf{x}_j) = \sqrt{\sum_{d=1}^{D}(x_{id} - x_{jd})^2}$$

**Kết quả (Proposed):** Accuracy = 72.44%, F1 = 71.63%, AUC = 77.49%

### 2.8. Naive Bayes

**Ý tưởng chính:** Áp dụng định lý Bayes với giả định naive về sự độc lập có điều kiện.

$$P(y|\mathbf{x}) = \frac{P(y)\prod_{i=1}^{n}P(x_i|y)}{P(\mathbf{x})}$$

**Kết quả (Proposed):** Accuracy = 71.91%, F1 = 68.86%, AUC = 78.52%

### 2.9. Neural Network (MLP)

**Ý tưởng chính:** Mạng nơ-ron với các lớp fully connected và activation phi tuyến.

**Forward propagation:**

$$\mathbf{a}^{[l]} = \sigma(\mathbf{W}^{[l]}\mathbf{a}^{[l-1]} + \mathbf{b}^{[l]})$$

**Kết quả (Proposed):** Accuracy = 73.62%, F1 = 71.81%, AUC = 80.47%

---

## 3. PHƯƠNG PHÁP ĐỀ XUẤT (Methodology)

### 3.1. Mục tiêu

Xây dựng hệ thống dự đoán bệnh tim mạch với:
- **Feature Engineering nâng cao:** Tạo các features mới có ý nghĩa y khoa
- **Stacking Ensemble:** Kết hợp nhiều mô hình để đạt hiệu suất cao nhất

### 3.2. Các bước chính của phương pháp đề xuất

1. **Tiền xử lý dữ liệu:** Xử lý outliers, làm sạch dữ liệu
2. **Feature Engineering nâng cao:** Derived Features, Binning, K-Modes Clustering
3. **Huấn luyện Base Models:** Train 10 mô hình đa dạng với GridSearchCV
4. **Xây dựng Ensemble:** Tạo Voting và Stacking ensemble
5. **Đánh giá và so sánh với Baseline**

### 3.3. Workflow tổng quan

```mermaid
flowchart TB
    subgraph A[1. Tiền xử lý dữ liệu]
        A1[Dữ liệu thô 70k samples] --> A2[Xử lý outliers]
        A2 --> A3[68,647 samples]
    end
    
    subgraph B[2. Feature Engineering Nâng cao]
        B1[Derived Features]
        B2[Binning]
        B3[K-Modes Clustering]
    end
    
    subgraph C[3. Base Models với GridSearchCV]
        C1[Logistic Regression]
        C2[Random Forest]
        C3[XGBoost]
        C4[LightGBM]
        C5[KNN]
        C6[SVM]
        C7[Neural Network]
    end
    
    subgraph D[4. Ensemble Methods]
        D1[Hard Voting]
        D2[Soft Voting]
        D3[Bagging]
        D4[Stacking]
    end
    
    A3 --> B1 & B2 & B3
    B1 & B2 & B3 --> E[17 Features]
    E --> C1 & C2 & C3 & C4 & C5 & C6 & C7
    C1 & C2 & C3 & C4 & C5 --> D1 & D2 & D3 & D4
```

---

### 3.4. Bước 1: Tiền xử lý dữ liệu

**Mục tiêu:** Chuẩn bị dữ liệu sạch, loại bỏ outliers.

**Đầu vào:** `cardio_train.csv` - 70,000 samples, 12 features gốc

**Xử lý outliers:**
```
height: giữ trong khoảng [100, 220] cm
weight: giữ trong khoảng [30, 200] kg
ap_hi (huyết áp tâm thu): giữ trong khoảng [50, 250] mmHg
ap_lo (huyết áp tâm trương): giữ trong khoảng [30, 200] mmHg
Điều kiện: ap_lo ≤ ap_hi
```

**Đầu ra:** 68,647 samples (loại bỏ 1,353 outliers)

---

### 3.5. Bước 2: Feature Engineering Nâng cao

**Mục tiêu:** Tạo các features mới có ý nghĩa y khoa để cải thiện hiệu suất mô hình.

#### 3.5.1. Derived Features (Đặc trưng dẫn xuất)

**a) Age in Years:**
$$age\_in\_years = \frac{age}{365}$$

Chuyển đổi tuổi từ ngày sang năm để dễ hiểu và có ý nghĩa hơn.

**b) BMI (Body Mass Index):**
$$BMI = \frac{weight}{(height/100)^2}$$

BMI là chỉ số quan trọng đánh giá tình trạng cân nặng, liên quan trực tiếp đến nguy cơ tim mạch.

**c) MAP (Mean Arterial Pressure):**
$$MAP = \frac{2 \times ap_{lo} + ap_{hi}}{3}$$

MAP là huyết áp động mạch trung bình, phản ánh áp lực tưới máu cho các cơ quan. Đây là chỉ số y khoa quan trọng hơn so với việc xem riêng rẽ ap_hi và ap_lo.

#### 3.5.2. Binning (Phân nhóm)

**a) Age Binning - 7 nhóm:**

$$age\_bin = \begin{cases}
0 & \text{nếu } 29 < age \leq 35 \\
1 & \text{nếu } 35 < age \leq 40 \\
2 & \text{nếu } 40 < age \leq 45 \\
3 & \text{nếu } 45 < age \leq 50 \\
4 & \text{nếu } 50 < age \leq 55 \\
5 & \text{nếu } 55 < age \leq 60 \\
6 & \text{nếu } 60 < age \leq 65
\end{cases}$$

**b) BMI Classification - 6 nhóm (theo WHO):**

$$bmi\_class = \begin{cases}
0 & \text{nếu } BMI < 18.5 \text{ (Gầy)} \\
1 & \text{nếu } 18.5 \leq BMI < 25 \text{ (Bình thường)} \\
2 & \text{nếu } 25 \leq BMI < 30 \text{ (Thừa cân)} \\
3 & \text{nếu } 30 \leq BMI < 35 \text{ (Béo phì cấp I)} \\
4 & \text{nếu } 35 \leq BMI < 40 \text{ (Béo phì cấp II)} \\
5 & \text{nếu } BMI \geq 40 \text{ (Béo phì cấp III)}
\end{cases}$$

**c) MAP Classification - 6 nhóm theo mức huyết áp:**

$$map\_class = \begin{cases}
0 & \text{nếu } MAP < 70 \text{ (Hạ huyết áp)} \\
1 & \text{nếu } 70 \leq MAP < 80 \text{ (Bình thường thấp)} \\
2 & \text{nếu } 80 \leq MAP < 100 \text{ (Bình thường)} \\
3 & \text{nếu } 100 \leq MAP < 110 \text{ (Tiền cao huyết áp)} \\
4 & \text{nếu } 110 \leq MAP < 130 \text{ (Cao huyết áp cấp 1)} \\
5 & \text{nếu } MAP \geq 130 \text{ (Cao huyết áp cấp 2)}
\end{cases}$$

#### 3.5.3. K-Modes Clustering

**Ý tưởng:** Sử dụng thuật toán K-Modes để phân cụm dữ liệu categorical, tách riêng theo giới tính.

**Thuật toán K-Modes:**
K-Modes là phiên bản của K-Means cho dữ liệu categorical, sử dụng khoảng cách Hamming thay vì Euclidean.

$$d_{Hamming}(\mathbf{x}, \mathbf{y}) = \sum_{j=1}^{m} \mathbb{1}(x_j \neq y_j)$$

**Quy trình:**
1. Tách dữ liệu theo giới tính (Nam/Nữ)
2. Với mỗi nhóm, áp dụng K-Modes (k=2) trên các features categorical: cholesterol, gluc, smoke, alco, active
3. Tạo feature mới: `cluster` ∈ {0, 1}

```mermaid
flowchart LR
    A[Dữ liệu] --> B{Giới tính}
    B -->|Nam| C[K-Modes k=2]
    B -->|Nữ| D[K-Modes k=2]
    C --> E[cluster_male]
    D --> F[cluster_female]
    E & F --> G[cluster feature]
```

**Kết quả K-Modes:**
| Giới tính | Cluster 0 | Cluster 1 | Đặc điểm Cluster 1 |
|-----------|-----------|-----------|-------------------|
| Nam | 18,688 | 5,244 | Hút thuốc |
| Nữ | 8,870 | 35,845 | Vận động tích cực |

**Lý do sử dụng K-Modes:**
- Phát hiện các nhóm bệnh nhân có đặc điểm tương tự
- Tách theo giới tính vì các yếu tố nguy cơ khác nhau giữa nam và nữ
- Tạo feature mới giúp mô hình học được các pattern ẩn

---

### 3.6. Bước 3: Huấn luyện Base Models

**Mục tiêu:** Huấn luyện 10 mô hình đa dạng với siêu tham số tối ưu.

**Đầu vào:** 
- Train set: 48,052 samples × 17 features
- Validation set: 10,297 samples

**Cách tiếp cận: GridSearchCV với 5-Fold Cross-Validation**

$$CV_{score} = \frac{1}{K}\sum_{k=1}^{K} Score(f_k, D_{val}^{(k)})$$

---

### 3.7. Bước 4: Xây dựng Ensemble Models

#### a) Hard Voting

$$\hat{y} = \text{mode}(h_1(\mathbf{x}), h_2(\mathbf{x}), ..., h_M(\mathbf{x}))$$

#### b) Soft Voting

$$\hat{y} = \arg\max_c \sum_{m=1}^{M} P_m(y=c|\mathbf{x})$$

#### c) Stacking (Meta-Learning)

```mermaid
flowchart TB
    subgraph Level0[Level 0: Base Learners]
        BL1[Logistic Regression]
        BL2[Random Forest]
        BL3[XGBoost]
        BL4[LightGBM]
        BL5[KNN]
    end
    
    X[Input X] --> BL1 & BL2 & BL3 & BL4 & BL5
    
    BL1 & BL2 & BL3 & BL4 & BL5 --> Meta[Meta-Features]
    
    subgraph Level1[Level 1: Meta-Learner]
        ML[Logistic Regression]
    end
    
    Meta --> ML --> FP[Final Prediction]
```

**Công thức Stacking:**

$$\mathbf{z}_i = [h_1(\mathbf{x}_i), h_2(\mathbf{x}_i), ..., h_M(\mathbf{x}_i)]^T$$

$$\hat{y}_i = g(\mathbf{z}_i) = g([h_1(\mathbf{x}_i), ..., h_M(\mathbf{x}_i)])$$

---

### 3.8. Thuật toán tổng quát

```
Algorithm: CVD Prediction with Advanced Feature Engineering

Input: 
  - D_train: Training dataset {(x_i, y_i)}_{i=1}^N
  - D_test: Test dataset

Output:
  - Trained Stacking Ensemble model
  - Evaluation metrics

Procedure:

1. PREPROCESSING(D_train):
   a. Remove outliers based on medical thresholds
   b. Result: 68,647 samples from 70,000
   
2. FEATURE_ENGINEERING(D_train):
   a. Derived Features:
      - age_in_years = age / 365
      - bmi = weight / (height/100)²
      - map = (2 × ap_lo + ap_hi) / 3
   b. Binning:
      - age_bin = discretize(age_in_years, 7 bins)
      - bmi_class = classify_bmi(bmi, WHO_thresholds)
      - map_class = classify_map(map, BP_thresholds)
   c. K-Modes Clustering:
      - For gender in {male, female}:
        - cluster = KModes(k=2).fit_predict(categorical_features)
   Return: 17 features

3. TRAIN_BASE_MODELS(D_train):
   For each base model m in {LR, RF, XGBoost, LightGBM, KNN, SVM, MLP, DT, NB}:
      a. GridSearchCV with 5-fold CV
      b. h_m ← best_estimator
   Return H = {h_1, h_2, ..., h_M}

4. BUILD_STACKING(D_train, H):
   a. Train meta-learner on base model predictions
   Return Stacking_model

5. EVALUATE(Stacking_model, D_test):
   a. Compute metrics: Accuracy, F1, AUC
   b. Compare with Baseline
   Return all_metrics

Return Stacking_model, all_metrics
```

---

## 4. KẾT QUẢ THỰC NGHIỆM

### 4.1. Chuẩn bị tập dữ liệu

| Thuộc tính | Chi tiết |
|------------|----------|
| **Nguồn** | Kaggle - Cardiovascular Disease dataset |
| **Tổng samples ban đầu** | 70,000 |
| **Sau xử lý outliers** | 68,647 |
| **Số features gốc** | 12 |
| **Số features sau FE (Proposed)** | 17 |
| **Label** | cardio (0: không bệnh, 1: có bệnh) |
| **Tỷ lệ label** | 0: 49.4%, 1: 50.6% (cân bằng) |

**Chia dữ liệu:**
| Tập | Số lượng | Tỷ lệ |
|-----|----------|-------|
| Train | 48,052 | 70% |
| Validation | 10,297 | 15% |
| Test | 10,298 | 15% |

---

### 4.2. Experimental Setting

#### a) Hyperparameters

| Model | Best Parameters |
|-------|-----------------|
| Logistic Regression | C=0.01, solver='liblinear' |
| Random Forest | n_estimators=200, max_depth=20, min_samples_split=5 |
| XGBoost | n_estimators=200, max_depth=3, learning_rate=0.1 |
| LightGBM | n_estimators=100, max_depth=7, learning_rate=0.1 |
| KNN | n_neighbors=11, weights='uniform' |
| SVM RBF | C=10, gamma='auto' |

#### b) Baseline vs Proposed

| Phương pháp | Số features | Feature Engineering |
|-------------|-------------|---------------------|
| Baseline | 15 | BMI, bp_ratio, bp_class, bmi_class (4 classes) |
| **Proposed** | **17** | BMI, MAP, age_bin, bmi_class (6 classes), map_class, cluster |

---

### 4.3. Đánh giá kết quả

#### a) So sánh Single Models: Baseline vs Proposed

| Model | Baseline F1 | Proposed F1 | **Cải thiện** |
|-------|-------------|-------------|---------------|
| LightGBM | 0.7156 | **0.7270** | **+1.14%** |
| Random Forest | 0.7149 | **0.7259** | **+1.10%** |
| XGBoost | 0.7166 | **0.7249** | **+0.83%** |
| Neural Network | 0.7128 | **0.7181** | **+0.53%** |
| KNN | 0.7009 | **0.7163** | **+1.54%** |
| SVM RBF | 0.7040 | **0.7159** | **+1.19%** |
| Logistic Regression | 0.7032 | **0.7138** | **+1.06%** |
| Decision Tree | 0.7017 | **0.7078** | **+0.61%** |
| SVM Linear | 0.6926 | **0.6946** | **+0.20%** |
| Naive Bayes | 0.6751 | **0.6886** | **+1.35%** |

**Nhận xét:**
- **Tất cả 10 models đều cải thiện** với Feature Engineering mới
- KNN cải thiện nhiều nhất (+1.54%), do các binning features giúp khoảng cách có ý nghĩa hơn
- LightGBM vẫn đạt hiệu suất cao nhất (F1 = 72.70%)

#### b) So sánh Ensemble Models: Baseline vs Proposed

| Model | Baseline F1 | Proposed F1 | **Cải thiện** |
|-------|-------------|-------------|---------------|
| **Stacking** | 0.7164 | **0.7283** | **+1.19%** |
| Hard Voting | 0.7153 | **0.7266** | **+1.13%** |
| Bagging | 0.7136 | **0.7265** | **+1.29%** |
| Soft Voting | 0.7014 | **0.7123** | **+1.09%** |

**Nhận xét:**
- **Stacking đạt F1 cao nhất = 72.83%**
- Tất cả ensemble methods đều cải thiện hơn 1%
- Phương pháp đề xuất vượt trội rõ rệt so với baseline

#### c) Kết quả chi tiết trên Validation Set (Proposed)

| Model | Accuracy | Precision | Recall | F1 | AUC |
|-------|----------|-----------|--------|-----|-----|
| **Stacking** | **0.7416** | 0.7589 | 0.7000 | **0.7283** | **0.8059** |
| Hard Voting | 0.7405 | 0.7589 | 0.6969 | 0.7266 | - |
| LightGBM | 0.7399 | 0.7563 | 0.6998 | 0.7270 | 0.8053 |
| Random Forest | 0.7394 | 0.7569 | 0.6973 | 0.7259 | 0.8043 |
| XGBoost | 0.7391 | 0.7578 | 0.6947 | 0.7249 | 0.8055 |

#### d) Kết quả trên Test Set (Proposed)

| Model | Accuracy | Precision | Recall | F1 | AUC |
|-------|----------|-----------|--------|-----|-----|
| XGBoost | 0.7309 | 0.7515 | 0.6815 | 0.7148 | 0.7994 |
| LightGBM | 0.7316 | 0.7554 | 0.6765 | 0.7138 | 0.7976 |
| Hard Voting | 0.7316 | 0.7561 | 0.6754 | 0.7135 | - |
| Neural Network | 0.7306 | 0.7532 | 0.6775 | 0.7134 | 0.7982 |
| Stacking | 0.7307 | 0.7563 | 0.6724 | 0.7119 | 0.7996 |

**Nhận xét:**
- Kết quả trên test set ổn định, không có dấu hiệu overfitting
- Stacking vẫn có AUC cao nhất (0.7996)

---

### 4.4. Phân tích đóng góp của Feature Engineering

| Feature Engineering | Đóng góp |
|--------------------|----------|
| **MAP (Mean Arterial Pressure)** | Chỉ số y khoa quan trọng, cải thiện hiểu về huyết áp |
| **Age Binning (7 groups)** | Giúp mô hình bắt được các ngưỡng tuổi nguy cơ |
| **BMI Class (6 groups WHO)** | Phân loại chuẩn theo WHO, ý nghĩa y khoa rõ ràng |
| **MAP Class (6 levels)** | Phân loại mức huyết áp theo chuẩn y khoa |
| **K-Modes Cluster** | Phát hiện nhóm bệnh nhân tương tự, đặc biệt theo giới tính |

---

## 5. KẾT LUẬN

### 5.1. Những gì báo cáo đã làm được

1. **Xây dựng pipeline Feature Engineering nâng cao:**
   - Derived Features: age_in_years, BMI, MAP
   - Binning: age_bin (7), bmi_class (6 WHO), map_class (6)
   - K-Modes Clustering theo giới tính

2. **Đề xuất mô hình Stacking Ensemble:**
   - Đạt F1 = **72.83%** trên validation set
   - Cải thiện **+1.17%** so với baseline
   - Vượt trội ở hầu hết các metrics

3. **So sánh chi tiết với baseline:**
   - Tất cả 10 single models đều cải thiện
   - Tất cả 4 ensemble methods đều cải thiện

### 5.2. Ưu điểm

- **Feature Engineering có ý nghĩa y khoa:** MAP, BMI classification theo WHO, age binning
- **Kết hợp đa dạng:** Linear + Tree-based + Instance-based + Clustering
- **Cải thiện ổn định:** Tất cả models đều tốt hơn với features mới
- **Không overfitting:** Kết quả validation và test tương đồng

### 5.3. Nhược điểm

- **SVM chậm:** Train SVM trên full data mất ~47 phút mỗi kernel
- **K-Modes cần tách giới tính:** Tăng complexity của pipeline
- **Số features tăng:** Từ 15 lên 17, tăng nhẹ chi phí tính toán

### 5.4. Hướng phát triển trong tương lai

1. **Deep Learning:** Sử dụng TabNet hoặc FT-Transformer cho tabular data
2. **AutoML:** Tự động tìm kiếm Feature Engineering và hyperparameters
3. **Interpretability:** Thêm SHAP values để giải thích dự đoán
4. **Real-time Deployment:** Triển khai mô hình trong môi trường thực tế

---

## TÀI LIỆU THAM KHẢO

[1] James, G., Witten, D., Hastie, T., & Tibshirani, R. (2013). *An Introduction to Statistical Learning*. Springer.

[2] Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5-32.

[3] Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *Proceedings of KDD*.

[4] Ke, G., et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *NIPS*.

[5] Wolpert, D. H. (1992). Stacked generalization. *Neural Networks*, 5(2), 241-259.

[6] Huang, Z. (1998). Extensions to the K-Means Algorithm for Clustering Large Data Sets with Categorical Values. *Data Mining and Knowledge Discovery*.

[7] World Health Organization. (2000). Obesity: Preventing and Managing the Global Epidemic.

[8] Cardiovascular Disease dataset. Kaggle. https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset

[9] Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*.

---

*Báo cáo được hoàn thành bởi: [Tên sinh viên]*

*Ngày hoàn thành: 28/12/2024*
