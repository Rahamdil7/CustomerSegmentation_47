# 🛒 Customer Segmentation Using K-Means Clustering

> **CST 362 — Programming in Python** | MEA Engineering College Perinthalmanna  
> Department of Computer Science and Engineering

---

## 📌 Problem Statement

Businesses struggle to serve all customers uniformly. This project builds an **unsupervised machine learning** pipeline that automatically groups customers into meaningful segments based on their **sex, age, annual income, and spending score**, enabling targeted marketing, personalised offers, and smarter resource allocation.

---

## 🎯 Objectives

- Apply K-Means clustering to segment customers into distinct behavioural groups.
- Use the **Elbow Method** to determine the optimal number of clusters automatically.
- Visualise the clusters using multiple chart types for business interpretation.
- Generate a descriptive label for each segment (e.g., "High-Value Spenders").

---

## 🛠️ Tools & Technologies

| Layer | Technology |
|---|---|
| Language | Python 3.x |
| Data Handling | Pandas, NumPy |
| ML Algorithm | Scikit-learn (KMeans, StandardScaler) |
| Visualisation | Matplotlib, Seaborn |
| Environment | Virtual environment (venv) |

---

## 📁 Project Structure

```
rahamdilpro/
├── data/
│   ├── generate_dataset.py     # Synthetic dataset generator
│   └── mall_customers.csv      # Auto-generated on first run
├── src/
│   ├── __init__.py
│   ├── preprocess.py           # Feature encoding & StandardScaler
│   ├── clustering.py           # Elbow Method + KMeans fitting
│   └── visualize.py            # All chart generation (5 plots)
├── outputs/                    # Saved PNG charts (auto-created)
├── main.py                     # End-to-end pipeline entry point
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation & Setup

```bash
# 1. Clone / navigate to project
cd rahamdilpro

# 2. Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

---

## ▶️ How to Run

```bash
python main.py
```

The pipeline will:
1. Auto-generate `data/mall_customers.csv` (200 customers) if not present.
2. Preprocess and standardise the data.
3. Find the optimal K using the Elbow Method.
4. Fit KMeans and assign cluster labels.
5. Save 5 plots to `outputs/`.
6. Print a cluster summary table in the terminal.

---

## 📊 Output Charts

| File | Description |
|---|---|
| `outputs/elbow_curve.png` | WCSS vs k — shows the optimal cluster count |
| `outputs/clusters_income_spending.png` | Annual income vs spending score by cluster |
| `outputs/clusters_age_spending.png` | Age vs spending score by cluster |
| `outputs/pairplot.png` | All 4 features compared pairwise |
| `outputs/cluster_sizes.png` | Bar chart of customer count per cluster |

---

## 🧩 Methodology

1. **Data Generation** — 200 synthetic customers with realistic distributions.
2. **Encoding** — Gender mapped to binary (Male=0, Female=1).
3. **Standardisation** — `StandardScaler` ensures all features contribute equally (K-Means uses Euclidean distance).
4. **Elbow Method** — WCSS computed for k=1..10; the "elbow" point selected via second-difference analysis.
5. **KMeans (k-means++ init)** — Clusters fitted; silhouette score computed for quality validation.
6. **Visualisation** — Five chart types generated for business and academic interpretation.

---

## 📈 Sample Cluster Segments

| Segment | Characteristics |
|---|---|
| 💎 High-Value Spenders | High income + high spending score |
| 🛍️ Impulsive Shoppers | Low income + high spending score |
| 💰 Careful High Earners | High income + low spending score |
| 📉 Low-Activity Customers | Low income + low spending score |
| 📊 Moderate Spenders | Average income and spending |

---

## 🏁 Conclusion

The K-Means algorithm successfully segmented customers into meaningful behavioural groups. The Elbow Method provided an objective, automatic way to select the number of clusters, and the Silhouette Score confirmed cluster quality. These insights can directly inform targeted marketing campaigns, loyalty programmes, and product recommendations.

---

## 📚 References

- Scikit-learn documentation: https://scikit-learn.org
- Pandas documentation: https://pandas.pydata.org
- Matplotlib documentation: https://matplotlib.org
- Mall Customers Dataset concept: Kaggle — Mall Customer Segmentation Data
# CustomerSegmentation_47
# CustomerSegmentation_47
# CustomerSegmentation_47
# CustomerSegmentation_47
# CustomerSegmentation_47
