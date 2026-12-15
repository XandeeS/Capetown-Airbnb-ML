# Cape Town Airbnb Listings — Analysis & Machine Learning

Machine Learning project focused on predicting the success of Airbnb listings in Cape Town (26,877 records) and segmenting accommodation profiles using unsupervised learning techniques.

---

## Project Structure

```text
├── raw/
│   └── ct.csv                  # Raw Airbnb listings dataset (Cape Town)
├── notebooks/
│   └── main.ipynb              # Preprocessing, supervised modeling, PCA, and K-Means
├── docs/
│   └── Relatorio_AA.docx       # Technical project report (Parts 1 and 2)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Methodology and Main Results

- **Preprocessing:** Missing value handling (grouped imputation by `bedrooms`), *One-Hot Encoding* on `room_type`, target variable threshold calculation (`target = 1` for `review_scores_rating` $\ge Q_3$ and `number_of_reviews` $\ge Q_2$), scaling with `MinMaxScaler`, and balancing with `SMOTE` only on the training set to avoid *data leakage*.
- **Supervised Models (Classification):** Comparison between Logistic Regression, KNN, Nearest Centroid, and Decision Tree. Due to class imbalance in the test set, **Decision Tree** achieved the best overall balance (**F1-Score: 0.102**, Accuracy: 0.739), while **Nearest Centroid** (recall: 0.898) and **Logistic Regression** (recall: 0.753) identified more positive cases at the expense of more false positives.
- **PCA and Clustering (K-Means):** Reduction to 6 principal components (~81% of explained variance) and clustering with $k = 2$ (Silhouette Score $\approx 0.87$), separating **Conventional Accommodation** (>98% of listings: entire apartments and private rooms) from **Atypical Accommodation** (hotel and shared rooms).

---

## How to Run

1. Clone the repository:
   ```bash
   git clone [https://github.com/XandeeS/Capetown-Airbnb-ML.git](https://github.com/XandeeS/Capetown-Airbnb-ML.git)
   cd Capetown-Airbnb-ML
   ```

2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Open the notebook:
   ```bash
   jupyter notebook notebooks/main.ipynb
   ```
