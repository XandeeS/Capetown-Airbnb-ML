# Cape Town Airbnb Listings — Analysis & Machine Learning

Machine Learning project focused on predicting the success of Airbnb listings in Cape Town (26,877 records) and segmenting accommodation profiles using unsupervised learning techniques.

**Authors:** Alexandre Sousa and Joseph Vickers

---

## Project Structure

```text
├── raw/                        # Place ct.csv here (not included, see "How to Run")
├── notebooks/
│   └── main.ipynb              # Preprocessing, supervised modeling, PCA, and K-Means
├── docs/
│   └── Relatorio_AA.docx       # Technical project report (in Portuguese)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Methodology and Main Results

- **Preprocessing:** Missing value handling (grouped imputation by `bedrooms`), one-hot encoding of `room_type`, and scaling with `MinMaxScaler`. A listing counts as successful (`target = 1`) when `review_scores_rating` is at or above the third quartile and `number_of_reviews` is at or above the median. `SMOTE` was applied only to the training set to avoid data leakage.
- **Supervised models (classification):** Comparison between Logistic Regression, KNN, Nearest Centroid, and Decision Tree. **Decision Tree** achieved the best overall balance (F1-score: 0.102, accuracy: 0.739), while **Nearest Centroid** (recall: 0.898) and **Logistic Regression** (recall: 0.753) found more of the successful listings at the expense of more false positives.
- **PCA and clustering (K-Means):** Reduction to 6 principal components (~81% of explained variance) and clustering with k = 2 (silhouette score ≈ 0.87), separating **conventional accommodation** (>98% of listings: entire apartments and private rooms) from **atypical accommodation** (hotel and shared rooms).

## Limitations

- Successful listings are a small minority of the data, and the low F1-score shows that none of the models predicts them reliably yet.
- The two clusters are very uneven, so the high silhouette score mostly reflects a small group of unusual listings.

---

## How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/XandeeS/Capetown-Airbnb-ML.git
   cd Capetown-Airbnb-ML
   ```

2. Place the dataset file `ct.csv` inside the `raw/` folder. It is not included in the repository because of its size (about 59 MB).

3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Open the notebook:
   ```bash
   jupyter notebook notebooks/main.ipynb
   ```
