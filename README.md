# Credit Card Fraud Detection — Exploratory Data Analysis

Exploring patterns in a real, anonymized credit card transaction dataset to understand
what separates fraudulent transactions from legitimate ones — and why fraud detection
is a genuinely hard machine learning problem.

## Why I chose this dataset

Fraud detection is one of the most common real-world applications of data science, and
this dataset is the standard benchmark used in both academic papers and industry tutorials
for imbalanced classification. I wanted to practice EDA on a dataset where the central
challenge isn't messy data — it's an extreme class imbalance that makes naive analysis
misleading if you're not careful.

## Dataset

- **Source:** [Credit Card Fraud Detection (Kaggle, mlg-ulb)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- 284,807 transactions made by European cardholders over two days in September 2013
- Only 492 are fraudulent (~0.17% of all transactions)
- Features `V1`–`V28` are PCA-transformed and anonymized for confidentiality
- `Time` (seconds since first transaction) and `Amount` are the only non-PCA features
- `Class`: 0 = legitimate, 1 = fraud

**Note:** The CSV (~150MB) is not included in this repo due to size. Download it from
the Kaggle link above and place it at `data/creditcard.csv` before running the notebook.

## Project structure

```
credit-card-fraud-eda/
├── README.md
├── requirements.txt
├── data/                  # creditcard.csv goes here (not committed — see above)
├── notebooks/
│   └── eda.ipynb          # main analysis
└── images/                # saved plots, referenced below
```

## How to run

```bash
git clone <your-repo-url>
cd credit-card-fraud-eda
pip install -r requirements.txt
# Download creditcard.csv from Kaggle and place it in data/
jupyter notebook notebooks/eda.ipynb
```

## Approach

1. Data cleaning — check for nulls, duplicates, data types
2. Class imbalance analysis — quantify and visualize how rare fraud actually is
3. Transaction amount — compare distributions between fraud and legitimate cases
4. Time patterns — check if fraud clusters at certain hours of the day
5. Feature correlation — identify which anonymized features (V1–V28) most strongly relate to fraud
6. *(Stretch)* Baseline logistic regression to show why accuracy alone is a misleading metric here

## Key Findings

*(To be filled in after running the notebook — see Section 9 of `eda.ipynb`)*

- Finding 1
- Finding 2
- Finding 3

## Sample visualizations

*(Plots are saved to `images/` when you run the notebook — embed a couple here, e.g.)*

```markdown
![Class Imbalance](images/class_imbalance.png)
![Top Correlated Features](images/top_correlated_features.png)
```

## Tools used

`pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn` (for the optional stretch model)

## Acknowledgements

Dataset by the Machine Learning Group at Université Libre de Bruxelles (ULB), in
collaboration with Worldline, originally published in:
Dal Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015). *Calibrating
Probability with Undersampling for Unbalanced Classification.* IEEE SSCI.
