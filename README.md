# Formula 1 Podium Prediction

For every driver who starts a Formula 1 race, predict whether they finish on the podium (top 3), using only information known **after qualifying and before the race starts**.

The full analysis is in [`F1_Podium_Prediction.ipynb`](F1_Podium_Prediction.ipynb):

1. Setup and loading the raw tables
2. Audit of the raw data (before cleaning)
3. Cleaning
4. EDA after cleaning (before vs after)
5. Data-engineering questions Q1–Q3
6. Feature engineering (leakage-safe)
7. Train / validation / test split
8. Preprocessing and preprocessing experiments (E1–E4)
9. Models — grid rule, logistic regression, random forest, gradient boosting, shallow neural network
10. Feature-group ablation
11. Explainability — permutation importance, SHAP, LIME
12. Inference functions
13. Summary and limitations

## Data

The notebook uses the 14 CSV files of the Kaggle *Formula 1 World Championship* dataset (`circuits.csv`, `races.csv`, `results.csv`, …). The data is not included in this repo.

- **On Kaggle:** attach the dataset and Run All — it's found automatically under `/kaggle/input/`.
- **Locally:** put the 14 CSVs in a `data/` folder next to the notebook.

## Running locally

```bash
pip install -r requirements.txt
jupyter notebook F1_Podium_Prediction.ipynb
```

Figures and other outputs are written to `outputs/` (or `/kaggle/working` on Kaggle).
