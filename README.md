# Home Credit Default Risk

Leak-free binary classification of loan payment difficulty (Data Science, Fall 2026).

## Setup (Python 3.12 or newer)
    python -m venv .venv
    .venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
    pip install -r requirements.txt

## Data
Download the files from Google Classroom and place them in `data/`:
`application_train.csv` (307511 x 122), `application_test.csv` (48744 x 121), `HomeCredit_columns_description.csv`.
The folder is git-ignored; never commit it.

## Notebooks (one per phase, run in order)
| Notebook | Phase |
|---|---|
| `01_data_cleaning` | 1: audit, cleaning, leak-free stratified split |
| `02_eda` | 2: EDA and statistical tests |
| `03_feature_engineering` | 3: features, encoding pipeline, imbalance |
| `04_modeling` | 4: OLS diagnostic, logistic (vanilla, L2, L1), tree, forest, boosting |
| `05_evaluation` | 5: leaderboard, thresholds, odds ratios, error analysis |

Run them with Jupyter (`python -m notebook`) or all at once with `python run_all.py`
(about 30 minutes or more). The last command builds `reports/Final_Report.pdf` (Phase 6).

## Dashboard
It accepts a project notebook (.ipynb) and displays it, together with the saved tables and figures of the matching phase, plus the model leaderboard.

- Streamlit: `python -m streamlit run dashboard/app.py`, then upload a notebook in the sidebar (the five project notebooks can also be picked from a list).
- No install: open `dashboard/dashboard.html` in a browser and choose a notebook file. Rebuild it with `python dashboard/build_html.py`.

## Cleaned datasets
`cleaned_data/` holds `train_clean.csv.gz`, `valid_clean.csv.gz` and `test_clean.csv.gz`, produced by notebook 01 (row-level fixes and the stratified 70/15/15 split). Imputation, encoding and scaling are fitted inside the model pipelines on training folds only, so they are not applied to these files. `predictions_application_test.csv` holds the winning model's predictions for `application_test.csv`.

## Layout
`notebooks/` analysis by phase, `src/` pipeline code, `reports/` tables, figures and the PDF, `dashboard/`, `cleaned_data/`.

## Leaderboard
| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|
| Gradient Boosting (lr=0.1, 100 iters, balanced) | 0.7628 ± 0.0062 | 0.7677 | 0.2523 |
| L2 Logistic Regression (C=0.01, balanced) | 0.7509 ± 0.0066 | 0.7537 | 0.2319 |
| Logistic Regression (unpenalised, balanced) | 0.7509 ± 0.0066 | 0.7537 | 0.2315 |
| L1 Logistic Regression (C=0.01, balanced) | 0.7508 ± 0.0063 | 0.7536 | 0.2319 |
| Random Forest (100 trees, depth=14, balanced) | 0.7467 ± 0.0061 | 0.7514 | 0.2286 |
| Decision Tree (depth=6, balanced) | 0.7254 ± 0.0058 | 0.7305 | 0.2019 |
