# Predictive Maintenance and Workflow Analytics for CNC Milling Machines

Final Year Project — Siti Radhiah binti Baharom, Universiti Teknologi PETRONAS.

Machine learning models that predict CNC milling machine failures before they happen, so maintenance can be scheduled instead of waiting for breakdowns. Trained and compared on the AI4I 2020 dataset and two synthetic CNC datasets, with a Streamlit dashboard for results and predictions.

## Contents
| Path | Description |
|---|---|
| `00_EDA.ipynb` | Data checks and exploratory analysis (all datasets) |
| `01_AI4I_models.ipynb` | Split, tune, validate and test on AI4I 2020 |
| `02_SyntheticA_models.ipynb` | Same steps on Synthetic CNC A |
| `03_SyntheticB_models.ipynb` | Same steps on Synthetic CNC B |
| `04_Comparison.ipynb` | Compares results; writes `results/all_test_results.csv` |
| `pipeline.py` | Shared preprocessing, training and evaluation code |
| `app.py` | Streamlit dashboard |
| `data/` | AI4I 2020 and synthetic CNC datasets |
| `models/` | Trained models (Logistic Regression, SVM, Random Forest, Gradient Boosting), scalers, thresholds |
| `figures/`, `results/` | Plots and evaluation results |

## Setup
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Run the notebooks in order (00 → 04), keeping `pipeline.py` and `data/` in the same folder.

## Dashboard
```bash
streamlit run app.py
```
