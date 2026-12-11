# Metaheuristic-Optimized and Explainable Machine Learning for Same-Day AQI Classification and Next-Day AQI Category Forecasting

Course project for **Selected Topics in AI**. It combines machine learning, metaheuristic hyperparameter tuning (from our earlier Computational Intelligence project), explainable AI and MLOps.

**Team:** Jana · _[Team member 2]_ · _[Team member 3]_

## Overview

We predict the Indian CPCB air-quality category (`AQI_Bucket`, 6 classes: Good, Satisfactory, Moderate, Poor, Very Poor, Severe) from daily pollutant concentrations, in two tasks:

| Task | Goal | Split |
|---|---|---|
| **A. Same-day** | Classify today's AQI category from today's pollutants | Stratified 60 / 20 / 20 |
| **B. Next-day** | Forecast tomorrow's AQI category from today's pollutants and today's AQI | Chronological 60 / 20 / 20 (no look-ahead) |

- **Models:** ANN (Keras / TensorFlow), SVM, XGBoost, LightGBM
- **Hyperparameter tuning:** PSO, ACO, GWO and the hybrids ACO-PSO and PSO-GWO, each warm-started from the default configuration
- **Selection:** validation macro ROC-AUC (one-vs-rest), then balanced accuracy. No cross-validation (course rule); the test set is used once, for the selected models.
- **Explainability:** SHAP (global and per class) and LIME (local), with a SHAP-LIME agreement check
- **MLOps:** every run tracked in MLflow; champions registered in the MLflow Model Registry with aliases

## Dataset

[Air Quality Data in India (2015-2020)](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india) by Vopani (Rohan Rao), Kaggle, file `city_day.csv`.

- 29,531 daily rows from 26 cities (2015-01-01 to 2020-07-01), of which 24,850 have an `AQI_Bucket` label
- 11 pollutant features: PM2.5, PM10, NO, NO2, NOx, NH3, CO, SO2, O3, Benzene, Toluene
- The numeric `AQI` column is **dropped** as a feature for Task A, because `AQI_Bucket` is derived directly from it (100% match with the CPCB bands). Xylene is dropped (62% missing).
- Preprocessing (fit on training data only): median imputation, `log1p`, `StandardScaler`
- Task B adds today's AQI as a feature and is compared with a **persistence baseline** (tomorrow = today)

The dataset is not included in this repository. Cell 1 downloads it from Kaggle with `kagglehub` if it is not already in the Drive folder.

## Results (held-out test set)

| Task | Champion | Macro ROC-AUC | Balanced accuracy | Accuracy |
|---|---|---|---|---|
| A. Same-day | **LightGBM + PSO** | 0.9692 | 0.7627 | 0.8078 |
| B. Next-day | **XGBoost + ACO-PSO** | 0.9630 | 0.7503 | 0.7980 |

For Task B the persistence baseline reaches a test balanced accuracy of 0.691, so the champion improves on it by about 6 points.

**Additional experiments (negative results, reported in the paper):**
1. **Class imbalance** (none / class weights / SMOTE): balancing raises balanced accuracy but not ROC-AUC or macro F1; it acts as a decision-threshold shift. The main pipeline uses no resampling.
2. **Label reconstruction** of missing `AQI_Bucket` values with a LightGBM regressor mapped to CPCB bands: only 895 of 4,681 unlabelled rows could be rebuilt, and retraining with them did not improve either task.

## Repository structure

```
.
├── README.md
├── requirements.txt
├── STAI_air_quality.ipynb        # main notebook, with outputs
├── figures/                      # EDA, confusion matrices, SHAP and LIME plots, pipeline diagram
├── results/                      # CSV exports (model comparison, SHAP importance, extra experiments)
├── mlflow/
│   ├── screenshots/              # MLflow UI: experiment runs, metric comparison, Model Registry
│   ├── mlflow_runs.csv           # export of all runs (params + metrics)
│   └── mlflow.db                 # optional: MLflow tracking database
└── paper/                        # final paper (PDF)
```

## How to run (Google Colab)

1. Open `STAI_air_quality.ipynb` in Google Colab (a GPU runtime is optional).
2. The notebook mounts Google Drive and uses the folder **`MyDrive/Air Quality`** for the data, the MLflow database and saved outputs. Cell 1 creates it and downloads `city_day.csv` if missing.
3. Run the cells in this order:

   | Step | Cells |
   |---|---|
   | Setup, EDA, splits, helpers | 1, 2, 3, 4 |
   | Baselines | 5 v2 |
   | Optimisers (PSO, ACO, GWO, ACO-PSO, PSO-GWO) | 6 v3 |
   | Tuning runs | 7b, 8b, 9b, 9c |
   | Model selection and test evaluation | 10b |
   | Model Registry | 11b |
   | SHAP, LIME | 12, 13 |
   | Conclusions | 14b |
   | Additional experiments | 15a, 15 to 21 |

   > Do **not** rerun the superseded Cells 6, 7 and 10. They are kept for the record only.

   Tuning runs that already exist in MLflow are skipped, so the notebook can be resumed after a Colab restart.

**Running locally:** install the packages with `pip install -r requirements.txt` and replace the Google Drive cell with a local path.

## MLflow

All runs are logged to the experiment **`air-quality-aqi-bucket`**, with the tracking URI `sqlite:///{PROJECT_DIR}/mlflow.db`. Additional experiments are logged to separate experiments so they do not affect model selection.

**Model Registry**

| Registered model | Alias | Model |
|---|---|---|
| `aqi-bucket-same-day` | `@champion` | v2, LightGBM + PSO |
| `aqi-bucket-same-day` | `@previous_champion` | v1, XGBoost + PSO |
| `aqi-bucket-next-day` | `@champion` | XGBoost + ACO-PSO |

Load a champion:

```python
import mlflow
model = mlflow.sklearn.load_model("models:/aqi-bucket-next-day@champion")
```

**View the MLflow UI on your own computer**

1. Download `mlflow.db` (and the `mlartifacts/` folder, for model files and plots) from the Drive folder.
2. In the same folder, run:
   ```bash
   pip install mlflow
   mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
   ```
3. Open http://127.0.0.1:5000

Runs, parameters, metrics and the Model Registry are all visible from `mlflow.db` alone. Artifact links point to the original Colab path, so artifacts only open inside Colab or after the paths are adjusted. Screenshots of the UI are in `mlflow/screenshots/`.

## Requirements

Python 3.10+ with: `numpy`, `pandas`, `scikit-learn`, `scipy`, `tensorflow`, `xgboost`, `lightgbm`, `imbalanced-learn`, `shap`, `lime`, `mlflow`, `matplotlib`, `seaborn`, `kagglehub`. See `requirements.txt`.

## Citation

If you use the data, please cite the dataset:

> Vopani (R. Rao), "Air Quality Data in India (2015-2020)," Kaggle, 2020. [Online]. Available: https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india

## Acknowledgements

Course: Selected Topics in AI. This project builds on our Computational Intelligence project (PSO, ACO and hybrid ACO-PSO tuning).
