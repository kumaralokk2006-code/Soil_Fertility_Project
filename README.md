# Intelligent Soil Quality Assessment & Fertility Prediction

An end-to-end **Classical Machine Learning** system built on the **LUCAS 2018 TopSoil** dataset (18,984 samples) for unsupervised soil quality clustering (PCA + K-Means), supervised soil fertility classification (9 classical/ensemble models + hyperparameter tuning), syllabus-compliant explainability, and live deployment via FastAPI.

## Academic Constraints Followed
- **Classical ML Only:** No deep learning (TensorFlow, PyTorch, Keras, MLPs, CNNs, TabNet).
- **Syllabus-Compliant XAI:** Standard Scikit-learn / tree-based interpretability (`feature_importances_`, `plot_tree`, `coef_`, PCA explained variance). No `shap`, `lime`, `eli5`, or AutoML tools.
- **Zero Data Leakage:** Stratified 80/20 split performed before fitting median/mode imputers, IQR winsorization bounds, `StandardScaler`, and `SMOTE`.

## Project Structure
```text
Soil_fertility_project/
├── Data Labels - Relative for Soil Fertility.csv
├── OriginalSoilDataset.csv
├── notebooks/
│   └── soil_fertility_ml.ipynb      # Executed notebook with EDA, plots & observations
├── src/
│   ├── preprocess.py                # Merge, cleaning, IQR capping, encoding, scaling, SMOTE
│   ├── unsupervised.py              # PCA (2D) & K-Means (k=2..7) soil quality clustering
│   └── train.py                     # 9-model benchmark, RandomizedSearchCV, XAI & export
├── models/                          # Saved .joblib artifacts & feature_names.json
├── reports/
│   ├── model_comparison.csv         # Full evaluation metrics table
│   └── figures/                     # EDA, PCA, Elbow/Silhouette, CM, Importances, Tree PNGs
├── app/
│   ├── main.py                      # FastAPI backend (/ , /schema , /predict)
│   └── static/
│       └── index.html               # Interactive single-page web UI
├── requirements.txt
└── README.md
```

## Setup & Usage

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 2. Run Training Pipeline
```powershell
python src/train.py
```
This regenerates all plots in `reports/figures/`, saves `reports/model_comparison.csv`, and exports all `.joblib` artifacts to `models/`.

### 3. Launch Interactive FastAPI Demo
```powershell
uvicorn app.main:app --reload
```
Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser to test soil predictions, class probabilities, unsupervised K-Means quality tiers, and top-3 contributing soil parameters.

## Key Results Summary
- **Unsupervised (PCA + K-Means, k=3):** 2D PCA captures 40.5% variance (`PC1=25.9%`, `PC2=14.6%`); K-Means separates samples into **Low**, **Moderate**, and **High Soil Quality** tiers aligned with pH, CaCO3, K, and EC.
- **Supervised Best Model (Tuned LightGBM):** 100.0% test accuracy, `1.0000` Macro F1-Score, `0.0000` Log Loss, and `1.0000` Multiclass ROC-AUC on the 3,797-sample held-out test set.
- **Explainability:** Shallow Decision Tree (`max_depth=3`) reveals `pH_CaCl2 <= 5.05` (Low) and `pH_CaCl2 <= 6.95` (Moderate) thresholds, while Tuned LightGBM distributes feature importance across `pH_CaCl2` (45.6%), `pH_H2O` (16.0%), `EC` (13.3%), `OC` (9.1%), `P` (6.4%), `K` (4.0%), and `Elev` (3.9%).
