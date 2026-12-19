# Medical Data Lab & Disease Prediction Platform

A FastAPI-based, dataset-independent **Data Analysis & Machine Learning** and **Clinical Disease Prediction** web application. The **Generic Data Lab** (Phases 0–6), **Tabular Disease Prediction** (Phase 7: CKD & Diabetes), **Chest X-Ray Pneumonia Classification with Grad-CAM** (Phase 8), and **Downloadable Disease Prediction PDF Reports** are implemented and verified.

> **Project Status:** Phases 0–8 and Disease PDF Reports are complete (`105 passed, 0 failed, 0 skipped` in the latest pytest suite). Chatbot/Voice assistants (Phase 9) and Data Lab automatic data quality / feature-engineering bonus utilities (Phase 10) remain **planned extensions**.

---

## Main Objectives

- Provide a dynamic, dataset-independent web workbench where any tabular CSV or Excel dataset can be analyzed and modeled without hardcoded column names or schema assumptions.
- Enforce sound machine learning practices: train/test splitting before fitting transformers, `imblearn.pipeline.Pipeline` resampling on training folds only, and complete pipeline persistence.
- Deliver reproducible exports (cleaned data, analysis tables, evaluation metrics, charts, and self-contained HTML reports).

---

## Implemented Features (Phases 0–8 + Disease PDF Reports)

1. **Authentication & Security (`app/api/auth.py`, `app/core/security.py`)**
   - Login/logout flow backed by bcrypt-hashed credentials from `.env` and `httpOnly`, `SameSite=Lax` JWT cookies.
   - Protected HTML routes redirect unauthenticated users to `/login`; protected API routes return `401 Unauthorized`.
   - Production startup guard (`app/core/config.py`) rejects default/short `SECRET_KEY` values or default admin credentials when `APP_ENV=production`.
2. **Dataset Upload, Explorer & Dashboard (`/lab/explorer`, `/lab/dashboard`)**
   - Upload `.csv`, `.xlsx`, and `.xls` files (with Excel sheet inspection and selection), validated by file size (`MAX_UPLOAD_MB`) and content/magic bytes.
   - Per-session Parquet persistence (`original.parquet` + `working.parquet`) preserving mixed types and messy column names.
   - Explorer: dimensions, column dtypes, numeric vs. categorical lists, configurable `head(N)` / `tail(N)` rows, missing counts, and `describe()` for numeric and categorical columns.
   - Dashboard: KPI cards (rows, columns, missing %, duplicate rows, numeric/categorical counts) and Plotly charts (missing values per column, dtype distribution).
3. **Data Cleaning (`/lab/cleaning`)**
   - Per-column missing-value handling (`drop_rows`, `drop_columns`, `mean`, `median`, `mode`, `constant`, `ffill`).
   - Duplicate detection with preview and user-triggered removal (`keep`: `first`, `last`, `false`, optional subset columns).
   - Explicit data type conversion (`numeric`, `category`, `datetime`, `string`) with `fail` / `coerce` modes and conversion/failure counts.
   - Numeric outlier detection (`iqr`, `zscore`) with `report`, `remove`, and `cap` actions.
   - Categorical cleaning (trim whitespace, lowercase, key-value mapping, category merging).
   - Persistent per-session cleaning audit log and **Reset to Original** (restores `working.parquet` from `original.parquet` and appends a `reset` audit event).
4. **Exploratory Data Analysis & Visualization (`/lab/eda`, `/lab/visualization`)**
   - EDA: descriptive statistics (mean, median, mode, std, min, max), frequency distributions, group-by aggregations (`count`, `sum`, `mean`, `median`, `min`, `max`, `std`), Pearson & Spearman correlation matrices, and univariate/bivariate/multivariate views with auto-generated insights.
   - Visualization: interactive Plotly chart builder supporting **Histogram, Bar, Pie, Box, Scatter, Line, Correlation Heatmap, and Count Plot**, optional color grouping, numeric range & categorical filters, and **PNG** (client-side) / **HTML** (server-side) export.
5. **Leakage-Free Preprocessing (`/lab/preprocessing`)**
   - Configurable train/test split **before** fitting any transformer.
   - Numeric/categorical imputers, One-Hot and Label/Ordinal encoding, StandardScaler and MinMaxScaler.
   - Feature engineering (`log1p`, binning via `KBinsDiscretizer`, polynomial & interaction features).
   - Feature selection (`VarianceThreshold`, `CorrelationFilter`, `SelectKBest`, `SelectFromModel`).
   - Classification imbalance handling (`class_weight`, `SMOTE`, `RandomOverSampler`, `RandomUnderSampler`) inside `imblearn.pipeline.Pipeline` on training data only.
   - Save and reload pipeline configurations per session.
6. **Machine Learning Lab (`/lab/ml`)**
   - **Classification (Individual):** Logistic Regression, Decision Tree, KNN, SVM, Naive Bayes.
   - **Classification (Ensemble):** Random Forest (Bagging), Bagging Classifier (Bagging), AdaBoost (Boosting), Gradient Boosting (Boosting), Stacking Classifier (Stacking).
   - **Regression (Individual):** Linear Regression, Polynomial Regression (deg 2), Decision Tree Regressor.
   - **Regression (Ensemble):** Random Forest Regressor (Bagging), Bagging Regressor (Bagging), AdaBoost Regressor (Boosting), Gradient Boosting Regressor (Boosting), Stacking Regressor (Stacking).
   - **Clustering:** K-Means, DBSCAN, Hierarchical (Agglomerative) with Silhouette, Davies-Bouldin, and 2D PCA cluster plot.
   - Optional `GridSearchCV` / `RandomizedSearchCV` tuning, confusion matrix, ROC curve & AUC, feature importance charts, best-model highlighting, and automatic ensemble-vs-individual comparison text.
   - Complete fitted pipeline persistence (`.joblib`), download, dynamic single-row manual prediction, and CSV/Excel batch file prediction.
7. **Export & Reporting (`/lab/export`)**
   - Export current cleaned working dataset (`.csv`, `.xlsx`), analysis summary tables (`.csv`, multi-sheet `.xlsx`), ML evaluation results (`.json`, `.csv`), charts (`.png`, `.html`), and a self-contained, HTML-escaped **Analysis Report** (`.html`).
8. **Disease Prediction Hub (`/diseases`, `/ckd`, `/diabetes`, `/pneumonia`)**
   - **Chronic Kidney Disease (`/ckd`):** 24-feature schema-driven clinical form backed by `VotingClassifier` (`DecisionTreeClassifier` + `RandomForestClassifier`, eager-loaded at startup).
   - **Diabetes (`/diabetes`):** 21-feature schema-driven risk assessment form backed by a 300-tree `RandomForestClassifier` (thread-safe lazy-loading on first prediction, bounded concurrency).
   - **Pneumonia (`/pneumonia`):** Chest X-ray upload (`.jpg`, `.jpeg`, `.png`) validated via Pillow, converted to RGB, resized to `299x299`, normalized via `inception_v3.preprocess_input`, and classified with `InceptionV3` (thread-safe lazy-loading) with optional **Grad-CAM** heatmap overlay (`mixed10` layer).
   - **Downloadable PDF Prediction Reports (`/ckd/report/pdf`, `/diabetes/report/pdf`, `/pneumonia/report/pdf`):** In-memory `fpdf2` PDF export using saved session results without re-running inference, including prediction summary, probability bar chart, probability table, submitted inputs (CKD/Diabetes) or side-by-side original X-ray + Grad-CAM overlay (Pneumonia), timestamp, and medical disclaimer.

---

## Technology Stack

- **Backend:** Python 3.12, FastAPI (`0.168.3`), Uvicorn (`0.58.0`), Pydantic v2 / `pydantic-settings` (`2.16.4`)
- **Frontend:** Jinja2 templates, Bootstrap 5.3.3 (CDN), vanilla JavaScript, Plotly.js 2.35.2 (CDN)
- **Data, ML & CV:** `pandas` (`3.1.2`), `numpy` (`2.5.5`), `scipy` (`1.18.1`), `scikit-learn` (`1.6.1`), `imbalanced-learn` (`0.14.2`), `tensorflow` (`2.22.0`), `pillow` (`13.0.0`), `pyarrow` (`26.0.1`), `openpyxl` (`3.1.5`), `xlrd` (`2.0.2`), `joblib` (`1.6.0`), `plotly` (`7.2.0`), `fpdf2` (`2.9.0`)
- **Security:** `pyjwt` (`2.15.1`), `passlib` (`1.9.6`), `bcrypt` (`4.0.1`)
- **Testing:** `pytest` (`9.2.0`), `httpx` (`0.29.0`)

---

## Project Structure

```text
├── app/
│   ├── main.py                     # FastAPI factory, lifespan, static mount, exception handlers
│   ├── core/
│   │   ├── config.py               # Pydantic Settings loaded from .env
│   │   ├── logging.py              # Structured stdout logging
│   │   └── security.py             # Bcrypt hashing, JWT tokens, auth dependencies
│   ├── api/
│   │   ├── auth.py                 # /login, /auth/login, /auth/logout
│   │   ├── pages.py                # Protected HTML page routes (/lab/*, /diseases, /ckd, /diabetes, /pneumonia)
│   │   ├── ckd.py                  # /ckd/predict, /ckd/report/pdf
│   │   ├── diabetes.py             # /diabetes/predict, /diabetes/report/pdf
│   │   ├── pneumonia.py            # /pneumonia/predict, /pneumonia/report/pdf
│   │   ├── data.py                 # /api/data/* (sheets, upload, summary, dashboard)
│   │   ├── cleaning.py             # /api/cleaning/* (missing, duplicates, dtype, outliers, categorical, reset)
│   │   ├── eda.py                  # /api/eda/* (descriptive, frequency, groupby, correlation, uni/bi/multi)
│   │   ├── viz.py                  # /api/viz/* (chart, export-html)
│   │   ├── preprocessing.py        # /api/preprocessing/* (config, preview, save)
│   │   ├── ml_lab.py               # /api/ml/* (train, models, download, predict-manual, predict-file)
│   │   └── export.py               # /api/export/* (dataset, analysis, ml, report/html)
│   ├── schemas/                    # Pydantic v2 request/response models
│   ├── services/                   # Business logic (data, cleaning, eda, viz, preprocessing, ml_lab, report, session_store)
│   ├── templates/                  # Jinja2 HTML templates
│   └── static/                     # CSS and vanilla JS modules
├── docs/
│   └── ARCHITECTURE.md             # Detailed technical architecture documentation
├── models/                         # Disease model schemas, metadata, and artifacts (CKD tracked; Diabetes & Pneumonia hosted externally)
├── tests/                          # Pytest suite (105 tests across Phases 0–8 & PDF reports)
├── .env.example                    # Example environment configuration
├── .gitignore                      # Excludes venvs, .env, data/, caches
├── requirements.txt                # Pinned Python dependencies
├── student-por.csv                 # External validation dataset (Student Performance)
└── PROJECT_SPEC.md                 # Full multi-phase project specification
```

---

## Prerequisites & Setup

- **Python:** Python **3.12** (recommended and verified with `scikit-learn==1.6.1`).
- **Database:** No external SQL database is required for Phases 0–6; per-session datasets, logs, configs, and `.joblib` models are stored on local disk under `data/sessions/<session_id>/`.

### 1. Create Virtual Environment & Install Dependencies

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install --upgrade pip
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Environment Configuration

Copy `.env.example` to `.env` and set your local values:

```powershell
Copy-Item .env.example .env
```

Variables in `.env.example`:
- `APP_ENV` (`development` or `production`)
- `SECRET_KEY` (must be a non-default string of at least 32 characters when `APP_ENV=production`)
- `ACCESS_TOKEN_EXPIRE_MINUTES` (default `120`)
- `ADMIN_USERNAME` / `ADMIN_PASSWORD` (cannot use default `"password"` when `APP_ENV=production`)
- `MAX_UPLOAD_MB` (default `25`)
- `RANDOM_STATE` (default `42`)
- `LLM_PROVIDER`, `LLM_API_KEY`, `LLM_MODEL` (reserved for planned Phase 9 chatbots)

### 3. Disease Model Artifacts Placement

The repository tracks schemas (`feature_schema.json`), metadata (`meta.json`), and the small CKD model (`0.53 MB`). Large Diabetes and Pneumonia model artifacts are excluded via `.gitignore` and must be placed locally before running those endpoints:

| Model | Tracked in Git? | Expected Local Path | Obtaining External Artifact |
|---|---|---|---|
| **CKD** | Yes (`0.53 MB`) | `models/ckd/best_ckd_model.pkl` | Bundled directly in the repository. |
| **Diabetes** | No (`1.31 GiB`) | `models/diabetes/random_forest_diabetes.pkl` | Download from GitHub Releases *(release asset URL pending publication)* and place at exact path. |
| **Pneumonia** | No (`84.24 MB`) | `models/pneumonia/InceptionV3_best.keras` | Download from GitHub Releases *(release asset URL pending publication)* and place at exact path. |

---

## Running & Accessing the Application

Start the FastAPI server with Uvicorn:

```powershell
.\.venv312\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

1. Open `http://127.0.0.1:8000` in your browser (unauthenticated requests redirect to `/login`).
2. Sign in using the `ADMIN_USERNAME` and `ADMIN_PASSWORD` configured in `.env`.
3. Select **Data Lab** (`/lab/explorer`) or **Disease Prediction** (`/diseases`) from the home page.

### Typical Workflow

1. **Upload & Explore (`/lab/explorer`, `/lab/dashboard`):** Upload a `.csv`, `.xlsx`, or `.xls` file (select sheet for Excel), inspect schema, missing values, `describe()`, and KPIs.
2. **Clean (`/lab/cleaning`):** Handle missing values, duplicates, dtypes, outliers, and categorical inconsistencies on the working copy; reset to original if needed.
3. **Explore & Visualize (`/lab/eda`, `/lab/visualization`):** Run descriptive stats, correlations, group-by aggregations, and build/filter/export Plotly charts.
4. **Preprocess (`/lab/preprocessing`):** Configure train/test split, imputation, encoding, scaling, feature engineering, feature selection, and training-only resampling; preview and save config.
5. **Train & Predict (`/lab/ml`):** Select problem type, target, features, individual/ensemble models, and optional tuning; compare metrics, inspect feature importance, download `.joblib`, and run manual or file-based predictions.
6. **Export (`/lab/export`):** Download cleaned CSV/Excel, analysis tables, ML metrics, charts, and the HTML analysis report.

---

## Running Tests

Run the full automated test suite (105 tests across Phases 0–8 & PDF reports):

```powershell
.\.venv312\Scripts\python.exe -B -m pytest -v
```

*(Latest verified test run: `105 passed, 0 failed, 0 skipped`.)*

---

## Known Limitations

- **Frontend CDN dependencies:** Bootstrap 5.3.3 and Plotly.js 2.35.2 are loaded from public CDNs, requiring internet access in the browser.
- **Client-side PNG chart export:** Chart PNG downloads use Plotly.js in the browser (`Plotly.downloadImage`); server-side HTML export is provided via `/api/viz/export-html`.
- **Session storage lifecycle:** `data/sessions/<uuid>/` directories persist on disk without automatic TTL cleanup.
- **Large external model artifacts:** `models/diabetes/random_forest_diabetes.pkl` (`1.31 GiB`) and `models/pneumonia/InceptionV3_best.keras` (`84.24 MB`) are excluded in `.gitignore` and must be downloaded separately when cloning a fresh copy.
- **Session storage lifecycle:** `data/sessions/<uuid>/` directories (including Parquet files, `disease_predictions.json`, and sanitized Pneumonia PNGs) persist on disk without automatic TTL cleanup.

---

## Planned Extensions (Not Yet Implemented)

- **Phase 9 — Disease Chatbots + Voice:** Three disease-scoped chatbots with Web Speech API voice input/output.
- **Phase 10 — Remaining Data Lab Bonus Features:** Automatic Data Quality Report and automated feature engineering suggestions. *(Downloadable Disease Prediction PDF Reports are already implemented.)*

---

## Dataset Attribution

- **Student Performance Dataset (`student-por.csv`):** Used for external end-to-end validation of the Generic Data Lab. Source: P. Cortez and A. Silva, *Using Data Mining to Predict Secondary School Student Performance*, UCI Machine Learning Repository (2008).

---

For technical architecture and internal design details, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
