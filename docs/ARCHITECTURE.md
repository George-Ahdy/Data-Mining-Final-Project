# Technical Architecture — Medical Data Lab & Disease Prediction

This document describes the implemented backend and frontend architecture for **Phases 0–8 (Authentication, Generic Data Lab, CKD/Diabetes/Pneumonia Disease Prediction, and PDF Prediction Reports)** based on the current codebase.

---

## 1. High-Level Architecture

The application follows a layered, thin-router FastAPI architecture:

1. **Presentation Layer (`app/templates/`, `app/static/js/`, `app/api/pages.py`):**
   - Server-rendered Jinja2 templates styled with Bootstrap 5.3.3, paired with vanilla JavaScript modules that call JSON/file APIs via `fetch` and render interactive Plotly.js figures.
2. **API / Router Layer (`app/api/`):**
   - Thin FastAPI routers handle HTTP parsing, auth dependencies, session cookie extraction, and exception-to-HTTP mapping. No data-processing or ML business logic lives in routers.
3. **Schema Layer (`app/schemas/`):**
   - Pydantic v2 models validate request payloads and serialize structured JSON responses.
4. **Service Layer (`app/services/`):**
   - Stateless business-logic modules operate on pandas DataFrames, Plotly figures, scikit-learn/imbalanced-learn pipelines, and disk-backed session artifacts.
5. **Core & Persistence (`app/core/`, `app/services/session_store.py`):**
   - Environment configuration (`pydantic-settings`), bcrypt + JWT authentication, structured logging, and UUID4-isolated Parquet/JSON session storage under `data/sessions/`.

---

## 2. Request Lifecycle & Routing

- **App Factory & Lifespan (`app/main.py`):**
  - `create_app()` configures FastAPI with `lifespan(app)`, mounts `/static`, and registers all 12 routers (`auth`, `pages`, `data`, `cleaning`, `eda`, `viz`, `preprocessing`, `ml_lab`, `export`, `ckd`, `diabetes`, `pneumonia`).
  - `lifespan(app)` loads `Settings` via `get_settings()`, initializes logging (`setup_logging`), hashes `ADMIN_PASSWORD` into `app.state.admin_password_hash`, initializes `ModelRegistry` (`app.state.model_registry` — eager-loading CKD and registering lazy Diabetes), and initializes `PneumoniaService` (`app.state.pneumonia_service` — lazy-loaded on first prediction).
- **Exception Handling (`app/main.py`):**
  - `AuthenticationRedirectException` redirects unauthenticated HTML page requests to `/login` (`303 See Other`).
  - A global `Exception` handler logs unexpected errors server-side and returns `{"detail": "An unexpected internal error occurred."}` (`500`) without leaking stack traces.
- **Auth Dependencies (`app/core/security.py`):**
  - `get_current_user_page`: validates the `access_token` httpOnly JWT cookie; raises `AuthenticationRedirectException` if missing/invalid/expired.
  - `get_current_user_api`: validates the same cookie; raises `HTTPException(401, "Not authenticated")` for API endpoints.

---

## 3. Backend Service Responsibilities

| Service | Responsibility |
| :--- | :--- |
| `app/services/session_store.py` | UUID4 session validation, lossless Parquet persistence (`original.parquet`, `working.parquet`), cleaning log, preprocessing config, latest ML run, and per-session `models/` directory. |
| `app/services/data_service.py` | Upload size/extension/content validation (magic bytes & text decoding), Excel sheet listing, CSV/Excel parsing, numeric/categorical splitting, Explorer summary, and Dashboard KPI/Plotly figures. |
| `app/services/cleaning_service.py` | Missing-value strategies, duplicate removal, dtype conversion, IQR/Z-score outlier handling, categorical normalization/mapping/merging, and audit log entry creation. |
| `app/services/eda_service.py` | Descriptive statistics, frequency tables, group-by aggregations, Pearson/Spearman correlation matrices, and univariate/bivariate/multivariate Plotly analyses. |
| `app/services/viz_service.py` | Interactive 8-type Plotly chart builder with numeric range & categorical filters, row caps, one-line insights, and standalone HTML export. |
| `app/services/preprocessing_service.py` | Leakage-free `imblearn.pipeline.Pipeline` builder (`build_unfitted_pipeline`, `build_and_fit_pipeline`), custom `CorrelationFilter`, and train-split preview. |
| `app/services/ml_lab_service.py` | Model registries, estimator factory, CV/GridSearchCV/RandomizedSearchCV training, evaluation metrics, feature importance, `.joblib` persistence, and manual/file inference. |
| `app/services/report_service.py` | Working dataset CSV/Excel export, analysis summary CSV/Excel export, ML results JSON/CSV export, and HTML-escaped self-contained analysis report generation. |
| `app/services/model_registry.py` | Thread-safe `ModelRegistry` managing CKD (eager-loaded) and Diabetes (lazy-loaded with `threading.Lock` + `Semaphore(2)`). |
| `app/services/tabular_predictor.py` | Schema-driven validation, exact feature ordering, probability extraction, interpretation, and medical disclaimer for CKD & Diabetes. |
| `app/services/pneumonia_service.py` | Thread-safe lazy-loading `InceptionV3` predictor (`threading.Lock` + `Semaphore(1)`), Pillow validation/RGB/`299x299` preprocessing, and `mixed10` Grad-CAM overlay. |
| `app/services/pdf_report_service.py` | In-memory `fpdf2` PDF report generator for CKD, Diabetes, and Pneumonia predictions using saved session data without re-running inference. |

---

## 4. Session Isolation & Data Storage

- **Session Cookie:** `lab_session_id` (`httpOnly`, `SameSite=Lax`) holds a canonical UUID4 string generated by `session_store.create_session_id()`.
- **Path-Traversal Prevention:** `is_valid_session_id()` strictly checks `str(uuid.UUID(session_id, version=4)) == session_id` before constructing `data/sessions/<session_id>/`.
- **Lossless Dual-Copy Persistence:**
  - Every upload writes both `original.parquet` and `working.parquet` via `_serialize_dataframe()`.
  - To avoid losing mixed Python types (`int`, `float`, `bool`, `str`, `datetime`, `None`) or empty/duplicate column names in Arrow/Parquet, mixed `object` columns are cell-encoded as typed JSON (`{"t": ..., "v": ...}`) and original column names are stored in `*_schema.json` sidecars, then restored identically on load.
  - Cleaning operations modify only `working.parquet`; `original.parquet` is never altered.
  - `reset_working_dataset()` copies `original` back to `working` and appends a `reset` audit event to `cleaning_log.json` (preserving history). Uploading a new dataset starts a fresh `cleaning_log.json` and clears stale `preprocessing_config.json` / `ml_last_run.json`.
- **Disease Prediction Storage (No Dataset Upload Required):**
  - `save_disease_prediction()` and `load_disease_prediction()` persist the latest per-disease prediction summary, `predicted_at` timestamp, and `input_features` (CKD/Diabetes) in `data/sessions/<session_id>/disease_predictions.json`.
  - `save_pneumonia_images()` and `load_pneumonia_images()` persist sanitized `pneumonia_original.png` (preserving original uploaded resolution) and `pneumonia_gradcam.png` (when generated; stale Grad-CAM files are removed when omitted).

---

## 5. Dataset Loading & Exploration

- `data_service.validate_and_parse_upload()` enforces `MAX_UPLOAD_MB` (`413` on overflow), allowed extensions (`.csv`, `.xlsx`, `.xls`), and content checks (rejecting binary headers/null bytes in CSVs and verifying ZIP/OLE2 magic bytes for `.xlsx`/`.xls`).
- `split_column_types()` classifies numeric columns (`is_numeric_dtype` and not `is_bool_dtype`) separately from categorical/boolean/text columns without any hardcoded column names.
- `build_explorer_summary()` and `build_dashboard()` generate JSON-safe summaries, `describe()` tables, and Plotly figure JSON payloads.

---

## 6. Data Cleaning Workflow

All cleaning endpoints in `app/api/cleaning.py` load `working.parquet`, validate inputs in `cleaning_service.py`, and only persist `working.parquet` + append to `cleaning_log.json` if validation succeeds (failed operations are atomic and leave working data and logs untouched):

- **Missing Values:** `drop_rows`, `drop_columns`, `mean`, `median`, `mode`, `constant`, `ffill` (with dtype and all-NaN guards).
- **Duplicates:** Preview up to 10 duplicate rows; user-triggered removal with `keep` (`first`, `last`, `false`) and optional `subset` columns.
- **Dtype Conversion:** `numeric`, `category`, `datetime`, `string` with explicit `fail` (reports invalid count and sample values) or `coerce` modes.
- **Outliers:** `iqr` (default `1.5`) and `zscore` (default `3.0`) on numeric columns with `report`, `remove`, or `cap` actions, safely handling `< 3` rows, constant columns, and zero std.
- **Categorical Cleaning:** Per-column whitespace trimming, lowercasing, dictionary mapping, and category merging.

---

## 7. EDA & Visualization

- `eda_service.py` computes descriptive stats, frequency distributions, group-by aggregations, Pearson/Spearman correlations (gracefully returning an explanatory note when `< 2` numeric columns exist), and univariate/bivariate/multivariate Plotly charts.
- `viz_service.py` supports 8 chart types (`histogram`, `bar`, `pie`, `box`, `scatter`, `line`, `heatmap`, `count`), optional `color_column`, numeric range & categorical filters (`FilterSpec`), point caps (`max_points`), and standalone HTML export (`POST /api/viz/export-html`). Client-side PNG export is handled in `app/static/js/viz.js` and `export.js` via `Plotly.downloadImage`.

---

## 8. Preprocessing Pipeline

`preprocessing_service.py` separates serializable configuration (`PreprocessingConfig`) from fitted pipeline instances (`PreparedSplit`):

1. **Split First:** `train_test_split` runs before any transformer is fitted (stratified for classification when each class has `>= 2` samples).
2. **Staged `ImbPipeline`:** `build_unfitted_pipeline()` constructs:
   - Stage 1: `ColumnTransformer` imputation (`SimpleImputer` for numeric/categorical).
   - Stage 2: `ColumnTransformer` feature engineering (`log1p`, `KBinsDiscretizer`, `PolynomialFeatures`, interaction terms).
   - Stage 3: `ColumnTransformer` encoding (`OneHotEncoder` or `OrdinalEncoder`) and scaling (`StandardScaler` or `MinMaxScaler`).
   - Stage 4: Feature selection (`VarianceThreshold`, custom `CorrelationFilter`, `SelectKBest`, `SelectFromModel`).
   - Stage 5: Optional training-only resampling (`SMOTE`, `RandomOverSampler`, `RandomUnderSampler`).
3. **Zero Leakage:** `fit_resample` / `fit_transform` runs exclusively on `(X_train, y_train)`; `X_test` is transformed via `pipeline[:-1].transform(X_test)` without resampling or refitting.

---

## 9. ML Training, Evaluation & Ensemble Learning

- **Single Canonical Model Registries (`ml_lab_service.py`):**
  - Every algorithm appears exactly once with no duplicate keys:
    - **Classification Individual:** `logistic_regression`, `decision_tree`, `knn`, `svm`, `naive_bayes`.
    - **Classification Ensemble:** `random_forest` (Bagging), `bagging` (Bagging), `adaboost` (Boosting), `gradient_boosting` (Boosting), `stacking` (Stacking).
    - **Regression Individual:** `linear_regression`, `polynomial_regression`, `decision_tree_regressor`.
    - **Regression Ensemble:** `random_forest_regressor` (Bagging), `bagging_regressor` (Bagging), `adaboost_regressor` (Boosting), `gradient_boosting_regressor` (Boosting), `stacking_regressor` (Stacking).
    - **Clustering:** `kmeans`, `dbscan`, `hierarchical`.
- **Phase 4 Reuse & CV Leakage Prevention:** `train_and_evaluate()` calls `preprocessing_service.build_unfitted_pipeline()` (respecting saved session config or per-run overrides without overwriting saved config) and appends `("estimator", est)` inside `ImbPipeline`. Both `cross_val_score` and `GridSearchCV` / `RandomizedSearchCV` fit preprocessing and samplers strictly inside each training fold.
- **Evaluation & Ensemble Comparison:** Computes Classification (`accuracy`, `precision`, `recall`, `f1`, `roc_auc`, confusion matrix, binary ROC curve), Regression (`mae`, `mse`, `rmse`, `r2`), and Clustering (`silhouette`, `davies_bouldin`, 2D PCA cluster plot). `_generate_ensemble_comparison_text()` compares the best `individual` model against the best `ensemble` model on the chosen metric (handling lower-is-better metrics and single-category runs accurately).

---

## 10. Model Persistence & Prediction

- Each trained model is saved under `data/sessions/<session_id>/models/<model_id>.joblib` (containing the **complete fitted `ImbPipeline`**, `LabelEncoder`, `feature_columns`, `feature_types`, `metrics`, and `training_settings`) alongside a `<model_id>.json` metadata sidecar.
- `model_id` is validated against `^[a-zA-Z0-9_-]{8,64}$` to prevent path traversal.
- `predict_manual_row()` and `predict_from_dataframe()` validate required feature names and numeric/categorical types against the saved schema and invoke `pipeline.predict()` without refitting preprocessing.

---

## 11. Export & Reporting

- `report_service.py` and `app/api/export.py` stream:
  - Cleaned working dataset (`/api/export/dataset/csv`, `/api/export/dataset/excel`).
  - Descriptive & correlation summaries (`/api/export/analysis/csv`, `/api/export/analysis/excel`).
  - ML evaluation & comparison results (`/api/export/ml/json`, `/api/export/ml/csv`) using `ml_last_run.json`.
  - Self-contained HTML report (`/api/export/report/html`) combining dataset summary, cleaning log, EDA highlights, preprocessing config, ML comparison, and conclusion, with `html.escape(..., quote=True)` applied to all user-provided strings and filenames.

---

## 12. Disease Prediction & PDF Report Architecture

- **Tabular Disease Flow (`ckd.py`, `diabetes.py`, `model_registry.py`, `tabular_predictor.py`):**
  - `GET /ckd` and `GET /diabetes` render `disease_predict.html` from `models/<disease>/feature_schema.json` and `meta.json` via `get_bundle_info()` without triggering Diabetes lazy-loading.
  - Sync `POST /ckd/predict` and `POST /diabetes/predict` validate inputs, preserve exact training feature order, return `DiseasePredictResponse`, and persist results + `input_features` + `predicted_at` to `disease_predictions.json`.
- **Pneumonia CV Flow (`pneumonia.py`, `pneumonia_service.py`):**
  - `GET /pneumonia` renders `pneumonia.html` without loading TensorFlow/Keras.
  - Sync `POST /pneumonia/predict` validates `.jpg`/`.jpeg`/`.png` content via Pillow, converts to RGB, resizes to `299x299`, applies `inception_v3.preprocess_input`, lazy-loads `InceptionV3_best.keras` once under `threading.Lock`, optionally computes `mixed10` Grad-CAM, and persists sanitized original/Grad-CAM PNGs.
- **PDF Report Flow (`GET /ckd/report/pdf`, `GET /diabetes/report/pdf`, `GET /pneumonia/report/pdf`):**
  - Endpoints resolve `session_id` exclusively from the authenticated `lab_session_id` cookie (`401` if unauthenticated, `404` if no saved prediction exists) and call `pdf_report_service.build_disease_pdf_report()` in memory without re-running model inference.

---

## 13. Security & Error Handling Summary

- Credentials are never hardcoded; production mode (`APP_ENV=production`) blocks startup if `SECRET_KEY` is weak/default or `ADMIN_PASSWORD` is `"password"` / empty.
- All user-supplied session IDs, model IDs, column names, and filenames are validated/sanitized.
- All validation errors raise typed service exceptions (`DataValidationError`, `CleaningValidationError`, `EdaValidationError`, `VizValidationError`, `PreprocessingValidationError`, `MLLabValidationError`, `ExportValidationError`, `ModelRegistryError`, `TabularPredictionError`, `PneumoniaPredictionError`, `PdfReportError`) mapped to clean `4xx`/`5xx` JSON responses (`{"detail": "..."}`).

---

## 14. Current Limitations & Future Extensions

- **External Large Model Artifacts:** `models/diabetes/random_forest_diabetes.pkl` (`1.31 GiB`) and `models/pneumonia/InceptionV3_best.keras` (`84.24 MB`) are excluded from Git via `.gitignore` and must be placed at their expected paths locally.
- **Phase 9 — Disease Chatbots & Voice (Not Yet Implemented):** Disease-scoped LLM chatbots and Web Speech API voice controls remain planned.
- **Phase 10 — Remaining Data Lab Bonus Features (Not Yet Implemented):** Automatic Data Quality Report and automated feature engineering suggestions remain deferred.
