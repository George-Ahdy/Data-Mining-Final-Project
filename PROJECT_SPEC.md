# PROJECT_SPEC.md — Medical Data Lab & Disease Prediction (FastAPI)

> You are a senior backend engineer building this project. Read this whole file before writing any code.
> Work **one phase at a time**. After each phase: run it, test it, then STOP and write a handoff report (format at the bottom). Do not start the next phase until told to.

---

## 1. Project goal

A FastAPI web application with two zones behind a login page:

1. **Data Lab** — a generic, dataset-independent data analysis tool (upload CSV/Excel, explore, clean, EDA, visualize, preprocess, train/compare ML models incl. ensembles, export).
2. **Disease Prediction** — three specialised pages: **Chronic Kidney Disease (CKD)**, **Diabetes**, **Pneumonia**. Each has its own prediction model and its own chatbot with a voice option.

Models: **2 classic ML models** (CKD, Diabetes) + **1 CV model** (Pneumonia, CNN on chest X-ray, with Grad-CAM).
Chatbots: **3 chatbots** (one per disease), sharing one code path but with 3 different configs.

This is a university project. It is graded against the official requirements (section 9), so every requirement there must be visibly covered in the UI.

---

## 2. Tech stack

- Python 3.11+, **FastAPI**, Uvicorn, Pydantic v2, pydantic-settings
- Frontend: **Jinja2 templates + vanilla JS + Plotly.js** (CDN) + simple CSS (Bootstrap 5 is fine). No React/Node build step.
- Data: pandas, numpy, scipy, scikit-learn, imbalanced-learn, xgboost (optional), openpyxl, pyarrow
- Charts: Plotly (server builds the figure JSON, browser renders it)
- CV: TensorFlow/Keras **or** PyTorch (decided by the model file we receive; keep it behind the `cv_service` interface)
- Auth: JWT in an httpOnly cookie, passlib[bcrypt]
- PDF: reportlab (bonus)
- Tests: pytest + httpx

---

## 3. Folder structure

```
medical-ai/
├── app/
│   ├── main.py                 # app factory, lifespan (load models once), routers, error handlers
│   ├── core/
│   │   ├── config.py           # Settings from .env
│   │   ├── security.py         # hashing, JWT, get_current_user dependency
│   │   └── logging.py
│   ├── api/
│   │   ├── auth.py
│   │   ├── pages.py            # HTML page routes (Jinja2)
│   │   ├── data.py             # upload, preview, summary
│   │   ├── cleaning.py
│   │   ├── eda.py
│   │   ├── visualization.py
│   │   ├── preprocessing.py
│   │   ├── ml_lab.py
│   │   ├── export.py
│   │   ├── ckd.py
│   │   ├── diabetes.py
│   │   ├── pneumonia.py
│   │   └── chat.py
│   ├── services/
│   │   ├── session_store.py    # per-session DataFrame persistence (parquet on disk)
│   │   ├── data_service.py
│   │   ├── cleaning_service.py
│   │   ├── eda_service.py
│   │   ├── viz_service.py
│   │   ├── preprocessing_service.py
│   │   ├── ml_lab_service.py
│   │   ├── report_service.py   # data quality report + PDF (bonus)
│   │   ├── model_registry.py   # loads the 3 disease models once
│   │   ├── tabular_predictor.py# CKD / Diabetes inference
│   │   ├── cv_service.py       # Pneumonia inference + Grad-CAM
│   │   └── chatbot_service.py  # 3 chatbot configs + LLM client
│   ├── schemas/                # Pydantic request/response models
│   ├── templates/              # base.html + one template per page
│   └── static/                 # css, js (chat.js, voice.js, charts.js)
├── models/
│   ├── ckd/        (model file + feature_schema.json)
│   ├── diabetes/   (model file + feature_schema.json)
│   └── pneumonia/  (model file + meta.json)
├── data/           # runtime session data (gitignored)
├── tests/
├── .env.example
├── requirements.txt
└── README.md
```

---

## 4. Global engineering rules (apply to EVERY phase)

1. **Dataset independence.** The Data Lab must never hardcode column names, dtypes, or dataset-specific assumptions. Everything is derived from the uploaded DataFrame.
2. **No data leakage.** Split train/test **first**. All imputation, encoding, scaling, resampling live inside a scikit-learn `Pipeline`/`ColumnTransformer` fitted on the training set only. Resampling (SMOTE) only inside an imblearn pipeline on training folds.
3. **Models load once** in the FastAPI `lifespan`, never per request.
4. **Config via `.env`** (see section 8). No secrets or credentials in code.
5. **Error handling.** Every endpoint validates input and returns clear JSON errors (`{"detail": "..."}` with the right status code). Bad file type, empty file, file too large, unknown column, target with one class, etc. must produce friendly messages, never a 500 stack trace.
6. **Upload limits.** Max size from `.env`; accept only `.csv`, `.xlsx`, `.xls` (data) and `.jpg/.jpeg/.png` (X-ray). Validate by content, not only extension.
7. **Code quality.** Type hints, docstrings on public functions, small single-purpose functions, services contain logic and routers stay thin.
8. **Reproducibility.** Fixed `random_state` (configurable), and every training run records its settings (features, target, split, models, params) so it can be reproduced and exported.
9. **Explain choices in the UI.** Cleaning and preprocessing actions show a short "why" tooltip/note (the requirements ask students to justify choices).
10. **Medical disclaimer** on every disease page and in every chatbot reply footer: results support, not replace, a doctor's diagnosis.
11. Write at least a few pytest tests per phase (happy path + one failure path).

---

## 5. Phases

### Phase 0 — Skeleton, config, auth
- App factory, `lifespan`, routers, Jinja2 base layout with navigation (Data Lab / Disease Prediction / Logout).
- Login page: `admin` + `password` fields.
- Default credentials come from `.env` (`ADMIN_USERNAME`, `ADMIN_PASSWORD`); hash the password at startup, compare with bcrypt.
- JWT in httpOnly cookie; protected routes redirect to `/login`.
- Home page after login with two cards: **Data Lab** and **Disease Prediction**.
- **Done when:** wrong login rejected, right login reaches home, all other routes blocked without login.

### Phase 1 — Data Lab: Upload, Explorer, Dashboard
- Upload CSV/Excel (Excel: let the user pick the sheet). Store the DataFrame per session via `session_store` (parquet on disk, session id in cookie). Keep an **original** copy and a **working** copy so cleaning can be reset.
- **Data Explorer** shows: shape, column names + dtypes, numerical vs categorical lists, first N / last N rows, `describe()` for numeric and categorical, missing-value counts, dataset summary.
- **Dashboard**: KPI cards (rows, columns, missing %, duplicate rows, numeric/categorical counts) + a couple of overview charts (missing per column, dtype distribution).
- **Done when:** any CSV/Excel works with zero code changes, including messy ones (mixed types, spaces in column names).

### Phase 2 — Data Cleaning
User-selectable operations, applied to the working copy, with a before/after summary and a log of applied steps:
- Detect and handle missing values (drop rows/cols, mean/median/mode, constant, forward fill; per-column choice).
- Detect and remove duplicates.
- Convert column dtypes (to numeric, category, datetime, string).
- Outlier detection (IQR and Z-score) with choice to: report only, remove, cap/winsorize.
- Categorical inconsistencies (trim whitespace, lower-case, map/merge categories, e.g. "yes" / "Yes " / "YES").
- Reset to original.
- **Done when:** each operation works per-column, shows before/after counts, and the cleaning log is stored for the report.

### Phase 3 — EDA and Visualization
- **EDA**: mean/median/mode/std/min/max, frequency distributions, group-by + aggregation (user picks columns and agg function), correlation matrix (pearson/spearman), univariate, bivariate, and multivariate views.
- **Visualization**: user picks chart type and columns. Types: histogram, bar, pie, box, scatter, line, correlation heatmap, count plot. Optional color/group column and interactive filters (value ranges / category selection).
- All charts have titles, axis labels, and an auto-generated one-line insight where easy (e.g. strongest correlation).
- Charts can be downloaded as PNG/HTML.
- **Done when:** the chart builder adapts to whichever columns exist.

### Phase 4 — Data Preprocessing
Configurable, applied via a reusable pipeline builder (also used by Phase 5):
- Missing handling (imputers), Label Encoding, One-Hot Encoding, StandardScaler, MinMaxScaler.
- Feature selection (variance threshold, correlation filter, SelectKBest, model-based importance).
- Feature engineering (basic: polynomial/interaction for chosen columns, binning, log transform).
- Imbalance handling (class weights, SMOTE, random under/oversampling) when the target is imbalanced; show class distribution before/after.
- Show a preview of the processed data and the exact pipeline config.
- **Done when:** the config can be saved, reloaded, and reused for training.

### Phase 5 — Machine Learning Lab
- User selects: problem type (classification / regression / clustering), target, features, test size, CV folds, random state.
- Models: Classification: Logistic Regression, Decision Tree, Random Forest, KNN, SVM, Naive Bayes, Gradient Boosting. Regression: Linear, Polynomial, Decision Tree, Random Forest, Gradient Boosting. Clustering: K-Means, DBSCAN, Hierarchical.
- **Ensemble (required):** Bagging (Random Forest + BaggingClassifier/Regressor), Boosting (AdaBoost, Gradient Boosting, optional XGBoost), and Stacking (optional). The UI must clearly separate **individual models** from **ensemble models**.
- Optional hyperparameter tuning (GridSearchCV / RandomizedSearchCV with small default grids).
- **Evaluation:** classification → accuracy, precision, recall, F1, confusion matrix, ROC + AUC; regression → MAE, MSE, RMSE, R²; clustering → silhouette, Davies-Bouldin, 2D cluster plot (PCA).
- **Comparison table** of all trained models, best model highlighted by a chosen metric, plus an auto-generated text: "did ensemble improve results over the best individual model?"
- Feature importance chart where applicable.
- Save trained model (joblib) + download; predict on a manually entered row (form generated from the training features) and on an uploaded file.
- **Done when:** a binary classification dataset and a regression dataset both run end to end.

### Phase 6 — Export & Download
- Cleaned dataset (CSV / Excel).
- Analysis results (summary tables as CSV/Excel).
- Model evaluation results (JSON/CSV) and trained model file.
- Generated charts (PNG/HTML).
- A downloadable **analysis report** (HTML at minimum; PDF in Phase 10) containing: dataset summary, cleaning log, EDA highlights, preprocessing config, model comparison, conclusion.

### Phase 7 — Disease Prediction: CKD and Diabetes
- `model_registry` loads each model + its `feature_schema.json` at startup.
- `feature_schema.json` per disease: list of features with name, label, type (number / category), allowed values or min/max, unit, default. **The input form is generated from this schema** (no hardcoded fields in the template).
- Endpoint `POST /ckd/predict` and `POST /diabetes/predict`: validate input against the schema, run the model, return label, probability, and a short plain-language interpretation.
- Page layout (from the project sketch): input fields → **Predict** button → **Result** box → **Chatbot** panel with microphone button.
- Show the model's evaluation metrics (accuracy/F1/AUC/confusion matrix) on the page, plus the comparison between individual models and the ensemble used.
- Save the last prediction in the user's session so the chatbot can use it (Phase 9).
- **Until the real model files arrive**, create a clearly marked placeholder model per disease (trained on synthetic data) behind the same interface so everything else can be built and tested. Placeholders must be easy to swap by replacing files in `models/`.

### Phase 8 — Pneumonia (CV) with Grad-CAM
- Page layout (from the sketch): **Upload X-ray** → **Predict** → **Result** + **Grad-CAM image**, then the chatbot panel with voice.
- `cv_service`: preprocess image to the model's expected size/normalization (read from `models/pneumonia/meta.json`), predict, return label + confidence.
- **Grad-CAM**: compute the heatmap on the last convolutional layer (layer name in `meta.json`), overlay on the original image, return as base64 PNG in the same response. No files stored on disk.
- Show original and Grad-CAM side by side. Validate that the file is a real image.
- Same placeholder rule as Phase 7 if the real model is not available yet.

### Phase 9 — Chatbots (3) + Voice
- One `chatbot_service`, **three configs** (`ckd`, `diabetes`, `pneumonia`), each with its own system prompt, scope, and tone. Each bot only discusses its own disease and politely refuses to give a final diagnosis or prescribe drugs.
- Each bot receives the **latest prediction result** of that disease from the session as context (for pneumonia: label + confidence, and the fact a Grad-CAM was shown).
- Separate conversation history per disease per session; trim history to a token budget.
- LLM access sits behind a small provider interface (`LLM_PROVIDER`, `LLM_API_KEY`, `LLM_MODEL` in `.env`), so the provider can be changed without touching the routers. Support streaming responses if simple.
- `POST /chat/{disease}` takes text and returns text. **Voice** is handled in the browser with the Web Speech API (speech-to-text fills the input, text-to-speech reads the reply, with a mute toggle). The backend never receives audio.
- Language: the bot replies in the user's language (Arabic or English).
- Append the medical disclaimer to the chat UI.

### Phase 10 — Bonus features
- **Automatic Data Quality Report** (missing, duplicates, outliers, constant columns, high-cardinality, skewness, class imbalance, suspicious values) with a quality score.
- **PDF report generation** from the analysis report content.
- **Automated feature engineering** suggestions (date parts, ratios, binning, log of skewed columns) that the user can accept or reject.

### Phase 11 — Testing, docs, polish
- Test the Data Lab on at least **one new dataset not used during development** and document the result.
- pytest suite for services and main endpoints.
- `README.md`: install, `.env` setup, run, project structure, how to swap model files, screenshots.
- `requirements.txt` with pinned versions, `.env.example`, `.gitignore`.
- UX pass: loading spinners, empty states, error toasts, responsive layout.

---

## 6. Model interface contracts

**Tabular models (CKD, Diabetes)** — folder `models/<disease>/`:
- `model.*` (joblib/pickle). Must be a full pipeline (preprocessing + estimator) or ship with its preprocessor file.
- `feature_schema.json` — ordered features, types, ranges, labels.
- `meta.json` — class names, metrics, which models were compared.

**CV model (Pneumonia)** — folder `models/pneumonia/`:
- `model.*` (`.h5` / `.keras` / `.pt`).
- `meta.json` — input size, color mode, normalization, class names, last conv layer name for Grad-CAM, metrics.

Services expose the same minimal interface regardless of framework:
`predict(payload) -> {label, probability, details}`.

---

## 7. Main routes (reference)

```
GET  /login            POST /auth/login       POST /auth/logout
GET  /                 (home)
GET  /lab/{explorer|cleaning|eda|visualization|preprocessing|ml|export}
POST /api/data/upload  GET /api/data/summary  ...
GET  /ckd  /diabetes  /pneumonia
POST /ckd/predict  /diabetes/predict  /pneumonia/predict
POST /chat/{disease}
```

---

## 8. `.env.example`

```
APP_ENV=development
SECRET_KEY=change-me
ACCESS_TOKEN_EXPIRE_MINUTES=120
ADMIN_USERNAME=admin
ADMIN_PASSWORD=password
MAX_UPLOAD_MB=25
RANDOM_STATE=42
LLM_PROVIDER=
LLM_API_KEY=
LLM_MODEL=
```

---

## 9. Official course requirements (must all be covered)

- Load CSV/Excel; show dimensions, columns + dtypes, first/last records, numeric vs categorical columns, descriptive stats, overview.
- Cleaning: missing, duplicates, inconsistent values, dtype conversion, outliers (IQR/Z-score), categorical inconsistencies, user-selectable operations, justified choices.
- EDA: descriptive stats, frequency distributions, group-by/aggregation, correlation, uni/bi/multivariate analysis, patterns and anomalies.
- Visualization: histogram, bar, pie, box, scatter, line, heatmap, count plot; user selects columns and chart type; labeled; interactive filtering.
- Preprocessing: missing handling, Label/One-Hot encoding, StandardScaler/MinMaxScaler, feature selection, feature engineering, imbalance handling; explain why.
- ML: suitable models, train/test split, tuning, no leakage, save models; metrics (classification / regression / clustering); model comparison and interpretation; **at least one ensemble method compared with individual models**.
- Model integration: predict from entered values or uploaded data, show metrics, compare models.
- Web sections: Dashboard, Data Explorer, Data Cleaning, EDA, Visualization, Data Preprocessing, Machine Learning, Export & Download.
- Export: cleaned dataset (CSV/Excel), analysis results, analysis report, visualizations, evaluation results, trained models.
- Must work on a new unseen dataset without code changes; no hardcoded column names in general features.
- Bonus: automatic data quality report, PDF report, automated feature engineering.
- Deliverables: source code, GitHub repo, dataset, working app, documentation, slides, README.

---

## 10. Handoff report format (end of every phase)

```
## Phase N report
- What was built (files created/changed)
- How to run and test it (exact commands)
- Tests added and their result
- Decisions you made that were not in the spec
- Known issues / shortcuts / TODOs
- Questions for the supervisor
```

Rules for you, the coding agent: do not invent requirements; if something is ambiguous, put it in "Questions"; do not silently skip anything in the phase; do not refactor earlier phases unless the phase requires it.
