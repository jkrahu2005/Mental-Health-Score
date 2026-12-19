# Mental Health Signal (Mansik Santulan Score)

An end-to-end machine learning web application that predicts a student's **Mental Health Score** (regression target ranging from `3.6` to `9.4` in the training dataset, displayed on a `0–10` gauge) based on demographics, social media usage, lifestyle habits, and perceived stress level.

> **Disclaimer:** This project is for educational and informational purposes only — it is **not** a clinical or diagnostic assessment.

---

## Architecture

```text
Student Social Media And Mental Health Impact.csv (5,000 rows, 13 columns)
        │
        ▼
ML_Project.ipynb  ──►  Mental_Health_Model.pkl (scikit-learn Pipeline + RandomForestRegressor)
                                │
                                ▼
                     main.py (FastAPI + Pydantic)
                     GET /  |  POST /predict
                                ▲
                                │ fetch JSON
            index.html + style.css + script.js (Web UI)
```

---

## Repository Structure

| Path | Description |
| --- | --- |
| `Student Social Media And Mental Health Impact.csv` | Dataset with 5,000 student records and 13 columns (12 features + target `Mental_Health_Score`). |
| `ML_Project.ipynb` | Exploratory data analysis, data cleaning, feature engineering, preprocessing pipeline, model comparison, hyperparameter tuning, and model export. |
| `Mental_Health_Model.pkl` | Serialized `scikit-learn` pipeline (`ColumnTransformer` + default `RandomForestRegressor`, ~25.7 MB). |
| `main.py` | FastAPI backend serving `GET /` and `POST /predict` with Pydantic request/response validation and CORS enabled (`*`). |
| `requirements.txt` | Python dependencies (`fastapi`, `uvicorn`, `pydantic`, `joblib`, `pandas`, `scikit-learn`). |
| `index.html` | Single-page frontend UI (*Mental Health Signal — Student Wellness Analytics*) with a 12-field form and semicircular SVG score gauge. |
| `style.css` | Styling and responsive layout using Fraunces, Inter, and JetBrains Mono fonts. |
| `script.js` | Client-side validation, API calls to the FastAPI backend, gauge animation, and score band display. |
| `ML Project.html` | Companion visual build guide (*ML → API → Web — Build Blueprint*) covering ML build, FastAPI, Pydantic, frontend, and Render deployment. |
| `.vscode/settings.json` | Local VS Code Python environment setting. |
| `__pycache__/` | Committed Python bytecode cache files. |

---

## Dataset Overview

- **File:** `Student Social Media And Mental Health Impact.csv`
- **Size:** 5,000 rows × 13 columns (0 missing values, 2 duplicate rows dropped in the notebook before modeling)
- **Target:** `Mental_Health_Score` (`float`, min `3.6`, max `9.4`, mean `6.23`)

| Feature | Type | Range / Values |
| --- | --- | --- |
| `Age` | Numeric (`int`) | `18–24` in dataset (API accepts `10–100`) |
| `Gender` | Categorical | `Male`, `Female` |
| `Country` | Categorical | 111 unique values (grouped into top 10 incl. `Other` as `Grouped_country`) |
| `Academic_Level` | Categorical | `High School`, `Undergraduate`, `Graduate` |
| `Most_Used_Platform` | Categorical | `Instagram`, `TikTok`, `Facebook`, `LinkedIn`, `YouTube`, `Twitter`, `Snapchat`, `WhatsApp`, `LINE`, `VKontakte`, `KakaoTalk`, `WeChat` |
| `Purpose_Of_Use` | Categorical | `Entertainment`, `Education`, `Networking`, `News` |
| `Avg_Daily_Usage_Hours` | Numeric (`float`) | `1.0–8.8` in dataset (API accepts `0–24`) |
| `Daily_Unlocks` | Numeric (`int`) | `62–273` in dataset (API accepts `>= 0`) |
| `Study_Hours` | Numeric (`float`) | `0.3–8.3` in dataset (API accepts `0–24`) |
| `Physical_Activity_Hours` | Numeric (`float`) | `-0.4–4.1` in raw CSV; clipped to `>= 0` during cleaning (API accepts `0–24`) |
| `Sleep_Hours_Per_Night` | Numeric (`float`) | `3.6–9.9` in dataset (API accepts `0–24`) |
| `Stress_Level` | Ordinal | `Low` < `Medium` < `High` < `Very High` |

---

## Machine Learning Pipeline (`ML_Project.ipynb`)

1. **Data Cleaning**
   - Drops 2 duplicate rows (`4,998` rows remaining).
   - Clips impossible negative values in `Physical_Activity_Hours` (`min = -0.4`) to `0`.
2. **Feature Engineering**
   - Creates `Grouped_country` keeping the top 10 most frequent values (`Other`, `India`, `USA`, `Canada`, `Australia`, `UK`, `Germany`, `Mexico`, `Turkey`, `France`) and mapping all other countries to `Other`.
3. **Train / Test Split**
   - `train_test_split(X, y, test_size=0.30, random_state=42)` (70% train / 30% test).
4. **Preprocessing (`ColumnTransformer`)**
   - `Study_Hours`: `FunctionTransformer(np.log1p)` → `StandardScaler()`
   - Other numeric features (`Age`, `Avg_Daily_Usage_Hours`, `Daily_Unlocks`, `Physical_Activity_Hours`, `Sleep_Hours_Per_Night`): `StandardScaler()`
   - `Stress_Level`: `OrdinalEncoder(categories=[['Low', 'Medium', 'High', 'Very High']])`
   - Nominal features (`Gender`, `Academic_Level`, `Most_Used_Platform`, `Purpose_Of_Use`, `Grouped_country`): `OneHotEncoder(handle_unknown='ignore')`
5. **Models & Evaluation (on the 30% test set)**

| Model | Test R² | Train R² | MAE | RMSE |
| --- | :---: | :---: | :---: | :---: |
| Linear Regression | `0.7398` | `0.7237` | `0.5362` | `0.6760` |
| **Random Forest (default)** *(saved)* | **`0.8776`** | `0.9808` | **`0.3472`** | **`0.4637`** |
| Random Forest (tuned via `RandomizedSearchCV`) | `0.8650` | `0.9547` | `0.3689` | `0.4869` |

- Tuned hyperparameters searched (`n_iter=15`, `cv=5`, `scoring='r2'`): best found was `n_estimators=200`, `max_depth=15`, `min_samples_split=5`, `min_samples_leaf=2`.
- The default `RandomForestRegressor` pipeline (`rf_pipeline`) outperformed the tuned search on the held-out test set and is exported to `Mental_Health_Model.pkl`.

---

## API Reference (`main.py`)

### `GET /`

Health/welcome endpoint.

```json
["Welcome to Sheryians AI School Guys"]
```

### `POST /predict`

Accepts a JSON payload validated by the `StudentData` Pydantic model and returns a predicted score rounded to 2 decimal places.

**Request Body:**

```json
{
  "age": 21,
  "gender": "Male",
  "country": "India",
  "academic_level": "Undergraduate",
  "most_used_platform": "Instagram",
  "purpose_of_use": "Entertainment",
  "avg_daily_usage_hours": 4.5,
  "daily_unlocks": 120,
  "study_hours": 3.5,
  "physical_activity_hours": 1.0,
  "sleep_hours_per_night": 7.0,
  "stress_level": "Medium"
}
```

**Response (`200 OK`):**

```json
{
  "predicted_mental_health_score": 6.54
}
```

*(Example score value shown for illustration of response format.)*

**Example `curl`:**

```bash
curl -X POST http://127.0.0.1:2200/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 21,
    "gender": "Male",
    "country": "India",
    "academic_level": "Undergraduate",
    "most_used_platform": "Instagram",
    "purpose_of_use": "Entertainment",
    "avg_daily_usage_hours": 4.5,
    "daily_unlocks": 120,
    "study_hours": 3.5,
    "physical_activity_hours": 1.0,
    "sleep_hours_per_night": 7.0,
    "stress_level": "Medium"
  }'
```

FastAPI also exposes interactive docs automatically at `/docs` (Swagger UI) and `/redoc`.

---

## Running Locally

### 1. Install Dependencies

```bash
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Start the Backend API

```bash
uvicorn main:app --port 2200 --reload
```

- API base URL: `http://127.0.0.1:2200`
- Interactive docs: `http://127.0.0.1:2200/docs`

### 3. Open the Frontend

By default, `script.js` points to the deployed Render backend:

```js
const API_BASE = "https://mansik-santulan-score.onrender.com";
```

To test against your local backend, temporarily change `API_BASE` in `script.js` to `"http://127.0.0.1:2200"`, then open `index.html` in a browser (or serve it with `python -m http.server`).

**Score Bands Displayed in the UI:**
- `< 4.0` — *Signal: strained*
- `4.0 – 6.99` — *Signal: balanced*
- `>= 7.0` — *Signal: strong*

---

## Notes & Known Quirks

- **Minor HTML/JS issues:**
  - `index.html` line 11 has a stray `S` right after `</head>`.
  - `script.js` queries `#error-label`, which is not present in `index.html`; triggering an error state will fail when setting `errorLabelEl.textContent`.
- **Notebook markdown vs. code:**
  - Cell 8 notes *"Zero duplicate rows"*, while `df.duplicated().sum()` actually returns `2` (both are removed in cell 36).
  - Cell 48 mentions an *80/20* split, while cell 49 executes `test_size=0.30` (70/30 split).
- **Dependency pinning:** Versions in `requirements.txt` are unpinned. In `ML_Project.ipynb`, `Mental_Health_Model.pkl` was saved before cell 68 upgraded `scikit-learn` from `1.6.1` to `1.9.0`. If you hit unpickling warnings or incompatibilities, align your installed `scikit-learn` version with the training environment (`1.6.1`) or retrain/re-export the pipeline from `ML_Project.ipynb`.
- **API `input_row`:** `main.py` passes `Country` along with `Grouped_country`; the saved pipeline only consumes `Grouped_country` (plus the other 11 feature columns).

---

## Contributors & Credits

- **Original Project Author:** [tanishq-latent](https://github.com/tanishq-latent) — ML model, FastAPI backend, frontend, and original commit history ([tanishq-latent/Mental-Health-Score](https://github.com/tanishq-latent/Mental-Health-Score)).
- **Documentation & Maintenance:** [Rahul Kumar (@jkrahu2005)](https://github.com/jkrahu2005) — comprehensive `README.md` documentation and repository maintenance.
