# Netflix Movie Recommendation System — User Manual

Welcome to the **Netflix Movie Recommendation System** capstone project. This guide explains how to set up, run, and customize the pipeline, as well as how to interpret its outputs and visualizations.

---

## 1. Project Structure

```text
CAPSTONE - NETFLIX MOVIE RECOMENTATION SYSTEM/
├── data/
│   ├── combined_data_1.txt          # Raw Netflix Prize ratings (movie_id: header format)
│   ├── movies.csv                   # Movie metadata (movieId, title, genres)
│   └── processed/                   # Auto-generated Parquet cache (ratings.parquet, movies.parquet)
├── src/
│   ├── __init__.py
│   ├── preprocess.py                # Raw data parser, metadata loader, active-user/movie filter
│   ├── eda.py                       # Exploratory Data Analysis & visual chart generator
│   └── model.py                     # FunkSVD collaborative filtering model, evaluator, recommender
├── visuals/                         # Generated EDA & evaluation charts (.png) + eda_summary.txt
├── outputs/
│   └── models/
│       └── svd_model.npz            # Saved trained SVD model weights & ID mappings
├── user_manual/
│   └── USER_MANUAL.md               # This user manual
├── main.py                          # Main CLI entry point
└── requirements.txt                 # Python package dependencies
```

---

## 2. Prerequisites & Installation

- **Python**: Python 3.10+ (tested on Python 3.13)
- **Install dependencies** from the project root:

```powershell
pip install -r requirements.txt
```

---

## 3. Dataset Format

Place the two dataset files inside the `data/` folder:
1. `data/combined_data_1.txt` — Raw ratings where lines ending with `:` (e.g. `1:`) indicate the `movie_id`, followed by `user_id,rating,date` lines.
2. `data/movies.csv` — Movie titles and pipe-separated genres (`movieId,title,genres`).

> **Note on Caching:** On the first run, `src/preprocess.py` parses `combined_data_1.txt` (~24M ratings) into `data/processed/ratings.parquet`. Subsequent runs reuse the cached Parquet file automatically for fast startup (~1 second).

---

## 4. Running the System

### A. Run the Full Pipeline
Runs preprocessing, generates all charts in `visuals/`, trains (or loads) the SVD model, prints evaluation metrics, and shows Top-10 recommendations for a sample user:

```powershell
python main.py
```

### B. Get Recommendations for a Specific User
Skip regenerating EDA charts and query recommendations using the cached SVD model:

```powershell
python main.py --skip-eda --user-id 7 --top-n 10
```

### C. Retrain the SVD Model with Custom Parameters
Force model retraining with your own latent factors, epochs, learning rate, or regularization:

```powershell
python main.py --skip-eda --retrain --factors 64 --epochs 25 --lr 0.05 --reg 0.02
```

### D. Re-parse Raw Dataset from Scratch
If you replace `data/combined_data_1.txt` or `data/movies.csv`, rebuild the Parquet cache:

```powershell
python main.py --force-preprocess --retrain
```

---

## 5. CLI Options Reference (`main.py`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--force-preprocess` | `False` | Re-parse raw `combined_data_1.txt` and `movies.csv` even if Parquet cache exists |
| `--skip-eda` | `False` | Skip generating EDA plots in `visuals/` |
| `--retrain` | `False` | Retrain the SVD model even if `outputs/models/svd_model.npz` exists |
| `--min-movie-ratings` | `1000` | Minimum ratings a movie must have to be included in SVD training |
| `--min-user-ratings` | `150` | Minimum ratings a user must have to be included in SVD training |
| `--factors` | `32` | Number of SVD latent factors |
| `--epochs` | `20` | Number of training epochs |
| `--lr` | `0.05` | Adam optimizer learning rate |
| `--reg` | `0.02` | L2 regularization strength |
| `--user-id` | `None` | Target `user_id` for recommendations (defaults to a sample active user) |
| `--top-n` | `10` | Number of recommended movies to display |

---

## 6. Understanding the Outputs

### Visuals (`visuals/` folder)
- **`movie_rating_comparison.png`** — Compares the Top 15 highest-rated vs. Top 15 lowest-rated popular movies ($\ge 5{,}000$ ratings) against the overall average rating.
- **`movie_popularity.png`** — Shows the long-tail rating distribution and the Top 15 most-rated movies.
- **`rating_distribution.png`** — Shows the count and percentage of 1–5 star ratings.
- **`genre_trends.png`** — Compares total rating volume and weighted average rating across genres.
- **`user_behavior.png`** — Shows how many ratings users submit and their average rating distribution.
- **`temporal_trends.png`** — Shows yearly rating volume and average rating over time.
- **`svd_evaluation_comparison.png`** — Compares **SVD Model** vs. **Baseline (Global Mean)** on test-set **RMSE** and **MAE**.
- **`eda_summary.txt`** — Plain-text summary of dataset statistics, top genres, and top movies.

### Evaluation Metrics
- **RMSE (Root Mean Squared Error)**: Penalizes larger rating prediction errors more heavily (`0.8549` vs. `1.0693` baseline).
- **MAE (Mean Absolute Error)**: Average absolute difference between predicted and actual ratings (`0.6637` vs. `0.8994` baseline).

---

## 7. Troubleshooting

- **`KeyError: User ID ... was not seen during model training`**:
  The user had fewer than `--min-user-ratings` (default `150`) ratings in the filtered training set. Either query an active user ID or lower `--min-user-ratings` and retrain with `--retrain`.
- **Slow first run**:
  Parsing 24 million lines from `combined_data_1.txt` takes ~55 seconds once. Every run after that uses `data/processed/ratings.parquet` and finishes in seconds.
