# Netflix Movie Recommendation System

A collaborative filtering **Movie Recommendation System** built on the Netflix Prize dataset using **Singular Value Decomposition (SVD / FunkSVD)** with user and item biases, complete with Exploratory Data Analysis (EDA) visualizations and a CLI pipeline.

---

## Key Features

- **Streaming Data Preprocessing** ([src/preprocess.py](src/preprocess.py)): Parses the raw colon-delimited Netflix ratings file (`24,053,764` ratings across `4,499` movies and `470,758` users) into a fast Parquet cache (`data/processed/`), and cleans `movies.csv` metadata.
- **Exploratory Data Analysis** ([src/eda.py](src/eda.py)): Generates rating distribution, user behavior, movie popularity, movie rating comparison, genre-wise trend, and temporal trend charts in [`visuals/`](visuals/).
- **SVD Recommendation Engine** ([src/model.py](src/model.py)): Implements regularized FunkSVD with biases trained via sparse-matrix Adam optimization, evaluates against a global-mean baseline using **RMSE** and **MAE**, and generates personalized Top-N unseen movie recommendations.
- **User Manual**: Detailed setup and CLI documentation in [`user_manual/USER_MANUAL.md`](user_manual/USER_MANUAL.md).

---

## Results Summary

- **Dataset**: `24,053,764` ratings | `470,758` users | `4,499` rated movies | Mean rating `3.5996` (`std = 1.0861`)
- **SVD Evaluation** (`32` latent factors, `20` epochs, `8,503,959` active interactions, 80/20 split):
  - **SVD RMSE**: `0.8549` (Baseline RMSE: `1.0693`)
  - **SVD MAE**: `0.6637` (Baseline MAE: `0.8994`)

---

## Project Structure

```text
├── main.py                  # Main CLI pipeline runner
├── requirements.txt         # Python dependencies
├── README.md
├── LICENSE
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── preprocess.py        # Raw Netflix parser & metadata loader
│   ├── eda.py               # EDA analysis & chart generation
│   └── model.py             # FunkSVD model, evaluation & recommender
├── visuals/                 # Generated EDA & evaluation plots (.png) + eda_summary.txt
├── user_manual/
│   └── USER_MANUAL.md       # Step-by-step usage guide
├── data/                    # (Git-ignored) Raw & processed dataset files
└── outputs/                 # (Git-ignored) Saved model weights (.npz)
```

---

## Quick Start

1. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

2. **Add dataset files** into `data/`:
   - `data/combined_data_1.txt`
   - `data/movies.csv`

3. **Run the full pipeline**:
   ```powershell
   python main.py
   ```

4. **Query recommendations for a specific user** (using cached data & model):
   ```powershell
   python main.py --skip-eda --user-id 7 --top-n 10
   ```

For all CLI flags and troubleshooting, see [`user_manual/USER_MANUAL.md`](user_manual/USER_MANUAL.md).

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
