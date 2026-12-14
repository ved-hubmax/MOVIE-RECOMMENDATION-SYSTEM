"""Main entry point for the Netflix Movie Recommendation System Capstone Project.

Runs the end-to-end pipeline:
1. Preprocess raw Netflix Prize ratings (colon-delimited movie headers) & movies.csv
2. Perform Exploratory Data Analysis (EDA) and save visualizations
3. Train and evaluate the SVD collaborative filtering model (RMSE & MAE)
4. Generate personalized Top-N movie recommendations for a user
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.eda import DEFAULT_EDA_DIR, plot_svd_evaluation, run_eda
from src.model import (
    DEFAULT_MODEL_PATH,
    SVDRecommender,
    train_test_split_ratings,
)
from src.preprocess import (
    filter_active_interactions,
    run_preprocessing,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Netflix Movie Recommendation System (SVD Collaborative Filtering)"
    )
    parser.add_argument(
        "--force-preprocess",
        action="store_true",
        help="Re-parse raw combined_data_1.txt even if cached parquet exists.",
    )
    parser.add_argument(
        "--skip-eda",
        action="store_true",
        help="Skip EDA chart generation.",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Retrain SVD model even if a saved model already exists.",
    )
    parser.add_argument(
        "--min-movie-ratings",
        type=int,
        default=1000,
        help="Minimum ratings per movie for SVD training (default: 1000).",
    )
    parser.add_argument(
        "--min-user-ratings",
        type=int,
        default=150,
        help="Minimum ratings per user for SVD training (default: 150).",
    )
    parser.add_argument(
        "--factors",
        type=int,
        default=32,
        help="Number of SVD latent factors (default: 32).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Number of training epochs (default: 20).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.05,
        help="Adam learning rate (default: 0.05).",
    )
    parser.add_argument(
        "--reg",
        type=float,
        default=0.02,
        help="L2 regularization strength (default: 0.02).",
    )
    parser.add_argument(
        "--user-id",
        type=int,
        default=None,
        help="User ID to generate recommendations for (defaults to an active sample user).",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=10,
        help="Number of recommended movies to display (default: 10).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # 1. Preprocessing
    ratings_df, movies_df = run_preprocessing(force=args.force_preprocess)

    # 2. Exploratory Data Analysis
    if not args.skip_eda:
        run_eda(ratings_df, movies_df, output_dir=DEFAULT_EDA_DIR)

    # 3. Prepare dense subset for Collaborative Filtering (SVD)
    filtered_df = filter_active_interactions(
        ratings_df,
        min_movie_ratings=args.min_movie_ratings,
        min_user_ratings=args.min_user_ratings,
    )
    train_df, test_df = train_test_split_ratings(filtered_df, test_size=0.2, random_state=42)

    # 4. Train or Load SVD Model
    model_path = Path(DEFAULT_MODEL_PATH)
    if model_path.exists() and not args.retrain:
        print(f"[main] Loading cached SVD model from {model_path}")
        model = SVDRecommender.load(model_path)
    else:
        model = SVDRecommender(
            n_factors=args.factors,
            n_epochs=args.epochs,
            lr=args.lr,
            reg=args.reg,
        )
        model.fit(train_df, val_df=test_df, verbose=True)
        model.save(model_path)

    # 5. Evaluate on Held-Out Test Set
    metrics = model.evaluate(test_df)
    print("\n=== SVD MODEL EVALUATION (TEST SET) ===")
    print(f"SVD RMSE      : {metrics.rmse:.4f}  (Baseline RMSE: {metrics.baseline_rmse:.4f})")
    print(f"SVD MAE       : {metrics.mae:.4f}  (Baseline MAE : {metrics.baseline_mae:.4f})")
    eval_plot_path = plot_svd_evaluation(
        rmse=metrics.rmse,
        mae=metrics.mae,
        baseline_rmse=metrics.baseline_rmse,
        baseline_mae=metrics.baseline_mae,
        output_dir=DEFAULT_EDA_DIR,
    )
    print(f"[main] Saved SVD evaluation comparison chart to {eval_plot_path}")

    # 6. Personalized Recommendations
    target_user = args.user_id
    if target_user is None:
        # Pick a representative active user from the trained model
        target_user = int(next(iter(model.user_to_idx.keys())))

    user_history = ratings_df[ratings_df["user_id"] == target_user]
    rated_movies = set(user_history["movie_id"].tolist())

    print(f"\n=== USER {target_user} TOP-5 PREVIOUSLY RATED MOVIES ===")
    top_history = (
        user_history.sort_values(["rating", "date"], ascending=[False, False])
        .head(5)
        .merge(movies_df[["movie_id", "title", "genres"]], on="movie_id", how="left")
    )
    print(top_history[["movie_id", "title", "genres", "rating"]].to_string(index=False))

    recs = model.recommend_for_user(
        user_id=target_user,
        movies_df=movies_df,
        rated_movie_ids=rated_movies,
        top_n=args.top_n,
    )
    print(f"\n=== TOP {args.top_n} SVD RECOMMENDATIONS FOR USER {target_user} ===")
    print(recs.to_string(index=False))


if __name__ == "__main__":
    main()
