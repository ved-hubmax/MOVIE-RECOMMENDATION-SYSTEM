"""Exploratory Data Analysis (EDA) module for the Netflix Movie Recommendation System.

Analyzes:
1. Rating distributions (1-5 stars)
2. User behavior (activity distribution and user mean ratings)
3. Movie popularity (most-rated movies and long-tail distribution)
4. Genre-wise trends (rating volume and average rating by genre)
5. Temporal trends (yearly rating volume and average rating)
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


DEFAULT_EDA_DIR = Path("visuals")


def _configure_style() -> None:
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )


def plot_rating_distribution(ratings_df: pd.DataFrame, out_dir: Path) -> pd.Series:
    """Plot overall rating distribution (1 to 5)."""
    counts = ratings_df["rating"].value_counts().sort_index()
    pcts = counts / counts.sum() * 100

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(counts.index.astype(str), counts.values, color=sns.color_palette("viridis", len(counts)))
    for bar, cnt, pct in zip(bars, counts.values, pcts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{cnt:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_title("Distribution of Movie Ratings (1–5 Stars)")
    ax.set_xlabel("Rating")
    ax.set_ylabel("Number of Ratings")
    ax.set_ylim(0, counts.max() * 1.15)
    fig.tight_layout()
    fig.savefig(out_dir / "rating_distribution.png")
    plt.close(fig)
    return counts


def plot_user_behavior(ratings_df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Analyze and plot user rating counts and per-user average ratings."""
    user_stats = (
        ratings_df.groupby("user_id", sort=False)["rating"]
        .agg(rating_count="count", avg_rating="mean")
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].hist(
        user_stats["rating_count"],
        bins=50,
        log=True,
        color="#2a9d8f",
        edgecolor="white",
    )
    axes[0].set_title("User Activity Distribution (Log Scale)")
    axes[0].set_xlabel("Ratings per User")
    axes[0].set_ylabel("Number of Users (log)")

    axes[1].hist(
        user_stats["avg_rating"],
        bins=40,
        color="#e76f51",
        edgecolor="white",
    )
    axes[1].axvline(
        user_stats["avg_rating"].mean(),
        color="black",
        linestyle="--",
        label=f"Mean: {user_stats['avg_rating'].mean():.2f}",
    )
    axes[1].set_title("Average Rating per User")
    axes[1].set_xlabel("Mean User Rating")
    axes[1].set_ylabel("Number of Users")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_dir / "user_behavior.png")
    plt.close(fig)
    return user_stats


def plot_movie_popularity(
    ratings_df: pd.DataFrame,
    movies_df: pd.DataFrame,
    out_dir: Path,
    top_n: int = 15,
) -> pd.DataFrame:
    """Analyze movie popularity and plot top-N most-rated movies."""
    movie_stats = (
        ratings_df.groupby("movie_id", sort=False)["rating"]
        .agg(rating_count="count", avg_rating="mean")
        .reset_index()
        .merge(movies_df[["movie_id", "title", "genres"]], on="movie_id", how="left")
    )
    movie_stats["title"] = movie_stats["title"].fillna(
        "Movie ID " + movie_stats["movie_id"].astype(str)
    )

    top_movies = movie_stats.nlargest(top_n, "rating_count").iloc[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    axes[0].hist(
        movie_stats["rating_count"],
        bins=50,
        log=True,
        color="#457b9d",
        edgecolor="white",
    )
    axes[0].set_title("Movie Popularity Long-Tail Distribution")
    axes[0].set_xlabel("Ratings per Movie")
    axes[0].set_ylabel("Number of Movies (log)")

    bars = axes[1].barh(
        top_movies["title"].str.slice(0, 35),
        top_movies["rating_count"],
        color="#e63946",
    )
    for bar, avg in zip(bars, top_movies["avg_rating"]):
        axes[1].text(
            bar.get_width(),
            bar.get_y() + bar.get_height() / 2,
            f" {avg:.2f}/5",
            va="center",
            fontsize=8,
        )
    axes[1].set_title(f"Top {top_n} Most-Rated Movies")
    axes[1].set_xlabel("Number of Ratings")
    axes[1].set_xlim(0, top_movies["rating_count"].max() * 1.15)

    fig.tight_layout()
    fig.savefig(out_dir / "movie_popularity.png")
    plt.close(fig)
    return movie_stats


def plot_movie_rating_comparison(
    movie_stats: pd.DataFrame,
    out_dir: Path,
    min_ratings: int = 5000,
    top_n: int = 15,
) -> None:
    """Compare highest-rated vs lowest-rated popular movies using bar plots."""
    popular = movie_stats[movie_stats["rating_count"] >= min_ratings].copy()
    if popular.empty:
        popular = movie_stats.copy()

    overall_mean = float(
        (movie_stats["avg_rating"] * movie_stats["rating_count"]).sum()
        / movie_stats["rating_count"].sum()
    )

    highest = popular.nlargest(top_n, "avg_rating").iloc[::-1]
    lowest = popular.nsmallest(top_n, "avg_rating").iloc[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    bars_hi = axes[0].barh(
        highest["title"].str.slice(0, 34),
        highest["avg_rating"],
        color="#2a9d8f",
    )
    axes[0].axvline(overall_mean, color="#264653", linestyle="--", label=f"Overall Mean ({overall_mean:.2f})")
    for bar, val in zip(bars_hi, highest["avg_rating"]):
        axes[0].text(val + 0.02, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=8)
    axes[0].set_title(f"Top {top_n} Highest-Rated Movies (>= {min_ratings:,} ratings)")
    axes[0].set_xlabel("Average Rating (1–5)")
    axes[0].set_xlim(1.0, 5.1)
    axes[0].legend(loc="lower right")

    bars_lo = axes[1].barh(
        lowest["title"].str.slice(0, 34),
        lowest["avg_rating"],
        color="#e76f51",
    )
    axes[1].axvline(overall_mean, color="#264653", linestyle="--", label=f"Overall Mean ({overall_mean:.2f})")
    for bar, val in zip(bars_lo, lowest["avg_rating"]):
        axes[1].text(val + 0.02, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=8)
    axes[1].set_title(f"Top {top_n} Lowest-Rated Movies (>= {min_ratings:,} ratings)")
    axes[1].set_xlabel("Average Rating (1–5)")
    axes[1].set_xlim(1.0, 5.1)
    axes[1].legend(loc="lower right")

    fig.suptitle("Movie Rating Comparison Across Popular Titles", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "movie_rating_comparison.png")
    plt.close(fig)


def plot_genre_trends(
    movie_stats: pd.DataFrame,
    out_dir: Path,
) -> pd.DataFrame:
    """Compute and plot genre-wise rating volume and weighted average rating."""
    genre_df = movie_stats.dropna(subset=["genres"]).copy()
    genre_df["genre"] = genre_df["genres"].str.split("|")
    genre_df = genre_df.explode("genre")
    genre_df = genre_df[genre_df["genre"] != "(no genres listed)"]
    genre_df["rating_sum"] = genre_df["rating_count"] * genre_df["avg_rating"]

    genre_summary = (
        genre_df.groupby("genre", as_index=False)
        .agg(
            movie_count=("movie_id", "nunique"),
            total_ratings=("rating_count", "sum"),
            total_score=("rating_sum", "sum"),
        )
    )
    genre_summary["weighted_avg_rating"] = (
        genre_summary["total_score"] / genre_summary["total_ratings"]
    )
    genre_summary = genre_summary.sort_values("total_ratings", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    axes[0].barh(genre_summary["genre"], genre_summary["total_ratings"], color="#264653")
    axes[0].set_title("Total Ratings by Genre")
    axes[0].set_xlabel("Number of Ratings")

    by_avg = genre_summary.sort_values("weighted_avg_rating", ascending=True)
    axes[1].barh(by_avg["genre"], by_avg["weighted_avg_rating"], color="#f4a261")
    axes[1].set_title("Weighted Average Rating by Genre")
    axes[1].set_xlabel("Average Rating")
    axes[1].set_xlim(
        max(1.0, by_avg["weighted_avg_rating"].min() - 0.3),
        min(5.0, by_avg["weighted_avg_rating"].max() + 0.2),
    )

    fig.tight_layout()
    fig.savefig(out_dir / "genre_trends.png")
    plt.close(fig)
    return genre_summary.sort_values("total_ratings", ascending=False)


def plot_temporal_trends(ratings_df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Plot yearly rating volume and average rating trends."""
    years = ratings_df["date"].str.slice(0, 4).astype(np.int16)
    yearly = (
        ratings_df.assign(year=years)
        .groupby("year", as_index=False)["rating"]
        .agg(rating_count="count", avg_rating="mean")
        .sort_values("year")
    )

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.bar(yearly["year"], yearly["rating_count"], color="#a8dadc", label="Rating Count")
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Number of Ratings", color="#1d3557")
    ax1.tick_params(axis="y", labelcolor="#1d3557")

    ax2 = ax1.twinx()
    ax2.plot(
        yearly["year"],
        yearly["avg_rating"],
        color="#e63946",
        marker="o",
        linewidth=2,
        label="Avg Rating",
    )
    ax2.set_ylabel("Average Rating", color="#e63946")
    ax2.tick_params(axis="y", labelcolor="#e63946")
    ax2.set_ylim(2.5, 4.5)

    plt.title("Yearly Rating Volume and Average Rating Trend")
    fig.tight_layout()
    fig.savefig(out_dir / "temporal_trends.png")
    plt.close(fig)
    return yearly


def run_eda(
    ratings_df: pd.DataFrame,
    movies_df: pd.DataFrame,
    output_dir: str | Path = DEFAULT_EDA_DIR,
) -> dict[str, object]:
    """Execute full EDA suite, save visualizations, and write summary report."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _configure_style()

    print("[eda] Generating rating distribution plot...")
    rating_counts = plot_rating_distribution(ratings_df, out_dir)

    print("[eda] Generating user behavior plot...")
    user_stats = plot_user_behavior(ratings_df, out_dir)

    print("[eda] Generating movie popularity plot...")
    movie_stats = plot_movie_popularity(ratings_df, movies_df, out_dir)

    print("[eda] Generating movie rating comparison plot...")
    plot_movie_rating_comparison(movie_stats, out_dir)

    print("[eda] Generating genre trends plot...")
    genre_summary = plot_genre_trends(movie_stats, out_dir)

    print("[eda] Generating temporal trends plot...")
    yearly = plot_temporal_trends(ratings_df, out_dir)

    n_ratings = len(ratings_df)
    n_users = len(user_stats)
    n_movies = len(movie_stats)
    mean_rating = float(ratings_df["rating"].mean())
    std_rating = float(ratings_df["rating"].std())

    summary_lines = [
        "=== NETFLIX MOVIE RECOMMENDATION SYSTEM - EDA SUMMARY ===",
        f"Total Ratings        : {n_ratings:,}",
        f"Unique Users         : {n_users:,}",
        f"Unique Movies (rated): {n_movies:,}",
        f"Overall Mean Rating  : {mean_rating:.4f} (std = {std_rating:.4f})",
        f"Ratings per User     : median={user_stats['rating_count'].median():.0f}, "
        f"mean={user_stats['rating_count'].mean():.1f}, max={user_stats['rating_count'].max():,}",
        f"Ratings per Movie    : median={movie_stats['rating_count'].median():.0f}, "
        f"mean={movie_stats['rating_count'].mean():.1f}, max={movie_stats['rating_count'].max():,}",
        "",
        "Top 5 Genres by Rating Volume:",
    ]
    for _, row in genre_summary.head(5).iterrows():
        summary_lines.append(
            f"  - {row['genre']:<15} | ratings={int(row['total_ratings']):>10,} | "
            f"avg={row['weighted_avg_rating']:.3f}"
        )

    summary_lines.append("")
    summary_lines.append("Top 5 Most-Rated Movies:")
    for _, row in movie_stats.nlargest(5, "rating_count").iterrows():
        summary_lines.append(
            f"  - {row['title'][:45]:<45} | ratings={int(row['rating_count']):>8,} | "
            f"avg={row['avg_rating']:.3f}"
        )

    summary_text = "\n".join(summary_lines)
    (out_dir / "eda_summary.txt").write_text(summary_text, encoding="utf-8")
    print(f"[eda] Saved EDA plots & summary to {out_dir}")
    print(summary_text)

    return {
        "n_ratings": n_ratings,
        "n_users": n_users,
        "n_movies": n_movies,
        "mean_rating": mean_rating,
        "rating_counts": rating_counts,
        "genre_summary": genre_summary,
        "yearly": yearly,
    }


def plot_svd_evaluation(
    rmse: float,
    mae: float,
    baseline_rmse: float,
    baseline_mae: float,
    output_dir: str | Path = DEFAULT_EDA_DIR,
) -> Path:
    """Save a bar chart comparing SVD model vs Baseline RMSE and MAE."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _configure_style()

    metrics_names = ["RMSE", "MAE"]
    baseline_vals = [baseline_rmse, baseline_mae]
    svd_vals = [rmse, mae]

    x = np.arange(len(metrics_names))
    width = 0.34

    fig, ax = plt.subplots(figsize=(7, 5))
    b1 = ax.bar(x - width / 2, baseline_vals, width, label="Baseline (Global Mean)", color="#a8dadc")
    b2 = ax.bar(x + width / 2, svd_vals, width, label="SVD Model", color="#1d3557")

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.4f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names)
    ax.set_ylabel("Error (Lower is Better)")
    ax.set_title("SVD Model vs Baseline Evaluation Metrics")
    ax.set_ylim(0, max(baseline_vals) * 1.2)
    ax.legend()
    fig.tight_layout()

    out_path = out_dir / "svd_evaluation_comparison.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
