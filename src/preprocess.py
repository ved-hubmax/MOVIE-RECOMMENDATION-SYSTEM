"""Data preprocessing module for the Netflix Prize dataset.

Transforms the raw Netflix ratings file (where movie IDs are denoted by lines
ending with ':') into a structured Parquet dataset and merges movie metadata
and genres from movies.csv.
"""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


DEFAULT_RAW_RATINGS = Path("data/combined_data_1.txt")
DEFAULT_MOVIES_CSV = Path("data/movies.csv")
DEFAULT_PROCESSED_DIR = Path("data/processed")
DEFAULT_RATINGS_PARQUET = DEFAULT_PROCESSED_DIR / "ratings.parquet"
DEFAULT_MOVIES_PARQUET = DEFAULT_PROCESSED_DIR / "movies.parquet"


def parse_netflix_ratings(
    raw_path: str | Path = DEFAULT_RAW_RATINGS,
    output_path: str | Path = DEFAULT_RATINGS_PARQUET,
    chunk_size: int = 1_000_000,
    force: bool = False,
) -> Path:
    """Parse raw Netflix ratings text file into a structured Parquet file.

    In the raw file, lines ending with ':' denote the Movie ID for all
    subsequent rating lines ('UserID,Rating,Date') until the next ':' line.
    """
    raw_path = Path(raw_path)
    output_path = Path(output_path)

    if output_path.exists() and not force:
        print(f"[preprocess] Using cached ratings parquet: {output_path}")
        return output_path

    if not raw_path.exists():
        raise FileNotFoundError(f"Raw ratings file not found: {raw_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    schema = pa.schema(
        [
            ("user_id", pa.int32()),
            ("movie_id", pa.int32()),
            ("rating", pa.int8()),
            ("date", pa.string()),
        ]
    )

    user_ids: list[int] = []
    movie_ids: list[int] = []
    ratings: list[int] = []
    dates: list[str] = []

    current_movie_id = -1
    total_rows = 0
    total_movies = 0

    print(f"[preprocess] Parsing {raw_path} ...")
    writer = pq.ParquetWriter(output_path, schema, compression="snappy")
    try:
        with open(raw_path, "r", encoding="latin-1") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line.endswith(":"):
                    current_movie_id = int(line[:-1])
                    total_movies += 1
                    continue

                uid_str, rating_str, date_str = line.split(",")
                user_ids.append(int(uid_str))
                movie_ids.append(current_movie_id)
                ratings.append(int(rating_str))
                dates.append(date_str)

                if len(user_ids) >= chunk_size:
                    table = pa.table(
                        {
                            "user_id": pa.array(user_ids, type=pa.int32()),
                            "movie_id": pa.array(movie_ids, type=pa.int32()),
                            "rating": pa.array(ratings, type=pa.int8()),
                            "date": pa.array(dates, type=pa.string()),
                        },
                        schema=schema,
                    )
                    writer.write_table(table)
                    total_rows += len(user_ids)
                    user_ids.clear()
                    movie_ids.clear()
                    ratings.clear()
                    dates.clear()
                    print(f"[preprocess]   processed {total_rows:,} ratings...")

        if user_ids:
            table = pa.table(
                {
                    "user_id": pa.array(user_ids, type=pa.int32()),
                    "movie_id": pa.array(movie_ids, type=pa.int32()),
                    "rating": pa.array(ratings, type=pa.int8()),
                    "date": pa.array(dates, type=pa.string()),
                },
                schema=schema,
            )
            writer.write_table(table)
            total_rows += len(user_ids)
    finally:
        writer.close()

    print(
        f"[preprocess] Saved {total_rows:,} ratings across {total_movies:,} movies "
        f"to {output_path}"
    )
    return output_path


def load_movies(
    movies_csv: str | Path = DEFAULT_MOVIES_CSV,
    output_path: str | Path = DEFAULT_MOVIES_PARQUET,
    force: bool = False,
) -> pd.DataFrame:
    """Load and clean movies.csv (movieId, title, genres)."""
    movies_csv = Path(movies_csv)
    output_path = Path(output_path)

    if output_path.exists() and not force:
        return pd.read_parquet(output_path)

    if not movies_csv.exists():
        raise FileNotFoundError(f"Movies metadata file not found: {movies_csv}")

    df = pd.read_csv(movies_csv)
    df = df.rename(columns={"movieId": "movie_id"})
    df["movie_id"] = df["movie_id"].astype(np.int32)
    df["title"] = df["title"].fillna("Unknown Title").astype(str)
    df["genres"] = df["genres"].fillna("(no genres listed)").astype(str)
    df["release_year"] = (
        df["title"].str.extract(r"\((\d{4})\)\s*$")[0].astype("float32")
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    print(f"[preprocess] Saved {len(df):,} movies to {output_path}")
    return df


def load_ratings(
    ratings_parquet: str | Path = DEFAULT_RATINGS_PARQUET,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Load structured ratings from Parquet."""
    return pd.read_parquet(ratings_parquet, columns=columns)


def filter_active_interactions(
    ratings_df: pd.DataFrame,
    min_movie_ratings: int = 500,
    min_user_ratings: int = 100,
) -> pd.DataFrame:
    """Filter out sparse users and movies to improve collaborative filtering quality.

    Returns a filtered copy containing only movies with at least `min_movie_ratings`
    ratings and users with at least `min_user_ratings` ratings.
    """
    movie_counts = ratings_df["movie_id"].value_counts()
    popular_movies = movie_counts[movie_counts >= min_movie_ratings].index

    filtered = ratings_df[ratings_df["movie_id"].isin(popular_movies)]

    user_counts = filtered["user_id"].value_counts()
    active_users = user_counts[user_counts >= min_user_ratings].index

    filtered = filtered[filtered["user_id"].isin(active_users)].copy()
    print(
        f"[preprocess] Filtered dataset: {len(filtered):,} ratings | "
        f"{filtered['user_id'].nunique():,} users | "
        f"{filtered['movie_id'].nunique():,} movies"
    )
    return filtered


def run_preprocessing(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run full preprocessing pipeline and return (ratings_df, movies_df)."""
    ratings_path = parse_netflix_ratings(force=force)
    movies_df = load_movies(force=force)
    ratings_df = load_ratings(ratings_path)
    return ratings_df, movies_df


if __name__ == "__main__":
    ratings, movies = run_preprocessing()
    print(ratings.head())
    print(movies.head())
