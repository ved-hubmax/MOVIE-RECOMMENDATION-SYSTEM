"""SVD Collaborative Filtering Recommendation Engine (FunkSVD with biases).

Learns user biases, movie biases, and latent factor matrices P and Q using
sparse-matrix Adam optimization on observed ratings:
    r_hat(u, i) = mu + b_u + b_i + p_u^T q_i
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


DEFAULT_MODEL_PATH = Path("outputs/models/svd_model.npz")


@dataclass
class EvaluationMetrics:
    rmse: float
    mae: float
    baseline_rmse: float
    baseline_mae: float


class SVDRecommender:
    """Matrix Factorization (SVD) recommender with user and item biases."""

    def __init__(
        self,
        n_factors: int = 32,
        n_epochs: int = 20,
        lr: float = 0.05,
        reg: float = 0.02,
        chunk_size: int = 500_000,
        random_state: int = 42,
    ) -> None:
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr = lr
        self.reg = reg
        self.chunk_size = chunk_size
        self.random_state = random_state

        self.global_mean: float = 0.0
        self.user_to_idx: dict[int, int] = {}
        self.movie_to_idx: dict[int, int] = {}
        self.idx_to_movie: np.ndarray = np.array([], dtype=np.int32)

        self.b_u: np.ndarray = np.array([], dtype=np.float32)
        self.b_i: np.ndarray = np.array([], dtype=np.float32)
        self.P: np.ndarray = np.array([], dtype=np.float32)
        self.Q: np.ndarray = np.array([], dtype=np.float32)
        self.train_history: list[dict[str, float]] = []

    def _predict_indexed(self, u_idx: np.ndarray, m_idx: np.ndarray) -> np.ndarray:
        """Compute raw predictions for already-mapped user/movie indices in chunks."""
        n = len(u_idx)
        preds = np.empty(n, dtype=np.float32)
        for s in range(0, n, self.chunk_size):
            e = min(s + self.chunk_size, n)
            bu = u_idx[s:e]
            bm = m_idx[s:e]
            preds[s:e] = (
                self.global_mean
                + self.b_u[bu]
                + self.b_i[bm]
                + np.einsum("ij,ij->i", self.P[bu], self.Q[bm])
            )
        return preds

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame | None = None,
        verbose: bool = True,
    ) -> "SVDRecommender":
        """Fit SVD parameters on training interactions (user_id, movie_id, rating)."""
        rng = np.random.default_rng(self.random_state)

        unique_users = np.sort(train_df["user_id"].unique())
        unique_movies = np.sort(train_df["movie_id"].unique())

        self.user_to_idx = {int(u): idx for idx, u in enumerate(unique_users)}
        self.movie_to_idx = {int(m): idx for idx, m in enumerate(unique_movies)}
        self.idx_to_movie = unique_movies.astype(np.int32)

        n_users = len(unique_users)
        n_movies = len(unique_movies)

        u_idx = train_df["user_id"].map(self.user_to_idx).to_numpy(dtype=np.int32)
        m_idx = train_df["movie_id"].map(self.movie_to_idx).to_numpy(dtype=np.int32)
        ratings = train_df["rating"].to_numpy(dtype=np.float32)

        self.global_mean = float(ratings.mean())
        self.b_u = np.zeros(n_users, dtype=np.float32)
        self.b_i = np.zeros(n_movies, dtype=np.float32)
        self.P = rng.normal(0.0, 0.05, size=(n_users, self.n_factors)).astype(np.float32)
        self.Q = rng.normal(0.0, 0.05, size=(n_movies, self.n_factors)).astype(np.float32)
        self.train_history = []

        counts_u = np.maximum(np.bincount(u_idx, minlength=n_users), 1).astype(np.float32)
        counts_m = np.maximum(np.bincount(m_idx, minlength=n_movies), 1).astype(np.float32)

        # Adam optimizer state
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        m_bu = np.zeros_like(self.b_u)
        v_bu = np.zeros_like(self.b_u)
        m_bi = np.zeros_like(self.b_i)
        v_bi = np.zeros_like(self.b_i)
        m_P = np.zeros_like(self.P)
        v_P = np.zeros_like(self.P)
        m_Q = np.zeros_like(self.Q)
        v_Q = np.zeros_like(self.Q)

        n_samples = len(ratings)
        if verbose:
            print(
                f"[svd] Training FunkSVD (factors={self.n_factors}, epochs={self.n_epochs}, "
                f"users={n_users:,}, movies={n_movies:,}, ratings={n_samples:,})"
            )

        for epoch in range(1, self.n_epochs + 1):
            preds = self._predict_indexed(u_idx, m_idx)
            err = ratings - preds
            train_rmse = float(np.sqrt(np.mean(err ** 2)))

            R_err = csr_matrix((err, (u_idx, m_idx)), shape=(n_users, n_movies), dtype=np.float32)

            # Ascent direction (negative gradient of regularized MSE)
            g_bu = (np.bincount(u_idx, weights=err, minlength=n_users).astype(np.float32) / counts_u) - self.reg * self.b_u
            g_bi = (np.bincount(m_idx, weights=err, minlength=n_movies).astype(np.float32) / counts_m) - self.reg * self.b_i
            g_P = ((R_err @ self.Q) / counts_u[:, None]) - self.reg * self.P
            g_Q = ((R_err.T @ self.P) / counts_m[:, None]) - self.reg * self.Q

            bc1 = 1.0 - (beta1 ** epoch)
            bc2 = 1.0 - (beta2 ** epoch)

            for param, grad, m_acc, v_acc in (
                (self.b_u, g_bu, m_bu, v_bu),
                (self.b_i, g_bi, m_bi, v_bi),
                (self.P, g_P, m_P, v_P),
                (self.Q, g_Q, m_Q, v_Q),
            ):
                m_acc *= beta1
                m_acc += (1.0 - beta1) * grad
                v_acc *= beta2
                v_acc += (1.0 - beta2) * (grad * grad)
                m_hat = m_acc / bc1
                v_hat = v_acc / bc2
                param += self.lr * m_hat / (np.sqrt(v_hat) + eps)

            record: dict[str, float] = {"epoch": float(epoch), "train_rmse": train_rmse}

            if val_df is not None and len(val_df) > 0:
                val_metrics = self.evaluate(val_df)
                record["val_rmse"] = val_metrics.rmse
                record["val_mae"] = val_metrics.mae
                if verbose:
                    print(
                        f"[svd]   Epoch {epoch:02d}/{self.n_epochs:02d} | "
                        f"train_rmse={train_rmse:.4f} | val_rmse={val_metrics.rmse:.4f} | "
                        f"val_mae={val_metrics.mae:.4f}"
                    )
            elif verbose:
                print(
                    f"[svd]   Epoch {epoch:02d}/{self.n_epochs:02d} | "
                    f"train_rmse={train_rmse:.4f}"
                )

            self.train_history.append(record)

        return self

    def predict(self, user_ids: np.ndarray, movie_ids: np.ndarray) -> np.ndarray:
        """Predict ratings for arrays of user_ids and movie_ids (clipped to [1, 5])."""
        u_mapped = np.array([self.user_to_idx.get(int(u), -1) for u in user_ids], dtype=np.int32)
        m_mapped = np.array([self.movie_to_idx.get(int(m), -1) for m in movie_ids], dtype=np.int32)

        preds = np.full(len(user_ids), self.global_mean, dtype=np.float32)

        valid_u = u_mapped >= 0
        valid_m = m_mapped >= 0
        both = valid_u & valid_m

        preds[valid_u] += self.b_u[u_mapped[valid_u]]
        preds[valid_m] += self.b_i[m_mapped[valid_m]]
        if np.any(both):
            preds[both] += np.einsum(
                "ij,ij->i",
                self.P[u_mapped[both]],
                self.Q[m_mapped[both]],
            )

        return np.clip(preds, 1.0, 5.0)

    def evaluate(self, test_df: pd.DataFrame) -> EvaluationMetrics:
        """Compute RMSE and MAE on test_df alongside global-mean baseline."""
        y_true = test_df["rating"].to_numpy(dtype=np.float32)
        y_pred = self.predict(
            test_df["user_id"].to_numpy(),
            test_df["movie_id"].to_numpy(),
        )

        err = y_true - y_pred
        rmse = float(np.sqrt(np.mean(err ** 2)))
        mae = float(np.mean(np.abs(err)))

        base_err = y_true - self.global_mean
        baseline_rmse = float(np.sqrt(np.mean(base_err ** 2)))
        baseline_mae = float(np.mean(np.abs(base_err)))

        return EvaluationMetrics(
            rmse=rmse,
            mae=mae,
            baseline_rmse=baseline_rmse,
            baseline_mae=baseline_mae,
        )

    def recommend_for_user(
        self,
        user_id: int,
        movies_df: pd.DataFrame,
        rated_movie_ids: set[int] | None = None,
        top_n: int = 10,
    ) -> pd.DataFrame:
        """Generate top-N unseen movie recommendations for a given user_id."""
        if user_id not in self.user_to_idx:
            raise KeyError(
                f"User ID {user_id} was not seen during model training. "
                f"Try one of the active users from the dataset."
            )

        u_idx = self.user_to_idx[user_id]
        scores = self.global_mean + self.b_u[u_idx] + self.b_i + (self.Q @ self.P[u_idx])
        scores = np.clip(scores, 1.0, 5.0)

        rec_df = pd.DataFrame(
            {
                "movie_id": self.idx_to_movie,
                "predicted_rating": scores,
            }
        )
        if rated_movie_ids:
            rec_df = rec_df[~rec_df["movie_id"].isin(rated_movie_ids)]

        rec_df = (
            rec_df.nlargest(top_n, "predicted_rating")
            .merge(movies_df[["movie_id", "title", "genres"]], on="movie_id", how="left")
            .reset_index(drop=True)
        )
        rec_df["title"] = rec_df["title"].fillna("Movie ID " + rec_df["movie_id"].astype(str))
        rec_df["genres"] = rec_df["genres"].fillna("Unknown")
        return rec_df[["movie_id", "title", "genres", "predicted_rating"]]

    def save(self, path: str | Path = DEFAULT_MODEL_PATH) -> Path:
        """Persist trained model weights and ID mappings to compressed .npz."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        user_ids = np.array(list(self.user_to_idx.keys()), dtype=np.int32)
        np.savez_compressed(
            path,
            global_mean=np.array([self.global_mean], dtype=np.float32),
            user_ids=user_ids,
            idx_to_movie=self.idx_to_movie,
            b_u=self.b_u,
            b_i=self.b_i,
            P=self.P,
            Q=self.Q,
            hyperparams=np.array(
                [self.n_factors, self.n_epochs, self.lr, self.reg, self.chunk_size],
                dtype=np.float32,
            ),
        )
        print(f"[svd] Saved model to {path}")
        return path

    @classmethod
    def load(cls, path: str | Path = DEFAULT_MODEL_PATH) -> "SVDRecommender":
        """Load trained model weights and ID mappings from .npz."""
        data = np.load(path)
        hp = data["hyperparams"]
        model = cls(
            n_factors=int(hp[0]),
            n_epochs=int(hp[1]),
            lr=float(hp[2]),
            reg=float(hp[3]),
            chunk_size=int(hp[4]),
        )
        model.global_mean = float(data["global_mean"][0])
        user_ids = data["user_ids"]
        model.user_to_idx = {int(u): idx for idx, u in enumerate(user_ids)}
        model.idx_to_movie = data["idx_to_movie"]
        model.movie_to_idx = {int(m): idx for idx, m in enumerate(model.idx_to_movie)}
        model.b_u = data["b_u"]
        model.b_i = data["b_i"]
        model.P = data["P"]
        model.Q = data["Q"]
        return model


def train_test_split_ratings(
    ratings_df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Randomly split ratings into train and test DataFrames."""
    rng = np.random.default_rng(random_state)
    mask = rng.random(len(ratings_df)) >= test_size
    return ratings_df[mask].reset_index(drop=True), ratings_df[~mask].reset_index(drop=True)
