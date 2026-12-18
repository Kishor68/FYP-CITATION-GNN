"""
=============================================================================
PHASE 2 - MODULE 1 (TASK 1.2): Percentile-Based Empirical CDF Normalizer
=============================================================================
Normalizes the four heterogeneous Phase 1 anomaly scores (S_AG, S_CC, S_AMP, S_WC)
using fitted empirical cumulative distribution functions (ECDFs):

    S_i^norm = F_i(S_i)

The fitted ECDF knots are persisted to disk so every incoming PDF is transformed
consistently against the reference Phase 1 distribution without refitting.
=============================================================================
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional, Union

import numpy as np
import pandas as pd

from src.config import (
    PHASE1_SCORE_COLUMNS,
    SCORE_KEY_MAPPING,
    SCORE_NORMALIZER_PATH,
)


_CACHED_NORMALIZER: Optional["PercentileScoreNormalizer"] = None
_CACHED_PATH: Optional[Path] = None


class PercentileScoreNormalizer:
    """
    Non-parametric percentile-based normalizer using empirical CDFs (F_i).

    For each Phase 1 score S_i, F_i(S_i) estimates the proportion of reference
    citations whose Phase 1 score is strictly below S_i (using piecewise-linear
    interpolation across observed unique sorted values, anchored to [0.0, 1.0]).
    This ensures:
      - Zero anomaly signals (0.0) remain 0.0 even for zero-inflated scores (S_AG, S_CC).
      - Relative ordering of citations is preserved monotonically.
      - Scores from vastly different distributions become directly comparable on [0, 1].
    """

    def __init__(self, columns: Optional[List[str]] = None):
        self.columns: List[str] = list(columns or PHASE1_SCORE_COLUMNS)
        self.ecdf_params: Dict[str, Dict[str, Any]] = {}
        self.is_fitted: bool = False
        self.fitted_at: Optional[str] = None
        self.source_rows: int = 0

    def fit(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> "PercentileScoreNormalizer":
        """Fits one ECDF transformation F_i per Phase 1 score column."""
        if columns is not None:
            self.columns = list(columns)

        self.ecdf_params = {}
        self.source_rows = int(len(df))

        for col in self.columns:
            if col not in df.columns:
                raise ValueError(f"Score column '{col}' missing from input DataFrame.")

            series = pd.to_numeric(df[col], errors="coerce").dropna()
            if series.empty:
                raise ValueError(f"Score column '{col}' contains no valid numeric values.")

            vals = np.sort(series.to_numpy(dtype=np.float64))
            n = len(vals)

            unique_vals, counts = np.unique(vals, return_counts=True)
            # Strict empirical CDF: fraction of reference citations strictly < u
            strict_cdf = np.searchsorted(vals, unique_vals, side="left") / float(n)

            x_knots = unique_vals.tolist()
            y_knots = strict_cdf.tolist()

            # Anchor domain cleanly at [0.0, 1.0] while keeping observed knots exact
            if x_knots[0] > 0.0:
                x_knots.insert(0, 0.0)
                y_knots.insert(0, 0.0)
            if x_knots[-1] < 1.0:
                x_knots.append(1.0)
                y_knots.append(1.0)
            elif x_knots[-1] == 1.0 and counts[-1] == n:
                # Degenerate all-1.0 edge case
                y_knots[-1] = 1.0

            self.ecdf_params[col] = {
                "n_samples": int(n),
                "n_unique": int(len(unique_vals)),
                "x_knots": [round(float(x), 6) for x in x_knots],
                "y_knots": [round(float(y), 6) for y in y_knots],
                "stats": {
                    "min": float(vals[0]),
                    "max": float(vals[-1]),
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=1)) if n > 1 else 0.0,
                    "median": float(np.median(vals)),
                    "q25": float(np.percentile(vals, 25)),
                    "q75": float(np.percentile(vals, 75)),
                    "zero_fraction": float(np.mean(vals == 0.0)),
                },
            }

        self.is_fitted = True
        self.fitted_at = datetime.now(timezone.utc).isoformat()
        return self

    def transform_value(self, score_name: str, value: Optional[float]) -> Optional[float]:
        """Normalizes a single scalar score using the pre-fitted ECDF F_i."""
        if not self.is_fitted:
            raise RuntimeError("PercentileScoreNormalizer must be fitted or loaded before transform.")

        canonical = SCORE_KEY_MAPPING.get(score_name, score_name)
        if canonical not in self.ecdf_params:
            raise KeyError(f"Unknown score '{score_name}' (canonical '{canonical}').")

        if value is None:
            return None
        try:
            fval = float(value)
        except (TypeError, ValueError):
            return None
        if np.isnan(fval):
            return None

        clamped = float(np.clip(fval, 0.0, 1.0))
        params = self.ecdf_params[canonical]
        norm_val = float(np.interp(clamped, params["x_knots"], params["y_knots"]))
        return round(float(np.clip(norm_val, 0.0, 1.0)), 4)

    def transform_record(self, scores: Dict[str, Optional[float]]) -> Dict[str, Optional[float]]:
        """
        Transforms a citation score dictionary (either canonical keys S_AG..S_WC
        or pipeline keys author_group_score..weak_citation_score) into normalized scores.
        """
        out: Dict[str, Optional[float]] = {}
        for col in self.columns:
            raw_val = scores.get(col)
            if raw_val is None:
                # Check reverse pipeline mapping
                for pipe_key, canon in SCORE_KEY_MAPPING.items():
                    if canon == col and pipe_key in scores:
                        raw_val = scores.get(pipe_key)
                        break
            out[f"{col}_norm"] = self.transform_value(col, raw_val)
        return out

    def transform_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Returns a copy of df with <col>_norm columns added for all fitted scores."""
        if not self.is_fitted:
            raise RuntimeError("PercentileScoreNormalizer must be fitted or loaded before transform.")
        result = df.copy()
        for col in self.columns:
            if col in result.columns:
                result[f"{col}_norm"] = [
                    self.transform_value(col, v) for v in result[col].tolist()
                ]
        return result

    def save(self, path: Union[str, Path] = SCORE_NORMALIZER_PATH) -> Path:
        """Persists the fitted ECDF normalizer state to JSON."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted PercentileScoreNormalizer.")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "1.0",
            "method": "empirical_cdf_strict_piecewise_linear",
            "fitted_at": self.fitted_at,
            "source_rows": self.source_rows,
            "columns": self.columns,
            "ecdf_params": self.ecdf_params,
        }
        with open(target, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return target

    @classmethod
    def load(cls, path: Union[str, Path] = SCORE_NORMALIZER_PATH) -> "PercentileScoreNormalizer":
        """Loads a pre-fitted ECDF normalizer from JSON."""
        src_path = Path(path)
        if not src_path.exists():
            raise FileNotFoundError(
                f"Pre-fitted normalizer not found at {src_path}. "
                "Run Phase 2 Module 1 fitting script before running inference."
            )
        with open(src_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        obj = cls(columns=payload.get("columns", PHASE1_SCORE_COLUMNS))
        obj.ecdf_params = payload["ecdf_params"]
        obj.fitted_at = payload.get("fitted_at")
        obj.source_rows = int(payload.get("source_rows", 0))
        obj.is_fitted = True
        return obj


def get_fitted_normalizer(
    path: Union[str, Path] = SCORE_NORMALIZER_PATH,
    force_reload: bool = False,
) -> Optional[PercentileScoreNormalizer]:
    """
    Returns the cached pre-fitted PercentileScoreNormalizer loaded from disk.
    Never fits a new normalizer on incoming PDFs; returns None if not yet fitted.
    """
    global _CACHED_NORMALIZER, _CACHED_PATH
    resolved = Path(path)
    if (
        not force_reload
        and _CACHED_NORMALIZER is not None
        and _CACHED_PATH == resolved
    ):
        return _CACHED_NORMALIZER

    if not resolved.exists():
        return None

    _CACHED_NORMALIZER = PercentileScoreNormalizer.load(resolved)
    _CACHED_PATH = resolved
    return _CACHED_NORMALIZER


def reset_normalizer_cache() -> None:
    """Clears the cached singleton normalizer (useful in tests)."""
    global _CACHED_NORMALIZER, _CACHED_PATH
    _CACHED_NORMALIZER = None
    _CACHED_PATH = None
