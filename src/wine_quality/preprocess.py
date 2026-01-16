"""Preprocessing Pipeline for Wine Quality Dataset"""

from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.discriminant_analysis import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

from wine_quality.config import data_config, training_config
from wine_quality.datasets import COLS
from wine_quality.utils.logger import LoggerFactory

logger = LoggerFactory.get_logger(__name__)


class PreprocessingConfig(BaseModel):
    """Configuration for preprocessing pipeline."""

    # Features to drop based on EDA
    features_to_drop: list[str] = Field(
        default=[COLS.DENSITY],
        description="Features to drop due to redundancy",
    )

    # Features to log transform (handle right-skewness)
    features_to_log: list[str] = Field(
        default=[COLS.RESIDUAL_SUGAR, COLS.CHLORIDES],
        description="Features with high skewness to log transform",
    )

    # Winsorization percentiles for outliers
    winsorize_lower: float = Field(
        default=0.01, ge=0, le=0.1, description="Lower percentile for winsorization"
    )
    winsorize_upper: float = Field(
        default=0.99, ge=0.9, le=1.0, description="Upper percentile for winsorization"
    )

    # Scaler type
    scaler_type: str = Field(
        default="robust",
        description="RobustScaler recommended for data with outliers",
    )

    # Target encoding strategy
    target_strategy: str = Field(
        default="multiclass",
        description="binary: >=6, multiclass: 3-9, simplified: low/medium/high",
    )

    # For simplified strategy
    quality_low_threshold: int = Field(default=5, description="Quality <= this is Low")
    quality_high_threshold: int = Field(
        default=7, description="Quality >= this is High"
    )


class WinePreprocessor:
    """Simple preprocessing pipeline for wine quality data."""

    def __init__(self, config: PreprocessingConfig) -> None:
        self.config = config or PreprocessingConfig()
        self.scaler = None
        self.feature_names = []
        self.log_offsets = {}
        self.winsorize_bounds = {}
        self.is_fitted = False

    def _encode_categorical(self, X: pd.DataFrame) -> pd.DataFrame:
        """Encode wine_type to binary."""
        X = X.copy()
        if COLS.WINE_TYPE in X.columns:
            X["wine_type_white"] = (X[COLS.WINE_TYPE] == "white").astype(int)
            X = X.drop(columns=[COLS.WINE_TYPE])
        return X

    def _engineer_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Create new features."""
        X = X.copy()

        # Free SO2 ratio
        if (
            COLS.FREE_SULFUR_DIOXIDE in X.columns
            and COLS.TOTAL_SULFUR_DIOXIDE in X.columns
        ):
            X["free_sulfur_ratio"] = X[COLS.FREE_SULFUR_DIOXIDE] / (
                X[COLS.TOTAL_SULFUR_DIOXIDE] + 1e-8
            )

        # Total acidity
        if COLS.FIXED_ACIDITY in X.columns and COLS.VOLATILE_ACIDITY in X.columns:
            X["total_acidity"] = X[COLS.FIXED_ACIDITY] + X[COLS.VOLATILE_ACIDITY]

        return X

    def _log_transform(self, X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """Log transform skewed features."""
        X = X.copy()

        for col in self.config.features_to_log:
            if col in X.columns:
                if fit:
                    self.log_offsets[col] = (
                        abs(X[col].min()) + 1 if X[col].min() < 0 else 0
                    )

                offset = self.log_offsets.get(col, 0)
                X[f"{col}_log"] = np.log1p(X[col] + offset)
                X = X.drop(columns=[col])

        if fit:
            logger.info(f"Log transformed: {self.config.features_to_log}")

        return X

    def _drop_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Drop redundant features."""
        X = X.copy()
        cols_to_drop = [col for col in self.config.features_to_drop if col in X.columns]
        if cols_to_drop:
            X = X.drop(columns=cols_to_drop)
            logger.info(f"Dropped features: {cols_to_drop}")
        return X

    def _winsorize(self, X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """Handle outliers with winsorization."""
        X = X.copy()

        numeric_cols = X.select_dtypes(include=[np.number]).columns

        if fit:
            for col in numeric_cols:
                lower = X[col].quantile(self.config.winsorize_lower)
                upper = X[col].quantile(self.config.winsorize_upper)
                self.winsorize_bounds[col] = (lower, upper)

        for col in numeric_cols:
            if col in self.winsorize_bounds:
                lower, upper = self.winsorize_bounds[col]
                X[col] = X[col].clip(lower=lower, upper=upper)

        if fit:
            logger.info(f"Winsorized {len(self.winsorize_bounds)} features")
        return X

    def _scale(self, X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """Scale features."""
        if fit:
            self.feature_names = X.columns.tolist()
            if self.config.scaler_type == "robust":
                self.scaler = RobustScaler()
            else:
                self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)
            logger.info(f"Fitted {self.config.scaler_type} scaler")
        else:
            if self.scaler is None:
                raise ValueError("Scaler not fitted. Call fit() first.")
            X_scaled = self.scaler.transform(X)

        return pd.DataFrame(X_scaled, columns=self.feature_names, index=X.index)

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "WinePreprocessor":
        """Fit the preprocessor."""
        logger.info("Fitting preprocessor...")

        X = self._encode_categorical(X)
        X = self._engineer_features(X)
        X = self._log_transform(X, fit=True)
        X = self._drop_features(X)
        X = self._winsorize(X, fit=True)
        X = self._scale(X, fit=True)

        self.is_fitted = True
        logger.info("Preprocessor fitted successfully")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform the data."""
        if not self.is_fitted:
            raise ValueError("Preprocessor not fitted. Call fit() first.")

        X = self._encode_categorical(X)
        X = self._engineer_features(X)
        X = self._log_transform(X, fit=False)
        X = self._drop_features(X)
        X = self._winsorize(X, fit=False)
        X = self._scale(X, fit=False)

        return X

    def fit_transform(
        self, X: pd.DataFrame, y: pd.Series | None = None
    ) -> pd.DataFrame:
        """Fit and transform."""
        return self.fit(X, y).transform(X)


def encode_target(
    y: pd.Series,
    strategy: str = "multiclass",
    config: PreprocessingConfig | None = None,
) -> pd.Series:
    """Encode target variable."""
    config = config or PreprocessingConfig()

    if strategy == "binary":
        encoded = (y >= data_config.binary_threshold).astype(int)
        logger.info(f"Binary target: {encoded.value_counts().to_dict()}")
        return encoded

    elif strategy == "simplified":

        def categorize(q):
            if q <= config.quality_low_threshold:
                return 0  # Low
            elif q >= config.quality_high_threshold:
                return 2  # High
            return 1  # Medium

        encoded = y.apply(categorize)
        logger.info(f"Simplified target: {encoded.value_counts().to_dict()}")
        return encoded

    else:  # multiclass
        logger.info(f"Multiclass target: {y.value_counts().sort_index().to_dict()}")
        return y


def prepare_data(
    config: PreprocessingConfig | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, WinePreprocessor]:
    """
    Complete data preparation workflow.

    Returns:
        X_train, X_test, y_train, y_test, preprocessor
    """
    from wine_quality.datasets import load_all_data

    config = config or PreprocessingConfig()

    # Load data
    logger.info("Loading data...")
    df = load_all_data(data_config.raw_data_dir)

    # Separate features and target
    X = df.drop(columns=[COLS.QUALITY])
    y = df[COLS.QUALITY]

    # Encode target
    y = encode_target(y, config.target_strategy, config)

    # Split data (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=training_config.test_size,
        random_state=training_config.random_state,
        stratify=y,
    )

    logger.info(f"Split: train={X_train.shape}, test={X_test.shape}")

    # Preprocess
    preprocessor = WinePreprocessor(config)
    X_train = preprocessor.fit_transform(X_train, y_train)
    X_test = preprocessor.transform(X_test)

    logger.info(f"Done: {X_train.shape[1]} features")

    # Persist processed datasets for reuse
    save_prepared_data(X_train, X_test, y_train, y_test, preprocessor)

    return X_train, X_test, y_train, y_test, preprocessor


def _get_processed_dir(base_dir: Path | None = None) -> Path:
    """Resolve and ensure the processed data directory exists."""
    processed_dir = base_dir or data_config.processed_data_dir
    processed_dir.mkdir(parents=True, exist_ok=True)
    return processed_dir


def _get_processed_paths(base_dir: Path | None = None) -> dict[str, Path]:
    """Get standard file paths for processed artifacts."""
    processed_dir = _get_processed_dir(base_dir)
    return {
        "X_train": processed_dir / "X_train.csv",
        "X_test": processed_dir / "X_test.csv",
        "y_train": processed_dir / "y_train.csv",
        "y_test": processed_dir / "y_test.csv",
        "preprocessor": processed_dir / "preprocessor.csv",
    }


def save_prepared_data(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    preprocessor: WinePreprocessor,
    base_dir: Path | None = None,
) -> None:
    """Save processed datasets and preprocessor to disk.

    Uses the processed_data_dir defined in configuration.
    """

    paths = _get_processed_paths(base_dir)

    joblib.dump(X_train, paths["X_train"])
    joblib.dump(X_test, paths["X_test"])
    joblib.dump(y_train, paths["y_train"])
    joblib.dump(y_test, paths["y_test"])
    joblib.dump(preprocessor, paths["preprocessor"])

    logger.info("Saved processed datasets to %s", _get_processed_dir(base_dir))


def load_prepared_data(
    base_dir: Path | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, WinePreprocessor]:
    """Load processed datasets and preprocessor from disk.

    Raises FileNotFoundError if any of the required files are missing.
    """

    paths = _get_processed_paths(base_dir)

    missing = [name for name, path in paths.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing processed data files: {missing}. "
            "Run prepare_data once to generate them."
        )

    X_train: pd.DataFrame = joblib.load(paths["X_train"])
    X_test: pd.DataFrame = joblib.load(paths["X_test"])
    y_train: pd.Series = joblib.load(paths["y_train"])
    y_test: pd.Series = joblib.load(paths["y_test"])
    preprocessor: WinePreprocessor = joblib.load(paths["preprocessor"])

    logger.info("Loaded processed datasets from %s", _get_processed_dir(base_dir))

    return X_train, X_test, y_train, y_test, preprocessor


if __name__ == "__main__":
    # Test
    config = PreprocessingConfig(target_strategy="multiclass")
    X_train, X_test, y_train, y_test, preprocessor = prepare_data(config)

    print("\n" + "=" * 60)
    print("PREPROCESSING RESULTS")
    print("=" * 60)
    print(f"Train: {X_train.shape}")
    print(f"Test: {X_test.shape}")
    print(f"\nFeatures: {X_train.columns.tolist()}")
    print("\nTarget distribution:")
    print(y_train.value_counts().sort_index())
    print("\nSample:")
    print(X_train.head())
