"""Wine Dataset Module"""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import pandas as pd

from wine_quality.utils.logger import LoggerFactory

# Configure logging
logger = LoggerFactory.get_logger(__name__)


class WineType(Enum):
    """Enum for wine types."""

    RED = "red"
    WHITE = "white"


@dataclass(frozen=True)
class WineColumns:
    """
    Column names for wine dataset.
    """

    # Chemical properties
    FIXED_ACIDITY: str = "fixed acidity"
    VOLATILE_ACIDITY: str = "volatile acidity"
    CITRIC_ACID: str = "citric acid"
    RESIDUAL_SUGAR: str = "residual sugar"
    CHLORIDES: str = "chlorides"
    FREE_SULFUR_DIOXIDE: str = "free sulfur dioxide"
    TOTAL_SULFUR_DIOXIDE: str = "total sulfur dioxide"
    DENSITY: str = "density"
    PH: str = "pH"
    SULPHATES: str = "sulphates"
    ALCOHOL: str = "alcohol"

    # Target and metadata
    QUALITY: str = "quality"
    WINE_TYPE: str = "wine_type"

    @classmethod
    def get_feature_columns(cls) -> list[str]:
        """Get all feature columns (excluding target and metadata)."""
        return [
            cls.FIXED_ACIDITY,
            cls.VOLATILE_ACIDITY,
            cls.CITRIC_ACID,
            cls.RESIDUAL_SUGAR,
            cls.CHLORIDES,
            cls.FREE_SULFUR_DIOXIDE,
            cls.TOTAL_SULFUR_DIOXIDE,
            cls.DENSITY,
            cls.PH,
            cls.SULPHATES,
            cls.ALCOHOL,
        ]

    @classmethod
    def get_required_columns(cls) -> list[str]:
        """Get all required columns in raw CSV (no wine_type yet)."""
        return cls.get_feature_columns() + [cls.QUALITY]

    @classmethod
    def get_all_columns(cls) -> list[str]:
        """Get all columns including wine_type."""
        return cls.get_required_columns() + [cls.WINE_TYPE]


# Global instance for easy access
COLS = WineColumns()


def validate_dataframe(df: pd.DataFrame) -> bool:
    """
    Validate DataFrame structure and content.

    Args:
        df: DataFrame to validate
        wine_type: Expected wine type (if applicable)

    Returns:
        True if valid

    Raises:
        ValueError: If validation fails
    """
    if df.empty:
        raise ValueError("DataFrame is empty")

    # Check required columns
    required = WineColumns.get_required_columns()
    missing_cols = set(required) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Check for null values
    null_counts = df[required].isnull().sum()
    if null_counts.any():
        logger.warning(f"Found null values:\n{null_counts[null_counts > 0]}")

    # Validate quality range
    if not df[COLS.QUALITY].between(0, 10).all():
        raise ValueError("Quality values must be between 0 and 10")

    logger.info(f"Validation passed: {len(df)} rows, {len(df.columns)} columns")

    return True


def load_wine_dataset(
    path: Path, wine_type: WineType, separator: str = ";", validate: bool = True
):
    """
    Load wine dataset with error handling.

    Args:
        path: Path to CSV file
        wine_type: Type of wine in the dataset
        separator: CSV separator
        validate: Whether to validate the loaded data

    Returns:
        DataFrame with wine_type column added

    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If data is invalid
    """
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    logger.info(f"Loading {wine_type.value} wine from {path.name}")

    try:
        df = pd.read_csv(path, sep=separator)
        df[COLS.WINE_TYPE] = wine_type.value

        if validate:
            validate_dataframe(df)

        logger.info(f"Successfully loaded {len(df)} rows")
        return df
    except pd.errors.EmptyDataError:
        raise ValueError(f"Empty data file: {path}")
    except pd.errors.ParserError:
        raise ValueError(f"Failed to parse CSV: {path}")
    except Exception as e:
        raise ValueError(f"Error loading {path}: {str(e)}")


def load_all_data(
    raw_dir: Path, separator: str = ";", validate: bool = True
) -> pd.DataFrame:
    """
    Load all wine datasets.

    Args:
        raw_dir: Directory containing raw data files
        separator: CSV separator
        validate: Whether to validate the data

    Returns:
        Combined DataFrame of all wine types
    """
    print(raw_dir)
    logger.info("Loading all wine datasets")

    datasets = []
    for wine_type in WineType:
        file_path = raw_dir / f"winequality-{wine_type.value}.csv"
        df = load_wine_dataset(file_path, wine_type, separator, validate)
        datasets.append(df)

    combined = pd.concat(datasets, ignore_index=True)
    logger.info(f"Total: {len(combined)} rows")
    logger.info(f"Distribution: {combined[COLS.WINE_TYPE].value_counts().to_dict()}")

    return combined


if __name__ == "__main__":
    from wine_quality.config import data_config

    df = load_all_data(data_config.raw_data_dir)

    print(f"\nDataset shape: {df.shape}")
    print(f"\nFirst few rows:\n{df.head()}")

    # Type-safe column access
    print(f"\nQuality distribution:\n{df[COLS.QUALITY].value_counts().sort_index()}")
    print(f"\nMean alcohol: {df[COLS.ALCOHOL].mean():.2f}%")
    print(f"\nWine types: {df[COLS.WINE_TYPE].value_counts().to_dict()}")

    # Get feature columns easily
    features = WineColumns.get_feature_columns()
    print(f"\n{len(features)} feature columns")
