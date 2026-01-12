"""
Wine Dataset Module
Implements Repository and Factory patterns for data loading and management.
"""

import logging
from abc import ABC, abstractmethod
from enum import Enum
from pathlib import Path
from typing import Optional

import pandas as pd

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WineType(Enum):
    """Enum for wine types."""

    RED = "red"
    WHITE = "white"


class DataLoadError(Exception):
    """Custom exception for data loading errors."""

    pass


class DataValidator:
    """Validates wine dataset structure and content."""

    REQUIRED_COLUMNS = [
        "fixed acidity",
        "volatile acidity",
        "citric acid",
        "residual sugar",
        "chlorides",
        "free sulfur dioxide",
        "total sulfur dioxide",
        "density",
        "pH",
        "sulphates",
        "alcohol",
        "quality",
    ]

    @classmethod
    def validate(cls, df: pd.DataFrame, wine_type: Optional[WineType] = None) -> bool:
        """
        Validate DataFrame structure and content.

        Args:
            df: DataFrame to validate
            wine_type: Expected wine type (if applicable)

        Returns:
            True if valid

        Raises:
            DataLoadError: If validation fails
        """
        if df.empty:
            raise DataLoadError("DataFrame is empty")

        # Check required columns
        missing_cols = set(cls.REQUIRED_COLUMNS) - set(df.columns)
        if missing_cols:
            raise DataLoadError(f"Missing required columns: {missing_cols}")

        # Check for null values
        null_counts = df[cls.REQUIRED_COLUMNS].isnull().sum()
        if null_counts.any():
            logger.warning(f"Found null values: {null_counts[null_counts > 0]}")

        # Validate quality range
        if not df["quality"].between(0, 10).all():
            raise DataLoadError("Quality values must be between 0 and 10")

        logger.info(f"Validation passed: {len(df)} rows, {len(df.columns)} columns")
        return True


class IDataLoader(ABC):
    """Abstract interface for data loaders (Strategy Pattern)."""

    @abstractmethod
    def load(self, path: Path) -> pd.DataFrame:
        """Load data from given path."""
        pass


class CSVDataLoader(IDataLoader):
    """Concrete implementation for loading CSV files."""

    def __init__(self, separator: str = ";", encoding: str = "utf-8"):
        """
        Initialize CSV loader.

        Args:
            separator: CSV separator character
            encoding: File encoding
        """
        self.separator = separator
        self.encoding = encoding

    def load(self, path: Path) -> pd.DataFrame:
        """
        Load CSV file with error handling.

        Args:
            path: Path to CSV file

        Returns:
            Loaded DataFrame

        Raises:
            DataLoadError: If loading fails
        """
        try:
            if not path.exists():
                raise DataLoadError(f"File not found: {path}")

            logger.info(f"Loading data from {path}")
            df = pd.read_csv(path, sep=self.separator, encoding=self.encoding)
            logger.info(f"Successfully loaded {len(df)} rows from {path.name}")
            return df

        except pd.errors.EmptyDataError as e:
            raise DataLoadError(f"Empty data file: {path}") from e
        except pd.errors.ParserError as e:
            raise DataLoadError(f"Failed to parse CSV: {path}") from e
        except Exception as e:
            raise DataLoadError(f"Unexpected error loading {path}: {str(e)}") from e


class WineDataRepository:
    """
    Repository pattern for wine data access.
    Provides a clean interface for data operations.
    """

    def __init__(self, data_loader: IDataLoader, validator: DataValidator = None):
        """
        Initialize repository.

        Args:
            data_loader: Strategy for loading data
            validator: Optional validator instance
        """
        self.data_loader = data_loader
        self.validator = validator or DataValidator()

    def load_wine_dataset(
        self, path: Path, wine_type: WineType, validate: bool = True
    ) -> pd.DataFrame:
        """
        Load a wine dataset with type annotation.

        Args:
            path: Path to dataset file
            wine_type: Type of wine in the dataset
            validate: Whether to validate the loaded data

        Returns:
            DataFrame with wine_type column added
        """
        df = self.data_loader.load(path)
        df["wine_type"] = wine_type.value

        if validate:
            self.validator.validate(df, wine_type)

        return df

    def load_all_datasets(self, raw_dir: Path, validate: bool = True) -> pd.DataFrame:
        """
        Load and combine all wine datasets.

        Args:
            raw_dir: Directory containing raw data files
            validate: Whether to validate the loaded data

        Returns:
            Combined DataFrame of all wine types
        """
        logger.info("Loading all wine datasets")

        datasets = []
        for wine_type in WineType:
            file_path = raw_dir / f"winequality-{wine_type.value}.csv"
            try:
                df = self.load_wine_dataset(file_path, wine_type, validate=validate)
                datasets.append(df)
            except DataLoadError as e:
                logger.error(f"Failed to load {wine_type.value} wine: {e}")
                raise

        combined_df = pd.concat(datasets, ignore_index=True)
        logger.info(f"Successfully loaded {len(combined_df)} total records")
        logger.info(
            f"Distribution: {combined_df['wine_type'].value_counts().to_dict()}"
        )

        return combined_df


class DataLoaderFactory:
    """Factory pattern for creating data loaders."""

    @staticmethod
    def create_loader(file_type: str = "csv", **kwargs) -> IDataLoader:
        """
        Create appropriate data loader based on file type.

        Args:
            file_type: Type of file to load
            **kwargs: Additional arguments for the loader

        Returns:
            Appropriate data loader instance
        """
        loaders = {
            "csv": CSVDataLoader,
            # Can easily extend: "excel": ExcelDataLoader, etc.
        }

        loader_class = loaders.get(file_type.lower())
        if not loader_class:
            raise ValueError(f"Unsupported file type: {file_type}")

        return loader_class(**kwargs)


# Convenience functions for backward compatibility
def load_wine_dataset(path: Path, wine_type: WineType) -> pd.DataFrame:
    """
    Legacy function for loading wine dataset.
    Uses default repository implementation.
    """
    loader = DataLoaderFactory.create_loader("csv")
    repository = WineDataRepository(loader)
    return repository.load_wine_dataset(path, wine_type)


def load_all_data(raw_dir: Path) -> pd.DataFrame:
    """
    Legacy function for loading all wine data.
    Uses default repository implementation.
    """
    loader = DataLoaderFactory.create_loader("csv")
    repository = WineDataRepository(loader)
    return repository.load_all_datasets(raw_dir)


if __name__ == "__main__":
    from src.config import data_config

    # Example usage with new pattern
    loader = DataLoaderFactory.create_loader("csv", separator=";")
    repository = WineDataRepository(loader)

    df = repository.load_all_datasets(data_config.raw_data_dir)
    print(f"\nDataset shape: {df.shape}")
    print(f"\nFirst few rows:\n{df.head()}")
    print(f"\nWine type distribution:\n{df['wine_type'].value_counts()}")
