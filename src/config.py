"""
Configuration Module
"""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class DataConfig(BaseModel):
    """Configuration for data paths and processing."""

    raw_data_dir: Path = Field(
        default=Path("data/raw"), description="Directory containing raw data files"
    )
    processed_data_dir: Path = Field(
        default=Path("data/processed"), description="Directory for processed data"
    )
    target_col: str = Field(
        default="qaulity", description="Target column name for prediction"
    )
    binary_threshold: int = Field(
        default=6,
        ge=0,
        le=10,
        description="Threshold for binary classification (quality >= threshold is 'good')",
    )


class TrainingConfig(BaseModel):
    """Configuration for model training."""

    text_size: float = Field(
        default=0.2,
        gt=0,
        lt=1,
        description="Proportion of dataset to include in test split",
    )
    random_state: int = Field(default=42, description="Random seed for reproducibility")
    scaler_type: Literal["standard", "minmax", "robust"] = Field(
        default="standard",
        description="Type of scaler to use for feature normalization",
    )


class ModelConfig(BaseModel):
    """Configuration for model storage and versioning."""

    models_dir: Path = Field(
        default=Path("models"), description="Directory to save trained models"
    )
    model_name: str = Field(
        default="wine_quality_model", description="Base name for saved models"
    )
    save_format: Literal["joblib", "pickle"] = Field(
        default="joblib", description="Format for saving models"
    )


# Init instances
data_config = DataConfig()
training_config = TrainingConfig()
model_config = ModelConfig()
