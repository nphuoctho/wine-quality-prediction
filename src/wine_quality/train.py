"""Model training module for wine quality prediction.

This module provides core training functionality.
For the complete pipeline, use pipeline.py instead.
"""

from __future__ import annotations

from typing import Any, Dict

from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from wine_quality.config import training_config
from wine_quality.utils.logger import LoggerFactory

logger = LoggerFactory.get_logger(__name__)


def build_model_candidates() -> dict[str, Any]:
    """Create and return all candidate models for training.

    This acts like a simple Factory/Registry for models.
    """
    random_state = training_config.random_state

    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            n_jobs=-1,
            random_state=random_state,
        ),
        "decision_tree": DecisionTreeClassifier(random_state=random_state),
        "xgboost": XGBClassifier(
            eval_metric="logloss",
            random_state=random_state,
            use_label_encoder=False,
        ),
        "lightgbm": LGBMClassifier(random_state=random_state),
    }


def train_all_models(
    models: Dict[str, Any],
    X_train,
    y_train,
) -> Dict[str, Any]:
    """Train all models and return them.

    Args:
        models: Dictionary of model instances to train
        X_train: Training features
        y_train: Training labels

    Returns:
        Dictionary mapping model names to trained model instances.
    """
    trained_models = {}

    for name, model in models.items():
        logger.info("Training model: %s", name)
        model.fit(X_train, y_train)
        trained_models[name] = model
        logger.info("Model %s trained successfully", name)

    return trained_models


if __name__ == "__main__":
    # For running the complete pipeline, use pipeline.py instead
    logger.info("For complete pipeline with evaluation and MLflow, use pipeline.py")
    logger.info("Example: python -m wine_quality.pipeline")
