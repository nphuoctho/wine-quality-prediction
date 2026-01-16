"""Model evaluation module for wine quality prediction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from wine_quality.utils.logger import LoggerFactory

logger = LoggerFactory.get_logger(__name__)


@dataclass
class ModelMetrics:
    """Container for model evaluation metrics."""

    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float | None = None

    def to_dict(self) -> dict[str, float]:
        """Convert metrics to dictionary."""
        metrics_dict = {
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1_score": self.f1_score,
        }
        if self.roc_auc is not None:
            metrics_dict["roc_auc"] = self.roc_auc
        return metrics_dict

    def __str__(self) -> str:
        """String representation of metrics."""
        lines = [
            f"Model: {self.model_name}",
            f"  Accuracy:  {self.accuracy:.4f}",
            f"  Precision: {self.precision:.4f}",
            f"  Recall:    {self.recall:.4f}",
            f"  F1-Score:  {self.f1_score:.4f}",
        ]
        if self.roc_auc is not None:
            lines.append(f"  ROC-AUC:   {self.roc_auc:.4f}")
        return "\n".join(lines)


class ModelEvaluator:
    """Evaluator for classification models."""

    def __init__(self, num_classes: int):
        """Initialize evaluator.

        Args:
            num_classes: Number of target classes (2 for binary, >2 for multiclass)
        """
        self.num_classes = num_classes
        self.is_binary = num_classes == 2

    def _get_average_strategy(self) -> Literal["binary", "macro"]:
        """Determine averaging strategy for multiclass metrics."""
        return "binary" if self.is_binary else "macro"

    def evaluate_model(
        self,
        model_name: str,
        model: Any,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> ModelMetrics:
        """Evaluate a single model on test data.

        Args:
            model_name: Name of the model
            model: Trained model instance
            X_test: Test features
            y_test: Test labels

        Returns:
            ModelMetrics object containing evaluation results
        """
        logger.info("Evaluating model: %s", model_name)

        # Predictions
        y_pred = model.predict(X_test)

        # Calculate metrics
        average = self._get_average_strategy()
        accuracy = float(accuracy_score(y_test, y_pred))
        precision = float(
            precision_score(y_test, y_pred, average=average, zero_division=0)
        )
        recall = float(recall_score(y_test, y_pred, average=average, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, average=average, zero_division=0))

        # ROC-AUC (if model supports predict_proba)
        roc_auc = None
        if hasattr(model, "predict_proba"):
            try:
                y_proba = model.predict_proba(X_test)
                if self.is_binary:
                    # Binary: use probability of positive class
                    roc_auc = float(roc_auc_score(y_test, y_proba[:, 1]))
                else:
                    # Multiclass: use ovr (one-vs-rest)
                    roc_auc = float(
                        roc_auc_score(
                            y_test, y_proba, multi_class="ovr", average="macro"
                        )
                    )
            except Exception as e:
                logger.warning("Could not calculate ROC-AUC for %s: %s", model_name, e)

        metrics = ModelMetrics(
            model_name=model_name,
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1_score=f1,
            roc_auc=roc_auc,
        )

        logger.info("Evaluation complete for %s:\n%s", model_name, metrics)
        return metrics

    def evaluate_all_models(
        self,
        models: dict[str, Any],
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> dict[str, ModelMetrics]:
        """Evaluate all models on test data.

        Args:
            models: Dictionary mapping model names to trained models
            X_test: Test features
            y_test: Test labels

        Returns:
            Dictionary mapping model names to their metrics
        """
        logger.info("Evaluating %d models...", len(models))

        all_metrics = {}
        for model_name, model in models.items():
            metrics = self.evaluate_model(model_name, model, X_test, y_test)
            all_metrics[model_name] = metrics

        logger.info("Evaluation complete for all models")
        return all_metrics

    def select_best_model(
        self,
        all_metrics: dict[str, ModelMetrics],
        criterion: str = "f1_score",
    ) -> tuple[str, ModelMetrics]:
        """Select the best model based on a metric criterion.

        Args:
            all_metrics: Dictionary of model metrics
            criterion: Metric to use for selection (default: f1_score)

        Returns:
            Tuple of (best_model_name, best_metrics)
        """
        if not all_metrics:
            raise ValueError("No metrics provided for model selection")

        best_name = max(
            all_metrics.keys(),
            key=lambda name: getattr(all_metrics[name], criterion),
        )
        best_metrics = all_metrics[best_name]

        logger.info("Best model selected: %s (criterion: %s)", best_name, criterion)
        return best_name, best_metrics

    def print_comparison(self, all_metrics: dict[str, ModelMetrics]) -> None:
        """Print comparison table of all models."""
        if not all_metrics:
            logger.warning("No metrics to display")
            return

        print("\n" + "=" * 80)
        print("MODEL EVALUATION COMPARISON")
        print("=" * 80)

        for metrics in all_metrics.values():
            print(metrics)
            print("-" * 80)

        # Summary table
        df_data = []
        for name, metrics in all_metrics.items():
            row: dict[str, Any] = {"Model": name}
            row.update(metrics.to_dict())
            df_data.append(row)

        df = pd.DataFrame(df_data)
        print("\nSummary Table:")
        print(df.to_string(index=False))
        print("=" * 80 + "\n")
