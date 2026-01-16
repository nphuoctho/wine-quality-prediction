"""Visualization module for model performance and analysis.

This module provides visualization tools for:
- Confusion matrices
- ROC curves
- Feature importance
- Model comparison charts
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from wine_quality.config import reports_config
from wine_quality.evaluation import ModelMetrics
from wine_quality.utils.logger import LoggerFactory

logger = LoggerFactory.get_logger(__name__)


class ModelVisualizer:
    """Visualizer for model evaluation results."""

    def __init__(self, num_classes: int):
        """Initialize visualizer.

        Args:
            num_classes: Number of target classes (2 for binary, >2 for multiclass)
        """
        self.num_classes = num_classes
        self.is_binary = num_classes == 2

    def _setup_matplotlib(self) -> None:
        """Setup matplotlib style and parameters."""
        try:
            plt.style.use(reports_config.figure_style)
        except OSError:
            # Fallback to default style if configured style not available
            plt.style.use("seaborn-v0_8-darkgrid")

        plt.rcParams["figure.dpi"] = reports_config.figure_dpi
        plt.rcParams["savefig.dpi"] = reports_config.figure_dpi
        plt.rcParams["font.size"] = 10

    def _ensure_figures_dir(self) -> Path:
        """Ensure figures directory exists and return path."""
        figures_dir = reports_config.figures_dir
        figures_dir.mkdir(parents=True, exist_ok=True)
        return figures_dir

    def plot_confusion_matrix(
        self,
        model_name: str,
        model: Any,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        save: bool = True,
    ) -> Path | None:
        """Plot and save confusion matrix.

        Args:
            model_name: Name of the model
            model: Trained model instance
            X_test: Test features
            y_test: Test labels
            save: Whether to save the figure

        Returns:
            Path to saved figure if save=True, else None
        """
        self._setup_matplotlib()

        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)

        # Create figure
        fig, ax = plt.subplots(figsize=(8, 6))

        # Plot heatmap
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=ax,
            cbar_kws={"label": "Count"},
        )

        ax.set_xlabel("Predicted Label", fontsize=12)
        ax.set_ylabel("True Label", fontsize=12)
        ax.set_title(f"Confusion Matrix - {model_name}", fontsize=14, fontweight="bold")

        plt.tight_layout()

        if save:
            figures_dir = self._ensure_figures_dir()
            filename = f"confusion_matrix_{model_name}.{reports_config.figure_format}"
            filepath = figures_dir / filename
            plt.savefig(filepath, dpi=reports_config.figure_dpi, bbox_inches="tight")
            logger.info("Saved confusion matrix: %s", filepath)
            plt.close()
            return filepath
        else:
            plt.show()
            return None

    def plot_roc_curve(
        self,
        model_name: str,
        model: Any,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        save: bool = True,
    ) -> Path | None:
        """Plot and save ROC curve.

        Args:
            model_name: Name of the model
            model: Trained model instance
            X_test: Test features
            y_test: Test labels
            save: Whether to save the figure

        Returns:
            Path to saved figure if save=True, else None
        """
        self._setup_matplotlib()

        if not hasattr(model, "predict_proba"):
            logger.warning(
                "Model %s does not support predict_proba. Skipping ROC curve.",
                model_name,
            )
            return None

        y_proba = model.predict_proba(X_test)

        fig, ax = plt.subplots(figsize=(8, 6))

        if self.is_binary:
            # Binary classification
            fpr, tpr, _ = roc_curve(y_test, y_proba[:, 1])
            roc_auc = roc_auc_score(y_test, y_proba[:, 1])

            ax.plot(
                fpr,
                tpr,
                color="darkorange",
                lw=2,
                label=f"ROC curve (AUC = {roc_auc:.3f})",
            )
        else:
            # Multiclass - plot for each class
            from sklearn.preprocessing import label_binarize

            classes = np.unique(y_test)
            y_test_bin = label_binarize(y_test, classes=classes)

            colors = plt.cm.get_cmap("Set1")(np.linspace(0, 1, len(classes)))

            for i, (class_label, color) in enumerate(zip(classes, colors)):
                fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_proba[:, i])
                roc_auc = roc_auc_score(y_test_bin[:, i], y_proba[:, i])
                ax.plot(
                    fpr,
                    tpr,
                    color=color,
                    lw=2,
                    label=f"Class {class_label} (AUC = {roc_auc:.3f})",
                )

        # Plot diagonal line
        ax.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random")

        ax.set_xlim((0.0, 1.0))
        ax.set_ylim((0.0, 1.05))
        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate", fontsize=12)
        ax.set_title(f"ROC Curve - {model_name}", fontsize=14, fontweight="bold")
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)

        plt.tight_layout()

        if save:
            figures_dir = self._ensure_figures_dir()
            filename = f"roc_curve_{model_name}.{reports_config.figure_format}"
            filepath = figures_dir / filename
            plt.savefig(filepath, dpi=reports_config.figure_dpi, bbox_inches="tight")
            logger.info("Saved ROC curve: %s", filepath)
            plt.close()
            return filepath
        else:
            plt.show()
            return None

    def plot_feature_importance(
        self,
        model_name: str,
        model: Any,
        feature_names: list[str],
        top_n: int = 15,
        save: bool = True,
    ) -> Path | None:
        """Plot and save feature importance for tree-based models.

        Args:
            model_name: Name of the model
            model: Trained model instance (must have feature_importances_)
            feature_names: List of feature names
            top_n: Number of top features to display
            save: Whether to save the figure

        Returns:
            Path to saved figure if save=True, else None
        """
        self._setup_matplotlib()

        if not hasattr(model, "feature_importances_"):
            logger.warning(
                "Model %s does not have feature_importances_. Skipping feature importance plot.",
                model_name,
            )
            return None

        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]

        fig, ax = plt.subplots(figsize=(10, 8))

        # Create horizontal bar plot
        y_pos = np.arange(len(indices))
        ax.barh(y_pos, importances[indices], align="center", color="steelblue")
        ax.set_yticks(y_pos)
        ax.set_yticklabels([feature_names[i] for i in indices])
        ax.invert_yaxis()  # Top feature at the top
        ax.set_xlabel("Feature Importance", fontsize=12)
        ax.set_title(
            f"Top {top_n} Feature Importances - {model_name}",
            fontsize=14,
            fontweight="bold",
        )
        ax.grid(axis="x", alpha=0.3)

        plt.tight_layout()

        if save:
            figures_dir = self._ensure_figures_dir()
            filename = f"feature_importance_{model_name}.{reports_config.figure_format}"
            filepath = figures_dir / filename
            plt.savefig(filepath, dpi=reports_config.figure_dpi, bbox_inches="tight")
            logger.info("Saved feature importance: %s", filepath)
            plt.close()
            return filepath
        else:
            plt.show()
            return None

    def plot_all_visualizations(
        self,
        models: dict[str, Any],
        X_test: pd.DataFrame,
        y_test: pd.Series,
        feature_names: list[str] | None = None,
    ) -> dict[str, dict[str, Path]]:
        """Generate and save all visualizations for all models.

        Args:
            models: Dictionary of trained models
            X_test: Test features
            y_test: Test labels
            feature_names: List of feature names (for feature importance)

        Returns:
            Dictionary mapping model names to their saved figure paths
        """
        logger.info("Generating visualizations for %d models...", len(models))

        all_figures = {}

        for model_name, model in models.items():
            logger.info("Creating visualizations for: %s", model_name)

            figures = {}

            # Confusion Matrix
            cm_path = self.plot_confusion_matrix(
                model_name, model, X_test, y_test, save=True
            )
            if cm_path:
                figures["confusion_matrix"] = cm_path

            # ROC Curve
            roc_path = self.plot_roc_curve(model_name, model, X_test, y_test, save=True)
            if roc_path:
                figures["roc_curve"] = roc_path

            # Feature Importance (for tree-based models)
            if feature_names and hasattr(model, "feature_importances_"):
                fi_path = self.plot_feature_importance(
                    model_name, model, feature_names, save=True
                )
                if fi_path:
                    figures["feature_importance"] = fi_path

            all_figures[model_name] = figures

        logger.info("All visualizations generated successfully")
        return all_figures

    def plot_models_comparison(
        self,
        all_metrics: dict[str, ModelMetrics],
        save: bool = True,
    ) -> Path | None:
        """Plot comparison bar chart of all models' metrics.

        Args:
            all_metrics: Dictionary of model metrics
            save: Whether to save the figure

        Returns:
            Path to saved figure if save=True, else None
        """
        self._setup_matplotlib()

        if not all_metrics:
            logger.warning("No metrics to plot")
            return None

        # Prepare data
        metrics_data = []
        for name, metrics in all_metrics.items():
            metrics_dict: dict[str, Any] = {"model": name}
            metrics_dict.update(metrics.to_dict())
            metrics_data.append(metrics_dict)

        df = pd.DataFrame(metrics_data)

        # Determine which metrics to plot (exclude ROC-AUC if not available for all)
        metrics_to_plot = ["accuracy", "precision", "recall", "f1_score"]
        if df["roc_auc"].notna().all():
            metrics_to_plot.append("roc_auc")

        # Create subplot for each metric
        n_metrics = len(metrics_to_plot)
        fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 6))

        if n_metrics == 1:
            axes = [axes]

        for ax, metric in zip(axes, metrics_to_plot):
            df_sorted = df.sort_values(metric, ascending=False)
            bars = ax.bar(df_sorted["model"], df_sorted[metric], color="steelblue")

            # Highlight best model
            max_idx = df_sorted[metric].idxmax()
            bars[df_sorted.index.get_loc(max_idx)].set_color("darkgreen")

            ax.set_ylabel(metric.replace("_", " ").title(), fontsize=11)
            ax.set_ylim([0, 1.1])
            ax.set_xticklabels(df_sorted["model"], rotation=45, ha="right")
            ax.grid(axis="y", alpha=0.3)

            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height,
                    f"{height:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )

        fig.suptitle("Model Performance Comparison", fontsize=16, fontweight="bold")
        plt.tight_layout()

        if save:
            figures_dir = self._ensure_figures_dir()
            filename = f"models_comparison.{reports_config.figure_format}"
            filepath = figures_dir / filename
            plt.savefig(filepath, dpi=reports_config.figure_dpi, bbox_inches="tight")
            logger.info("Saved models comparison: %s", filepath)
            plt.close()
            return filepath
        else:
            plt.show()
            return None
