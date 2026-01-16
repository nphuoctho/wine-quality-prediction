"""MLflow tracking module for experiment logging."""

from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    import mlflow
    from mlflow import sklearn as mlflow_sklearn

    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    mlflow_sklearn = None  # type: ignore

from wine_quality.config import PROJECT_ROOT
from wine_quality.evaluation import ModelMetrics
from wine_quality.preprocess import PreprocessingConfig
from wine_quality.utils.logger import LoggerFactory

logger = LoggerFactory.get_logger(__name__)


class MLflowTracker:
    """Tracker for logging experiments to MLflow."""

    def __init__(
        self,
        experiment_name: str = "wine_quality_prediction",
        tracking_uri: str | None = None,
    ):
        """Initialize MLflow tracker.

        Args:
            experiment_name: Name of the MLflow experiment
            tracking_uri: MLflow tracking URI (default: local mlruns folder)
        """
        if not MLFLOW_AVAILABLE:
            logger.warning(
                "MLflow not installed. Run: pip install mlflow. "
                "Tracking will be disabled."
            )
            self.enabled = False
            return

        self.enabled = True
        self.experiment_name = experiment_name

        # Set tracking URI
        if tracking_uri is None:
            tracking_uri = f"file://{PROJECT_ROOT}/mlruns"
        mlflow.set_tracking_uri(tracking_uri)

        # Set or create experiment
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if experiment is None:
            mlflow.create_experiment(experiment_name)
        mlflow.set_experiment(experiment_name)

        logger.info("MLflow tracking enabled: %s", tracking_uri)

    def log_preprocessing_config(self, config: PreprocessingConfig) -> None:
        """Log preprocessing configuration parameters."""
        if not self.enabled:
            return

        params = {
            "preprocess_target_strategy": config.target_strategy,
            "preprocess_scaler_type": config.scaler_type,
            "preprocess_features_to_drop": str(config.features_to_drop),
            "preprocess_features_to_log": str(config.features_to_log),
            "preprocess_winsorize_lower": config.winsorize_lower,
            "preprocess_winsorize_upper": config.winsorize_upper,
        }
        mlflow.log_params(params)
        logger.debug("Logged preprocessing config to MLflow")

    def log_model_with_metrics(
        self,
        model_name: str,
        model: Any,
        metrics: ModelMetrics,
        model_params: dict[str, Any] | None = None,
    ) -> None:
        """Log a model with its metrics to MLflow.

        Args:
            model_name: Name of the model
            model: Trained model instance
            metrics: Evaluation metrics
            model_params: Model hyperparameters (optional)
        """
        if not self.enabled:
            return

        with mlflow.start_run(run_name=model_name, nested=True):
            # Log model parameters
            if model_params:
                mlflow.log_params(model_params)

            # Log metrics
            mlflow.log_metrics(metrics.to_dict())

            # Log the model itself
            try:
                if mlflow_sklearn is not None:
                    mlflow_sklearn.log_model(
                        model,
                        artifact_path="model",
                        registered_model_name=f"wine_quality_{model_name}",
                    )
                    logger.info("Logged model %s to MLflow", model_name)
            except Exception as e:
                logger.warning("Could not log model %s: %s", model_name, e)

    def log_all_models(
        self,
        models: dict[str, Any],
        all_metrics: dict[str, ModelMetrics],
        preprocessing_config: PreprocessingConfig,
    ) -> None:
        """Log all models and their metrics in a single experiment run.

        Args:
            models: Dictionary of trained models
            all_metrics: Dictionary of model metrics
            preprocessing_config: Preprocessing configuration used
        """
        if not self.enabled:
            logger.info("MLflow disabled - skipping logging")
            return

        with mlflow.start_run(run_name="training_pipeline"):
            # Log preprocessing config
            self.log_preprocessing_config(preprocessing_config)

            # Log each model as nested run
            for model_name, model in models.items():
                if model_name in all_metrics:
                    metrics = all_metrics[model_name]

                    # Extract model params if available
                    model_params = None
                    if hasattr(model, "get_params"):
                        try:
                            params = model.get_params()
                            # Convert to serializable format
                            model_params = {
                                k: str(v)
                                if not isinstance(
                                    v, (int, float, str, bool, type(None))
                                )
                                else v
                                for k, v in params.items()
                            }
                        except Exception as e:
                            logger.debug(
                                "Could not extract params for %s: %s", model_name, e
                            )

                    self.log_model_with_metrics(
                        model_name, model, metrics, model_params
                    )

            logger.info(
                "Logged all models to MLflow experiment: %s", self.experiment_name
            )

    def log_best_model(
        self,
        best_model_name: str,
        best_metrics: ModelMetrics,
    ) -> None:
        """Log which model was selected as best."""
        if not self.enabled:
            return

        mlflow.log_param("best_model", best_model_name)
        mlflow.log_metric("best_f1_score", best_metrics.f1_score)
        logger.info("Logged best model selection: %s", best_model_name)

    def log_figures(
        self,
        figures: dict[str, dict[str, Path]],
    ) -> None:
        """Log visualization figures to MLflow.

        Args:
            figures: Dictionary mapping model names to their figure paths
                    e.g., {"xgboost": {"confusion_matrix": Path(...), "roc_curve": Path(...)}}
        """
        if not self.enabled:
            return

        logger.info("Logging %d models' figures to MLflow...", len(figures))

        for model_name, model_figures in figures.items():
            for figure_type, figure_path in model_figures.items():
                if figure_path and figure_path.exists():
                    try:
                        # Log as artifact with descriptive name
                        artifact_path = f"figures/{model_name}"
                        mlflow.log_artifact(str(figure_path), artifact_path)
                        logger.debug(
                            "Logged %s for %s to MLflow", figure_type, model_name
                        )
                    except Exception as e:
                        logger.warning(
                            "Could not log %s for %s: %s", figure_type, model_name, e
                        )

        logger.info("All figures logged to MLflow")
