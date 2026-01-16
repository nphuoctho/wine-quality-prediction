"""Complete training pipeline orchestrator for wine quality prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import joblib

from wine_quality.config import PROJECT_ROOT, model_config
from wine_quality.evaluation import ModelEvaluator
from wine_quality.mlflow_tracker import MLflowTracker
from wine_quality.preprocess import (
    PreprocessingConfig,
    load_prepared_data,
    prepare_data,
)
from wine_quality.train import build_model_candidates, train_all_models
from wine_quality.utils.logger import LoggerFactory
from wine_quality.visualization import ModelVisualizer

logger = LoggerFactory.get_logger(__name__)


class WineQualityPipeline:
    """Complete ML pipeline for wine quality prediction."""

    def __init__(
        self,
        preprocessing_config: PreprocessingConfig | None = None,
        use_mlflow: bool = True,
        mlflow_experiment_name: str = "wine_quality_prediction",
        generate_visualizations: bool = True,
    ):
        """Initialize the pipeline.

        Args:
            preprocessing_config: Configuration for preprocessing
            use_mlflow: Whether to enable MLflow tracking
            mlflow_experiment_name: Name for MLflow experiment
            generate_visualizations: Whether to generate visualization figures
        """
        self.preprocessing_config = preprocessing_config or PreprocessingConfig()
        self.use_mlflow = use_mlflow
        self.generate_visualizations = generate_visualizations

        # Initialize MLflow tracker
        self.mlflow_tracker = (
            MLflowTracker(experiment_name=mlflow_experiment_name)
            if use_mlflow
            else None
        )

        # Pipeline state
        self.X_train: Any = None
        self.X_test: Any = None
        self.y_train: Any = None
        self.y_test: Any = None
        self.preprocessor: Any = None  # WinePreprocessor | None
        self.trained_models: Dict[str, Any] = {}
        self.all_metrics: Dict[str, Any] = {}  # Dict[str, ModelMetrics]
        self.all_figures: Dict[str, Dict[str, Path]] = {}
        self.best_model_name: str | None = None
        self.best_metrics: Any = None  # ModelMetrics | None

    def _get_or_prepare_data(self) -> None:
        """Step 1: Load preprocessed data or prepare from raw data."""
        logger.info("=" * 80)
        logger.info("STEP 1: Data Preparation")
        logger.info("=" * 80)

        try:
            logger.info("Attempting to load preprocessed data...")
            (
                self.X_train,
                self.X_test,
                self.y_train,
                self.y_test,
                self.preprocessor,
            ) = load_prepared_data()
            logger.info("Successfully loaded preprocessed data from disk")
        except FileNotFoundError:
            logger.info("Preprocessed data not found. Preparing from raw data...")
            (
                self.X_train,
                self.X_test,
                self.y_train,
                self.y_test,
                self.preprocessor,
            ) = prepare_data(self.preprocessing_config)

        logger.info(
            "Data shapes - Train: %s, Test: %s", self.X_train.shape, self.X_test.shape
        )
        logger.info(
            "Target distribution - Train: %s", dict(self.y_train.value_counts())
        )

    def _train_models(self) -> None:
        """Step 2: Train all candidate models."""
        logger.info("=" * 80)
        logger.info("STEP 2: Model Training")
        logger.info("=" * 80)

        models = build_model_candidates()
        logger.info("Training %d models...", len(models))

        self.trained_models = train_all_models(
            models=models,
            X_train=self.X_train,
            y_train=self.y_train,
        )

        logger.info("All models trained successfully")

    def _evaluate_models(self) -> None:
        """Step 3: Evaluate all trained models."""
        logger.info("=" * 80)
        logger.info("STEP 3: Model Evaluation")
        logger.info("=" * 80)

        if self.y_train is None or self.X_test is None or self.y_test is None:
            raise RuntimeError("Data not prepared. Run _get_or_prepare_data first.")

        num_classes = self.y_train.nunique()
        evaluator = ModelEvaluator(num_classes=num_classes)

        self.all_metrics = evaluator.evaluate_all_models(
            models=self.trained_models,
            X_test=self.X_test,
            y_test=self.y_test,
        )

        # Print comparison
        evaluator.print_comparison(self.all_metrics)

    def _generate_visualizations(self) -> None:
        """Step 4: Generate and save visualizations."""
        if not self.generate_visualizations:
            logger.info("=" * 80)
            logger.info("STEP 4: Visualization (SKIPPED)")
            logger.info("=" * 80)
            return

        logger.info("=" * 80)
        logger.info("STEP 4: Generate Visualizations")
        logger.info("=" * 80)

        if self.y_train is None or self.X_test is None or self.y_test is None:
            raise RuntimeError("Data not prepared. Run _get_or_prepare_data first.")

        num_classes = self.y_train.nunique()
        visualizer = ModelVisualizer(num_classes=num_classes)

        # Get feature names
        feature_names = (
            self.X_train.columns.tolist() if hasattr(self.X_train, "columns") else None
        )

        # Generate all visualizations
        self.all_figures = visualizer.plot_all_visualizations(
            models=self.trained_models,
            X_test=self.X_test,
            y_test=self.y_test,
            feature_names=feature_names,
        )

        # Generate comparison plot
        comparison_path = visualizer.plot_models_comparison(self.all_metrics, save=True)
        if comparison_path:
            self.all_figures["_comparison"] = {"models_comparison": comparison_path}

        logger.info("All visualizations generated and saved")

    def _log_to_mlflow(self) -> None:
        """Step 5: Log models, metrics, and figures to MLflow."""
        logger.info("=" * 80)
        logger.info("STEP 5: MLflow Logging")
        logger.info("=" * 80)

        if self.mlflow_tracker and self.mlflow_tracker.enabled:
            # Log models and metrics
            self.mlflow_tracker.log_all_models(
                models=self.trained_models,
                all_metrics=self.all_metrics,
                preprocessing_config=self.preprocessing_config,
            )

            # Log figures if generated
            if self.all_figures:
                self.mlflow_tracker.log_figures(self.all_figures)
        else:
            logger.info("MLflow tracking disabled - skipping")

    def _save_models(self) -> None:
        """Step 6: Save all trained models to disk."""
        logger.info("=" * 80)
        logger.info("STEP 6: Save Models")
        logger.info("=" * 80)

        models_dir = self._resolve_models_dir()
        extension = "joblib" if model_config.save_format == "joblib" else "pkl"

        # Save all models
        for model_name, model in self.trained_models.items():
            model_path = (
                models_dir / f"{model_config.model_name}_{model_name}.{extension}"
            )
            self._save_artifact(model, model_path)

        # Save preprocessor
        preprocessor_path = (
            models_dir / f"{model_config.model_name}_preprocessor.{extension}"
        )
        self._save_artifact(self.preprocessor, preprocessor_path)

        logger.info("Saved %d models to %s", len(self.trained_models), models_dir)

    def _select_and_save_best_model(self) -> None:
        """Step 7: Select best model and save as default."""
        logger.info("=" * 80)
        logger.info("STEP 7: Select Best Model")
        logger.info("=" * 80)

        if self.y_train is None:
            raise RuntimeError("Data not prepared. Run _get_or_prepare_data first.")

        evaluator = ModelEvaluator(num_classes=self.y_train.nunique())
        self.best_model_name, self.best_metrics = evaluator.select_best_model(
            self.all_metrics,
            criterion="f1_score",
        )

        logger.info("Best model: %s", self.best_model_name)
        if self.best_metrics:
            logger.info("Best F1-score: %.4f", self.best_metrics.f1_score)

        # Save best model with special name
        models_dir = self._resolve_models_dir()
        extension = "joblib" if model_config.save_format == "joblib" else "pkl"

        best_model = self.trained_models[self.best_model_name]
        best_model_path = models_dir / f"{model_config.model_name}_best.{extension}"
        self._save_artifact(best_model, best_model_path)

        # Log to MLflow
        if self.mlflow_tracker and self.mlflow_tracker.enabled and self.best_metrics:
            self.mlflow_tracker.log_best_model(self.best_model_name, self.best_metrics)

    def _resolve_models_dir(self) -> Path:
        """Resolve and create models directory."""
        models_dir = model_config.models_dir
        if not models_dir.is_absolute():
            models_dir = PROJECT_ROOT / models_dir
        models_dir.mkdir(parents=True, exist_ok=True)
        return models_dir

    def _save_artifact(self, obj: Any, path: Path) -> None:
        """Save artifact to disk."""
        joblib.dump(obj, path)
        logger.info("Saved: %s", path.name)

    def run(self) -> Dict[str, Any]:
        """Execute the complete pipeline.

        Returns:
            Dictionary containing pipeline results
        """
        logger.info("\n" + "=" * 80)
        logger.info("STARTING WINE QUALITY PREDICTION PIPELINE")
        logger.info("=" * 80 + "\n")

        try:
            # Execute pipeline steps
            self._get_or_prepare_data()
            self._train_models()
            self._evaluate_models()
            self._generate_visualizations()
            self._log_to_mlflow()
            self._save_models()
            self._select_and_save_best_model()

            logger.info("\n" + "=" * 80)
            logger.info("PIPELINE COMPLETED SUCCESSFULLY")
            logger.info("=" * 80)
            if self.best_metrics is not None:
                logger.info(
                    "Best Model: %s (F1=%.4f)",
                    self.best_model_name,
                    self.best_metrics.f1_score,
                )
            logger.info("=" * 80 + "\n")

            return {
                "best_model_name": self.best_model_name,
                "best_metrics": self.best_metrics,
                "all_metrics": self.all_metrics,
                "trained_models": self.trained_models,
                "figures": self.all_figures,
            }

        except Exception as e:
            logger.error("Pipeline failed: %s", e, exc_info=True)
            raise


def run_pipeline(
    preprocessing_config: PreprocessingConfig | None = None,
    use_mlflow: bool = True,
    generate_visualizations: bool = True,
) -> dict[str, Any]:
    """Convenience function to run the complete pipeline.

    Args:
        preprocessing_config: Preprocessing configuration
        use_mlflow: Whether to enable MLflow tracking
        generate_visualizations: Whether to generate visualization figures

    Returns:
        Pipeline results dictionary
    """
    pipeline = WineQualityPipeline(
        preprocessing_config=preprocessing_config,
        use_mlflow=use_mlflow,
        generate_visualizations=generate_visualizations,
    )
    return pipeline.run()


if __name__ == "__main__":
    # Run with binary classification
    config = PreprocessingConfig(target_strategy="binary")
    results = run_pipeline(
        preprocessing_config=config,
        use_mlflow=True,
        generate_visualizations=True,
    )

    print("\n" + "=" * 80)
    print("FINAL RESULTS")
    print("=" * 80)
    print(f"Best Model: {results['best_model_name']}")
    print(f"Best Metrics:\n{results['best_metrics']}")
    print(
        f"\nGenerated {sum(len(figs) for figs in results['figures'].values())} figures"
    )
