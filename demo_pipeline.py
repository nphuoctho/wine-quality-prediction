"""
Demo script to test the complete Wine Quality Prediction Pipeline with visualizations.

This script demonstrates how to:
1. Run the complete pipeline
2. Generate all visualizations
3. Log to MLflow
4. Access results
"""

from wine_quality.pipeline import run_pipeline
from wine_quality.preprocess import PreprocessingConfig


def main():
    """Run the complete pipeline with visualizations."""

    print("\n" + "=" * 80)
    print("WINE QUALITY PREDICTION - DEMO WITH VISUALIZATIONS")
    print("=" * 80 + "\n")

    # Configure preprocessing
    config = PreprocessingConfig(
        target_strategy="binary",  # or "multiclass", "simplified"
        scaler_type="robust",
        features_to_drop=["density"],
        features_to_log=["residual sugar", "chlorides"],
        winsorize_lower=0.01,
        winsorize_upper=0.99,
    )

    print("Configuration:")
    print(f"  Target Strategy: {config.target_strategy}")
    print(f"  Scaler Type: {config.scaler_type}")
    print(f"  Features to Drop: {config.features_to_drop}")
    print(f"  Features to Log Transform: {config.features_to_log}\n")

    # Run pipeline
    results = run_pipeline(
        preprocessing_config=config,
        use_mlflow=True,
        generate_visualizations=True,
    )

    # Display results
    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)

    print(f"\nBest Model: {results['best_model_name']}")
    print("\nBest Model Metrics:")
    print(results["best_metrics"])

    print("\n" + "-" * 80)
    print("ALL MODELS COMPARISON")
    print("-" * 80)
    for model_name, metrics in results["all_metrics"].items():
        print(f"\n{model_name}:")
        print(f"  F1-Score: {metrics.f1_score:.4f}")
        print(f"  Accuracy: {metrics.accuracy:.4f}")
        print(f"  Precision: {metrics.precision:.4f}")
        print(f"  Recall: {metrics.recall:.4f}")
        if metrics.roc_auc:
            print(f"  ROC-AUC: {metrics.roc_auc:.4f}")

    # List generated figures
    print("\n" + "-" * 80)
    print("GENERATED VISUALIZATIONS")
    print("-" * 80)

    total_figures = 0
    for model_name, figures in results["figures"].items():
        if model_name == "_comparison":
            print("\nComparison Plots:")
        else:
            print(f"\n{model_name}:")

        for fig_type, fig_path in figures.items():
            print(f"  - {fig_type}: {fig_path}")
            total_figures += 1

    print(f"\nTotal Figures Generated: {total_figures}")

    # MLflow info
    print("\n" + "=" * 80)
    print("VIEW RESULTS IN MLFLOW")
    print("=" * 80)
    print("\nTo view MLflow dashboard, run:")
    print("  mlflow ui --backend-store-uri file://./mlruns")
    print("\nThen open browser to: http://localhost:5000")
    print("\n" + "=" * 80 + "\n")


if __name__ == "__main__":
    main()
