import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from models.perceptron import (
    MultiClassPerceptron,
    prepare_multiclass_dataset
)

from utils.dataset import test_loader

from utils.evaluation import plot_confusion_matrix

from utils.error_analysis import (
    get_misclassified_samples,
    get_most_confused_classes,
    classwise_error_analysis,
    plot_misclassified_images,
    plot_classwise_error_rates
)

from evaluation.evaluate_perceptron import (
    evaluate_model,
    benchmark_inference,
    save_evaluation_results
)


CHECKPOINT_DIR = BASE_DIR / "checkpoints"
REPORT_DIR = BASE_DIR / "reports" / "perceptron"


def main() -> None:

    # =====================================================
    # 1. Load saved model
    # =====================================================

    checkpoint_path = CHECKPOINT_DIR / "perceptron.npz"

    model = MultiClassPerceptron.load(checkpoint_path)

    # =====================================================
    # 2. Prepare test dataset
    # =====================================================

    X_test, y_test = prepare_multiclass_dataset(test_loader)

    print("\nTest Dataset")
    print("=" * 60)

    print(f"Features: {X_test.shape}")
    print(f"Labels: {y_test.shape}")
    print(f"Total Samples: {len(X_test):,}")

    # =====================================================
    # 3. Evaluate trained model
    # =====================================================

    evaluation_results = evaluate_model(
        model,
        X_test,
        y_test
    )

    y_pred = evaluation_results["predictions"]

    cm = evaluation_results["confusion_matrix"]

    # =====================================================
    # 4. Print classification report
    # =====================================================

    print("\nClassification Report")
    print("=" * 60)

    print(evaluation_results["classification_report"])

    # =====================================================
    # 5. Benchmark inference
    # =====================================================

    benchmark_results = benchmark_inference(
        model,
        X_test,
        repeats=10
    )

    # Benchmark individual image inference
    single_sample_benchmark = benchmark_inference(
        model,
        X_test[:1],
        repeats=100
    )

    # =====================================================
    # 6. Calculate trainable parameters
    # =====================================================

    total_parameters = model.weights.size + model.bias.size

    # =====================================================
    # 7. Print performance summary
    # =====================================================

    print("\nPerformance Summary")
    print("=" * 60)

    print(f"Total Parameters: {total_parameters:,}")

    print(
        f"Accuracy: "
        f"{evaluation_results['accuracy']:.2%}"
    )

    print(
        f"Macro Precision: "
        f"{evaluation_results['macro_precision']:.4f}"
    )

    print(
        f"Macro Recall: "
        f"{evaluation_results['macro_recall']:.4f}"
    )

    print(
        f"Macro F1-score: "
        f"{evaluation_results['macro_f1']:.4f}"
    )

    print(
        f"Batch Inference Time: "
        f"{benchmark_results['avg_inference_time'] * 1000:.4f} ms"
    )

    print(
        f"Amortized Latency Per Sample: "
        f"{benchmark_results['latency_per_sample'] * 1e6:.4f} µs"
    )

    print(
        f"Single Image Inference Time: "
        f"{single_sample_benchmark['avg_inference_time'] * 1e6:.4f} µs"
    )

    print(
        f"Throughput: "
        f"{benchmark_results['throughput']:.2f} samples/sec"
    )

    # =====================================================
    # 8. Extract misclassified samples
    # =====================================================

    misclassified = get_misclassified_samples(
        X_test,
        y_test,
        y_pred
    )

    total_samples = len(X_test)
    total_errors = misclassified["count"]
    total_correct = total_samples - total_errors

    overall_error_rate = total_errors / total_samples

    print("\nMisclassification Summary")
    print("=" * 60)

    print(f"Total Samples: {total_samples:,}")
    print(f"Correct Predictions: {total_correct:,}")
    print(f"Incorrect Predictions: {total_errors:,}")
    print(f"Error Rate: {overall_error_rate:.2%}")

    # =====================================================
    # 9. Identify most confused class pairs
    # =====================================================

    confused_classes = get_most_confused_classes(
        cm,
        top_k=5
    )

    print("\nTop 5 Most Confused Class Pairs")
    print("=" * 60)

    for rank, pair in enumerate(confused_classes, start=1):

        print(
            f"{rank}. "
            f"Actual {pair['actual_class']} -> "
            f"Predicted {pair['predicted_class']} | "
            f"Errors: {pair['count']}"
        )

    # =====================================================
    # 10. Calculate classwise error rates
    # =====================================================

    class_results = classwise_error_analysis(cm)

    print("\nClasswise Error Analysis")
    print("=" * 65)

    print(
        f"{'Class':<8}"
        f"{'Support':<10}"
        f"{'Correct':<10}"
        f"{'Incorrect':<12}"
        f"{'Error Rate':<12}"
    )

    for result in class_results:

        print(
            f"{result['class']:<8}"
            f"{result['support']:<10}"
            f"{result['correct']:<10}"
            f"{result['incorrect']:<12}"
            f"{result['error_rate']:<12.2%}"
        )

    # =====================================================
    # 11. Identify hardest and easiest digits
    # =====================================================

    supported_classes = [
        result
        for result in class_results
        if result["support"] > 0
    ]

    hardest_class = (
        supported_classes[0]
        if supported_classes
        else None
    )

    easiest_class = (
        supported_classes[-1]
        if supported_classes
        else None
    )

    if hardest_class is not None:

        print(
            f"\nHardest Digit: {hardest_class['class']} "
            f"| Error Rate: {hardest_class['error_rate']:.2%}"
        )

    if easiest_class is not None:

        print(
            f"Easiest Digit: {easiest_class['class']} "
            f"| Error Rate: {easiest_class['error_rate']:.2%}"
        )

    # =====================================================
    # 12. Create error analysis report
    # =====================================================

    error_analysis_report = {
        "total_samples": total_samples,
        "total_correct": total_correct,
        "total_misclassified": total_errors,
        "overall_error_rate": overall_error_rate,
        "hardest_class": hardest_class,
        "easiest_class": easiest_class,
        "most_confused_classes": confused_classes,
        "classwise_errors": class_results,
        "misclassified_indices": misclassified["indices"],
        "actual_labels": misclassified["actual_labels"],
        "predicted_labels": misclassified["predicted_labels"]
    }

    # =====================================================
    # 13. Create comprehensive report
    # =====================================================

    final_report = {
        "model_name": "MultiClassPerceptron",
        "dataset": "MNIST",

        "model_configuration": {
            "input_size": model.weights.shape[0],
            "num_classes": model.weights.shape[1],
            "learning_rate": model.learning_rate,
            "total_parameters": total_parameters
        },

        "evaluation": evaluation_results,

        "benchmark": benchmark_results,

        "single_sample_benchmark": single_sample_benchmark,

        "error_analysis": error_analysis_report
    }

    # =====================================================
    # 14. Save reports
    # =====================================================

    save_evaluation_results(
        final_report,
        REPORT_DIR / "perceptron_final_report.json"
    )

    save_evaluation_results(
        error_analysis_report,
        REPORT_DIR / "perceptron_error_analysis.json"
    )

    # =====================================================
    # 15. Visualize results
    # =====================================================

    plot_confusion_matrix(cm)

    plot_misclassified_images(
        misclassified,
        num_images=25,
        columns=5,
        random_state=42
    )

    plot_classwise_error_rates(class_results)

    # =====================================================
    # 16. Completion message
    # =====================================================

    print("\n" + "=" * 60)
    print("PERCEPTRON EVALUATION COMPLETED")
    print("=" * 60)

    print(f"Reports saved to: {REPORT_DIR}")


if __name__ == "__main__":
    main()