
import numpy as np
from models.perceptron import MultiClassPerceptron

from utils.evaluation import classification_metrics, confusion_matrix,classification_report
from pathlib import Path
import json
from utils.error_analysis import (
    get_misclassified_samples,
    plot_misclassified_images,
    get_most_confused_classes,
    classwise_error_analysis,
    plot_classwise_error_rates
)
def evaluate_model(model: MultiClassPerceptron, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """
    Evaluates the performance of a trained MultiClassPerceptron model on test data.

    Args:
        model (MultiClassPerceptron): The trained perceptron model.
        X_test (np.ndarray): Test features.
        y_test (np.ndarray): True labels for the test data.

    Returns:
        dict: A dictionary containing evaluation metrics including accuracy,
              confusion matrix, and classification report.
    """
    y_pred = model.predict(X_test)
    num_classes = model.weights.shape[1]
    
    cm=confusion_matrix(y_test, y_pred,num_classes=num_classes)
    
    accuracy=np.mean(y_test == y_pred)
    
    per_class_metrics = classification_metrics(cm)
    
    macro_precision=np.mean([metrics['precision'] for metrics in per_class_metrics.values()])
    macro_recall=np.mean([metrics['recall'] for metrics in per_class_metrics.values()])
    macro_f1=np.mean([metrics['f1-score'] for metrics in per_class_metrics.values()])
    
     # 8. Return evaluation results
    return {
        "accuracy": float(accuracy),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "confusion_matrix": cm,
        "per_class_metrics": per_class_metrics,
        "predictions": y_pred,
        "classification_report": classification_report(cm)
    }

def save_evaluation_results(
    results: dict,
    file_path: str | Path
) -> None:
    """
    Saves model evaluation results to a JSON file.
    """

    # 1. Convert file_path to Path
    file_path = Path(file_path)

    # 2. Create parent directories
    file_path.parent.mkdir(parents=True, exist_ok=True)

    # 3. Create a copy of results
    serializable_results = results.copy()

    # 4. Convert NumPy arrays and scalars
    # into JSON-compatible values
    def convert(value):

        if isinstance(value, np.ndarray):
            return value.tolist()

        if isinstance(value, np.generic):
            return value.item()

        if isinstance(value, dict):
            return {
                convert(key): convert(val)
                for key, val in value.items()
            }

        if isinstance(value, (list, tuple)):
            return [convert(item) for item in value]

        return value

    serializable_results = convert(serializable_results)

    # 5. Save using json.dump()
    with file_path.open("w", encoding="utf-8") as file:
        json.dump(serializable_results, file, indent=4)

    print(f"Evaluation results saved to: {file_path}")
    
    
import time
import numpy as np

from models.perceptron import MultiClassPerceptron


def benchmark_inference(
    model: MultiClassPerceptron,
    X: np.ndarray,
    repeats: int = 10
) -> dict:
    """
    Benchmarks the inference performance of a trained model.
    """

    if repeats <= 0:
        raise ValueError("Repeats must be greater than zero")

    if X.ndim != 2 or len(X) == 0:
        raise ValueError("X must be a non-empty 2D array")

    # 1. Perform a warm-up prediction
    model.predict(X)

    inference_times = []

    # 2. Measure prediction time for each repetition
    for _ in range(repeats):

        start_time = time.perf_counter()

        model.predict(X)

        end_time = time.perf_counter()

        inference_times.append(end_time - start_time)

    # 3. Calculate average inference time
    avg_inference_time = np.mean(inference_times)

    # 4. Calculate latency per sample
    num_samples = X.shape[0]

    latency_per_sample = avg_inference_time / num_samples

    # 5. Calculate throughput
    throughput = num_samples / avg_inference_time

    # 6. Return benchmark results
    return {
        "num_samples": num_samples,
        "repeats": repeats,
        "avg_inference_time": float(avg_inference_time),
        "latency_per_sample": float(latency_per_sample),
        "throughput": float(throughput),
        "inference_times": inference_times
    }