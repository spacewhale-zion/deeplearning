import numpy as np


def get_misclassified_samples(
    X: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> dict:
    """
    Extracts incorrectly classified samples.

    Args:
        X: Input features.
        y_true: Actual labels.
        y_pred: Predicted labels.

    Returns:
        Dictionary containing misclassified samples,
        indices and corresponding labels.
    """

    # 1. Validate input dimensions
    if X.ndim != 2:
        raise ValueError("X must be a 2D array")

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("Labels must be 1D arrays")

    # 2. Validate matching sample counts
    if not (len(X) == len(y_true) == len(y_pred)):
        raise ValueError("Input and label sample counts must match")

    # 3. Create misclassification mask
    mask = y_true != y_pred

    # 4. Extract misclassified indices
    indices = np.where(mask)[0]

    # 5. Extract misclassified images
    misclassified_images = X[mask]

    # 6. Extract actual and predicted labels
    actual_labels = y_true[mask]
    predicted_labels = y_pred[mask]

    # 7. Return results
    return {
        "images": misclassified_images,
        "indices": indices,
        "actual_labels": actual_labels,
        "predicted_labels": predicted_labels,
        "count": len(indices)
    }
    
import numpy as np
import matplotlib.pyplot as plt


def plot_misclassified_images(
    misclassified: dict,
    num_images: int = 25,
    columns: int = 5,
    random_state: int = 42
) -> None:
    """
    Displays randomly selected misclassified images
    with actual and predicted class labels.
    """

    # 1. Extract images and labels
    images = misclassified["images"]
    actual_labels = misclassified["actual_labels"]
    predicted_labels = misclassified["predicted_labels"]

    if num_images <= 0 or columns <= 0:
        raise ValueError("num_images and columns must be positive")

    # 2. Handle zero misclassified samples
    if len(images) == 0:
        print("No misclassified images found.")
        return

    # 3. Limit the requested number of images
    num_images = min(num_images, len(images))

    # 4. Randomly select images without replacement
    rng = np.random.default_rng(random_state)

    indices = rng.choice(
        len(images),
        size=num_images,
        replace=False
    )

    # 5. Calculate the number of subplot rows
    rows = (num_images + columns - 1) // columns

    # 6. Create matplotlib subplots
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(columns * 2.5, rows * 2.8),
        squeeze=False
    )

    axes = axes.flatten()

    # 7. Reshape and display each image
    for i, idx in enumerate(indices):

        image = images[idx].reshape(28, 28)

        axes[i].imshow(image, cmap="gray")

        # 8. Display actual and predicted labels
        axes[i].set_title(
            f"Actual: {actual_labels[idx]}\n"
            f"Predicted: {predicted_labels[idx]}",
            color="red"
        )

        axes[i].axis("off")

    # 9. Hide unused subplots
    for i in range(num_images, len(axes)):
        axes[i].axis("off")

    # 10. Display the figure
    fig.suptitle("Misclassified MNIST Images", fontsize=16)

    plt.tight_layout()
    plt.show()
    


def get_most_confused_classes(
    matrix: np.ndarray,
    top_k: int = 5
) -> list[dict]:
    """
    Identifies the most frequently confused
    actual-predicted class pairs.
    """

    # 1. Validate that the matrix is square
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Confusion matrix must be square")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    # 2. Create a copy of the matrix
    error_matrix = matrix.copy()

    # 3. Set diagonal elements to zero
    np.fill_diagonal(error_matrix, 0)

    # 4. Extract nonzero off-diagonal pairs
    actual_indices, predicted_indices = np.nonzero(error_matrix)

    confused_pairs = []

    for actual, predicted in zip(actual_indices, predicted_indices):

        confused_pairs.append({
            "actual_class": int(actual),
            "predicted_class": int(predicted),
            "count": int(error_matrix[actual, predicted])
        })

    # 5. Sort pairs by error count
    confused_pairs.sort(
        key=lambda pair: pair["count"],
        reverse=True
    )

    # 6. Return the top-k pairs
    return confused_pairs[:top_k]

def classwise_error_analysis(
    matrix: np.ndarray
) -> list[dict]:
    """
    Calculates classification errors for each class
    and ranks classes by descending error rate.
    """

    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Confusion matrix must be square")

    results = []
    num_classes = matrix.shape[0]

    # 1. Iterate through every class
    for c in range(num_classes):

        # 2. Calculate class support
        support = np.sum(matrix[c, :])

        # 3. Calculate correct predictions
        correct = matrix[c, c]

        # 4. Calculate incorrect predictions
        incorrect = support - correct

        # 5. Calculate error rate
        error_rate = incorrect / support if support > 0 else 0.0

        # 6. Store each class's results
        results.append({
            "class": c,
            "support": int(support),
            "correct": int(correct),
            "incorrect": int(incorrect),
            "error_rate": float(error_rate)
        })

    # 7. Sort by descending error rate
    results.sort(
        key=lambda result: result["error_rate"],
        reverse=True
    )

    return results

import matplotlib.pyplot as plt


def plot_classwise_error_rates(
    class_results: list[dict]
) -> None:
    """
    Displays classification error rates for each class
    using a horizontal bar chart.
    """

    if not class_results:
        print("No classwise results available.")
        return

    # 1. Extract class labels
    classes = [
        str(result["class"])
        for result in class_results
    ]

    # 2. Extract error rates
    error_rates = [
        result["error_rate"]
        for result in class_results
    ]

    # 3. Convert error rates to percentages
    error_percentages = [
        rate * 100
        for rate in error_rates
    ]

    # 4. Create a horizontal bar chart
    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.barh(
        classes,
        error_percentages,
        color="tomato",
        edgecolor="black"
    )

    # 5. Add titles and labels
    ax.set_title("Classwise Error Rates")
    ax.set_xlabel("Error Rate (%)")
    ax.set_ylabel("Digit Class")

    ax.bar_label(bars, fmt="%.2f%%", padding=3)

    # Display the highest error rate at the top
    ax.invert_yaxis()

    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    ax.margins(x=0.15)

    # 6. Display the plot
    plt.tight_layout()
    plt.show()