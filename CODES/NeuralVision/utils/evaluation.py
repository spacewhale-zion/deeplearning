import numpy as np
import matplotlib.pyplot as plt

def confusion_matrix(y_true:np.ndarray,y_pred:np.ndarray,num_classes:int=10)->np.ndarray:
    """
    Computes the confusion matrix for a multi-class classification problem.

    Args:
        y_true (np.ndarray): True labels of shape (num_samples,).
        y_pred (np.ndarray): Predicted labels of shape (num_samples,).
        num_classes (int): Number of classes.

    Returns:
        np.ndarray: Confusion matrix of shape (num_classes, num_classes).
    """
    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("Labels must be one-dimensional.")
    
    if len(y_true) != len(y_pred):
        raise ValueError("Length of y_true and y_pred must be the same.")
    
    if not (np.issubdtype(y_true.dtype, np.integer)and np.issubdtype(y_pred.dtype, np.integer)):             
        raise ValueError("Labels must be integers.")
    
    if labels_out_of_range(y_true, num_classes) or labels_out_of_range(y_pred, num_classes):
        raise ValueError(f"Labels must be in the range [0, {num_classes - 1}].")
    
    cm = np.zeros((num_classes, num_classes), dtype=int)
    
    for true,pred in zip(y_true,y_pred):
        cm[true,pred]+=1
        
    return cm                           

def labels_out_of_range(labels:np.ndarray,num_classes:int)->bool:
    """
    Checks if any label in the array is out of the valid range [0, num_classes - 1].

    Args:
        labels (np.ndarray): Array of labels to check.
        num_classes (int): Number of classes.

    Returns:
        bool: True if any label is out of range, False otherwise.
    """
    return np.any((labels < 0) | (labels >= num_classes))

def classification_metrics(matrix:np.ndarray)->dict:
    """
    Generates a classification report containing precision, recall, and F1-score for each class.

    Args:
        matrix (np.ndarray): Confusion matrix of shape (num_classes, num_classes).
        num_classes (int): Number of classes.

    Returns:
        dict: A dictionary containing precision, recall, and F1-score for each class.
    """
    metrics={}
    num_classes=matrix.shape[0]
    for c in range(num_classes):
        tp=matrix[c,c]
        fp=np.sum(matrix[:,c])-tp
        fn=np.sum(matrix[c,:])-tp
        
        precision= tp/(tp+fp) if (tp+fp)>0 else 0
        recall=tp/(tp+fn) if (tp+fn)>0 else 0
        f1_score=2*(precision*recall)/(precision+recall) if (precision+recall)>0 else 0
        support=np.sum(matrix[c,:])
        
        metrics[c]={
            "precision":precision,
            "recall":recall,
            "f1-score":f1_score,
            "support":support
        }
        
    return metrics
        
    
def classification_report(matrix: np.ndarray) -> str:
    """
    Generates a formatted classification report
    from the confusion matrix.

    Args:
        matrix (np.ndarray): Confusion matrix of shape
                             (num_classes, num_classes).

    Returns:
        str: Formatted classification report.
    """

    class_metrics = classification_metrics(matrix)

    report = (
        f"{'Class':<10}"
        f"{'Precision':<13}"
        f"{'Recall':<10}"
        f"{'F1-Score':<12}"
        f"{'Support':<7}\n"
    )

    report += "-" * 52 + "\n"

    for c, metrics in class_metrics.items():
        report += (
            f"{c:<10}"
            f"{metrics['precision']:<13.4f}"
            f"{metrics['recall']:<10.4f}"
            f"{metrics['f1-score']:<12.4f}"
            f"{metrics['support']:<7}\n"
        )

    report += "-" * 52 + "\n"

    # Overall accuracy
    correct_predictions = np.trace(matrix)
    total_samples = np.sum(matrix)

    accuracy = (
        correct_predictions / total_samples
        if total_samples > 0
        else 0.0
    )

    # Macro averages
    macro_precision = (
        np.mean([m["precision"] for m in class_metrics.values()])
        if class_metrics
        else 0.0
    )

    macro_recall = (
        np.mean([m["recall"] for m in class_metrics.values()])
        if class_metrics
        else 0.0
    )

    macro_f1_score = (
        np.mean([m["f1-score"] for m in class_metrics.values()])
        if class_metrics
        else 0.0
    )

    report += f"{'Accuracy:':<18}{accuracy:.4f}\n"
    report += f"{'Macro Precision:':<18}{macro_precision:.4f}\n"
    report += f"{'Macro Recall:':<18}{macro_recall:.4f}\n"
    report += f"{'Macro F1 Score:':<18}{macro_f1_score:.4f}\n"
    report += f"{'Total Samples:':<18}{total_samples}\n"

    return report



def plot_confusion_matrix(matrix: np.ndarray) -> None:
    """
    Plots the confusion matrix using matplotlib.

    Args:
        matrix (np.ndarray): Confusion matrix of shape (num_classes, num_classes).
    """
    num_classes = matrix.shape[0]
    plt.figure(figsize=(8,6))
    plt.imshow(matrix, cmap=plt.cm.Blues)
    plt.colorbar()
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    
    plt.xticks(range(num_classes))
    plt.yticks(range(num_classes))
    threshold = matrix.max() / 2.0
    
    for i in range(num_classes):
        for j in range(num_classes):
            plt.text(j, i, format(matrix[i, j], 'd'),
                     ha="center", va="center",
                     color="white" if matrix[i, j] > threshold else "black")
            
    plt.tight_layout()
    plt.show()
    
    
def plot_training_history(history: dict) -> None:
    """
    Plots the training history of accuracy and errors over epochs.

    Args:
        history (dict): A dictionary containing 'accuracy' and 'errors'
    """
    
    epoch= range(1,len(history["accuracy"])+1)
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    
    axes[0].plot(epoch,history["accuracy"],marker="o",color="green",label="Training Accuracy")
    axes[0].set_title("Training Accuracy over Epochs")
    axes[0].set_xlabel("Epochs")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(True,alpha=0.3)
    axes[0].legend()
    
    axes[1].plot(epoch,history["errors"],marker="o",color="red",label="Training Errors")
    
    axes[1].set_title("Training Errors over Epochs")
    axes[1].set_xlabel("Epochs")
    axes[1].set_ylabel("Errors")
    axes[1].grid(True,alpha=0.3)
    axes[1].legend()
    
    plt.tight_layout()
    plt.show()
    
    
