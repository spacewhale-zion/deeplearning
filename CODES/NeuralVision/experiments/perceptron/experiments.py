import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import csv
import time
import numpy as np
from models.perceptron import MultiClassPerceptron
from models.perceptron import prepare_multiclass_dataset        
from utils.dataset import train_loader, validation_loader
def run_experiment(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    learning_rate: float = 0.01,
    epochs: int = 20,
    shuffle: bool = True,
    initialization: str = "zeros",
    random_state: int = 42
) -> dict:

    model = MultiClassPerceptron(
        input_size=X_train.shape[1],
        num_classes=10,
        learning_rate=learning_rate,
        initialization=initialization,
        random_state=random_state
    )

    start_time = time.perf_counter()

    model.fit(
        X_train,
        y_train,
        epochs=epochs,
        shuffle=shuffle,
        random_state=random_state
    )

    training_duration = (
        time.perf_counter() - start_time
    )

    training_accuracy = model.accuracy(
        X_train, y_train
    )

    validation_accuracy = model.accuracy(
        X_val, y_val
    )

    return {
        "learning_rate": learning_rate,
        "epochs": epochs,
        "shuffle": shuffle,
        "initialization": initialization,
        "random_state": random_state,
        "train_accuracy": float(training_accuracy),
        "val_accuracy": float(validation_accuracy),
        "training_time": training_duration
    }
    
    
def experiment_epochs(X_train,y_train,X_val,y_val,learning_rate:float=0.01,epoch_list:tuple=(5,10,20,50))->list:
    """
    Runs experiments with different numbers of epochs and collects results.

    Args:
        X_train (np.ndarray): Training features.
        y_train (np.ndarray): Training labels.
        X_val (np.ndarray): Validation features.
        y_val (np.ndarray): Validation labels.
        learning_rate (float): Learning rate for the perceptron.
        epoch_list (list): List of epoch values to experiment with.

    Returns:
        list: A list of dictionaries containing results for each epoch setting.
    """
    
    results=[]
    
    for epochs in epoch_list:
        result=run_experiment(X_train,y_train,X_val,y_val,learning_rate=learning_rate,epochs=epochs)
        results.append(result)
        
    return results

def experiment_learning_rates(X_train,y_train,X_val,y_val,learning_rate_list:tuple=(0.001,0.01,0.1,1),epochs:int=20)->list:
    """
    Runs experiments with different learning rates and collects results.

    Args:
        X_train (np.ndarray): Training features.
        y_train (np.ndarray): Training labels.
        X_val (np.ndarray): Validation features.
        y_val (np.ndarray): Validation labels.
        learning_rate_list (list): List of learning rate values to experiment with.
        epochs (int): Number of training epochs.

    Returns:
        list: A list of dictionaries containing results for each learning rate setting.
    """
    
    results=[]
    
    for lr in learning_rate_list:
        result=run_experiment(X_train,y_train,X_val,y_val,learning_rate=lr,epochs=epochs)
        results.append(result)
        
    return results

def experiment_shuffling(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray
) -> list[dict]:

    configurations = [
        (False, 42),
        (True, 42),
        (True, 123),
        (True, 2026)
    ]

    results = []

    for shuffle, random_state in configurations:

        result = run_experiment(X_train, y_train, X_val, y_val, shuffle=shuffle, random_state=random_state)

        results.append(result)


    return results

def experiment_initialization(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray
) -> list[dict]:

    initializations = ["zeros", "random"]

    learning_rates = [0.001, 0.01]

    results = []

    for initialization in initializations:

        for learning_rate in learning_rates:

            result=run_experiment(X_train, y_train, X_val, y_val, learning_rate=learning_rate, initialization=initialization)
           

            results.append(result)


    return results

def get_best_experiment(
    results: list[dict],
    metric: str = "val_accuracy",
    maximize: bool = True
) -> dict:

    if not results:
        raise ValueError("The results list is empty.")

    if any(metric not in result for result in results):
        raise ValueError(f"Unknown metric: {metric}")

    selector = max if maximize else min

    return selector(
        results,
        key=lambda result: result[metric]
    )



def save_experiment_results(
    results: list[dict],
    filename: str = "experiment_results.csv"
) -> None:

    path = Path(filename)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if not results:
        path.write_text("", encoding="utf-8")
        return

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    
    
if __name__ == "__main__":

    X_train, y_train = prepare_multiclass_dataset(
        train_loader
    )

    X_val, y_val = prepare_multiclass_dataset(
        validation_loader
    )

    # TODO 1: Run epoch experiments
    epoch_results = experiment_epochs(X_train, y_train, X_val, y_val)

    # TODO 2: Run learning rate experiments
    learning_rate_results = experiment_learning_rates(X_train, y_train, X_val, y_val)

    # TODO 3: Run shuffling experiments
    shuffling_results = experiment_shuffling(X_train, y_train, X_val, y_val)

    # TODO 4: Run initialization experiments
    initialization_results = experiment_initialization(X_train, y_train, X_val, y_val)

    # TODO 5: Combine all experiment results
    all_results = epoch_results + learning_rate_results + shuffling_results + initialization_results

    # TODO 6: Find the best experiment
    best_experiment = get_best_experiment(all_results, metric="val_accuracy", maximize=True)
    # TODO 7: Print the best configuration
    print("Best Experiment Configuration:")
    for key, value in best_experiment.items():
        print(f"{key}: {value}")
    # TODO 8: Save results as CSV
    save_experiment_results(all_results, "results/all_experiment_results.csv")
    
