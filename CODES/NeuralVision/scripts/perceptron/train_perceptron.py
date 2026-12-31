import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from utils.dataset import (
    train_loader,
    validation_loader
)

from models.perceptron import (
    MultiClassPerceptron,
    prepare_multiclass_dataset
)

from utils.evaluation import plot_training_history

from experiments.perceptron.experiments import (
    run_experiment,
    get_best_experiment
)

from evaluation.evaluate_perceptron import save_evaluation_results


CHECKPOINT_DIR = BASE_DIR / "checkpoints"
REPORT_DIR = BASE_DIR / "reports" / "perceptron"


def main() -> None:

    # =====================================================
    # 1. Prepare datasets
    # =====================================================

    print("Preparing datasets...")

    X_train, y_train = prepare_multiclass_dataset(train_loader)

    X_val, y_val = prepare_multiclass_dataset(validation_loader)

    print("\nDataset Summary")
    print("=" * 60)

    print(f"Training Features: {X_train.shape}")
    print(f"Training Labels: {y_train.shape}")

    print(f"Validation Features: {X_val.shape}")
    print(f"Validation Labels: {y_val.shape}")

    # =====================================================
    # 2. Define experiment configurations
    # =====================================================

    configurations = [
        {
            "learning_rate": 0.001,
            "epochs": 20,
            "shuffle": True,
            "random_state": 42
        },
        {
            "learning_rate": 0.01,
            "epochs": 20,
            "shuffle": True,
            "random_state": 42
        },
        {
            "learning_rate": 0.1,
            "epochs": 20,
            "shuffle": True,
            "random_state": 42
        },
        {
            "learning_rate": 0.01,
            "epochs": 30,
            "shuffle": True,
            "random_state": 42
        }
    ]

    # =====================================================
    # 3. Conduct experiments
    # =====================================================

    results = []

    for i, config in enumerate(configurations, start=1):

        print("\n" + "=" * 60)

        print(
            f"Experiment {i}/{len(configurations)}"
        )

        print("=" * 60)

        print(f"Configuration: {config}")

        result = run_experiment(
            X_train,
            y_train,
            X_val,
            y_val,
            **config
        )

        results.append(result)

    # =====================================================
    # 4. Print experiment comparison
    # =====================================================

    print("\nExperiment Comparison")
    print("=" * 80)

    print(
        f"{'Exp':<6}"
        f"{'LR':<10}"
        f"{'Epochs':<10}"
        f"{'Train Acc':<15}"
        f"{'Val Acc':<15}"
        f"{'Time (s)':<12}"
    )

    for i, result in enumerate(results, start=1):

        print(
            f"{i:<6}"
            f"{result['learning_rate']:<10}"
            f"{result['epochs']:<10}"
            f"{result['train_accuracy']:<15.4f}"
            f"{result['val_accuracy']:<15.4f}"
            f"{result['training_time']:<12.2f}"
        )

    # =====================================================
    # 5. Select best experiment
    # =====================================================

    best_result = get_best_experiment(results)

    print("\nBest Experiment")
    print("=" * 60)

    print(f"Learning Rate: {best_result['learning_rate']}")
    print(f"Epochs: {best_result['epochs']}")
    print(f"Shuffle: {best_result['shuffle']}")
    print(f"Random State: {best_result['random_state']}")

    print(
        f"Training Accuracy: "
        f"{best_result['train_accuracy']:.2%}"
    )

    print(
        f"Validation Accuracy: "
        f"{best_result['val_accuracy']:.2%}"
    )

    # =====================================================
    # 6. Train & save best model checkpoint
    # =====================================================

    best_model = MultiClassPerceptron(
        input_size=X_train.shape[1],
        num_classes=10,
        learning_rate=best_result["learning_rate"],
        initialization=best_result["initialization"],
        random_state=best_result["random_state"]
    )

    history = best_model.fit(
        X_train,
        y_train,
        epochs=best_result["epochs"],
        shuffle=best_result["shuffle"],
        random_state=best_result["random_state"]
    )

    checkpoint_path = CHECKPOINT_DIR / "perceptron.npz"

    best_model.save(checkpoint_path)

    # =====================================================
    # 7. Prepare serializable experiment results
    # =====================================================

    experiment_report = []

    for result in results:

        serializable_result = {
            key: value
            for key, value in result.items()
            if key != "model"
        }

        experiment_report.append(serializable_result)

    best_experiment_report = {
        key: value
        for key, value in best_result.items()
        if key != "model"
    }

    training_report = {
        "model_name": "MultiClassPerceptron",
        "dataset": "MNIST",

        "dataset_information": {
            "training_samples": len(X_train),
            "validation_samples": len(X_val),
            "input_size": X_train.shape[1]
        },

        "total_experiments": len(results),
        "experiments": experiment_report,
        "best_experiment": best_experiment_report
    }

    # =====================================================
    # 8. Save training report
    # =====================================================

    save_evaluation_results(
        training_report,
        REPORT_DIR / "perceptron_training_report.json"
    )

    # =====================================================
    # 9. Visualize best model training history
    # =====================================================

    plot_training_history(history)

    # =====================================================
    # 10. Completion message
    # =====================================================

    print("\n" + "=" * 60)
    print("PERCEPTRON TRAINING COMPLETED")
    print("=" * 60)

    print(f"Checkpoint: {checkpoint_path}")
    print(f"Reports: {REPORT_DIR}")


if __name__ == "__main__":
    main()