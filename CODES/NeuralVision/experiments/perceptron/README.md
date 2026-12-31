# Multiclass Perceptron Experiments

`experiments.py` compares multiclass perceptron configurations using the MNIST training and validation splits. It varies epoch count, learning rate, sample shuffling, random seed, and weight initialization.

Run it from the NeuralVision directory:

```powershell
python experiments/perceptron/experiments.py
```

The script prints the configuration with the highest validation accuracy and writes the complete results to `all_experiment_results.csv` in the current working directory. Each row records the configuration, training accuracy, validation accuracy, and elapsed training time. Running the script again replaces that CSV.
