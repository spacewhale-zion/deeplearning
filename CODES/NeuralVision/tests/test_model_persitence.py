from models.perceptron import MultiClassPerceptron
import numpy as np

def test_model_persistence():

    X = np.array([
        [1.0, 2.0],
        [2.0, 1.0],
        [3.0, 4.0],
        [4.0, 3.0]
    ])

    y = np.array([0, 0, 1, 1])

    model = MultiClassPerceptron(
        input_size=2,
        num_classes=2,
        learning_rate=0.01
    )

    model.fit(X, y, epochs=10)

    original_predictions = model.predict(X)
    file_path="checkpoints/test_perceptron.npz"
    model.save(file_path)
    
    loaded_model = MultiClassPerceptron().load(file_path)
    
    loaded_predictions = loaded_model.predict(X)
    
    
    np.testing.assert_almost_equal(model.weights, loaded_model.weights, decimal=5, err_msg="Weights do not match after loading the model.")
    np.testing.assert_almost_equal(model.bias, loaded_model.bias, decimal=5, err_msg="Biases do not match after loading the model.")
    np.testing.assert_almost_equal(original_predictions, loaded_predictions, decimal=5, err_msg="Predictions do not match after loading the model.")
    
    assert model.learning_rate == loaded_model.learning_rate, "Learning rates do not match after loading the model."
   

    print("All persistence tests passed.")
