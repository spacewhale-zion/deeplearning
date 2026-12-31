import numpy as np
from utils.dataset import train_loader, validation_loader, test_loader
from models.perceptron import prepare_binary_dataset

def verify_dataset(X, y):

    assert isinstance(X, np.ndarray)
    assert isinstance(y, np.ndarray)

    assert X.ndim == 2
    assert X.shape[1] == 784

    assert np.all(np.isin(y, [0, 1]))

    assert X.min() >= 0
    assert X.max() <= 1

    assert y.ndim == 1
    assert len(X) == len(y)

    print("Dataset verified successfully!")

X_train,y_train=prepare_binary_dataset(train_loader,class_a=0,class_b=1)
X_validation,y_validation=prepare_binary_dataset(validation_loader,class_a=0,class_b=1)
X_test,y_test=prepare_binary_dataset(test_loader,class_a=0,class_b=1)

verify_dataset(X_train, y_train)
verify_dataset(X_validation, y_validation)
verify_dataset(X_test, y_test)