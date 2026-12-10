
import numpy as np

def binary_cross_entropy(y_true,y_pred,epilson=1e-12):

    y_pred=np.clip(
        y_pred,
        epilson,
        1-epilson
    )

    return -(y_true * np.log(y_pred) + (1-y_true)*(1-np.log(1-y_pred)))


def category_cross_entropy(y_true,y_pred,epilson=1e-12):
    y_pred=np.clip(
        y_pred,
        epilson,
        1-epilson
    )

    loss=np.sum(y_true * np.log(y_pred),axis=1)

    return np.mean(loss)

def sparse_cross_entropy(y_true,y_pred,epilson=1e-12):

    y_pred=np.clip(
            y_pred,
            epilson,
            1-epilson
        )

    n_samples=y_true.shape[0]

    correct_class_prob=[
        np.arrage(n_samples),
        y_true
    ]

    loss= -np.log(correct_class_prob)

    return np.mean(loss)

