from itertools import combinations

import numpy as np
from sklearn.preprocessing import OneHotEncoder


class LeastSquaresClassifier:
    """
    Least squares classifier.

    y = argmax_k X @ W_k
    """

    def __init__(self) -> None:
        """
        Creates a least squares classifier.
        """
        self._w: np.ndarray | None = None

    def fit(self, x: np.ndarray, t: np.ndarray) -> None:
        """
        Trains the classifier.

        D = (number of input features + 1) +1 is for normalized equation (bias)

        :param x: (N, D) array holding the input training data
        :param t: (N,) array holding the target classes
        """

        encoder = OneHotEncoder(sparse_output=False, dtype=np.float64)
        t_one_hot = encoder.fit_transform(t.reshape(-1, 1))  # (N, num_classes)

        # (D, num_classes)
        self._w = np.linalg.pinv(x) @ t_one_hot  # Eq (4.16)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """
        Makes a prediction given an input..

        D = (number of input features + 1) +1 is for normalized equation (bias)

        :param x: (N, D) array of samples to predict their output :return (N,) array
            holding the predicted classes
        """
        # Equation 4.17 is for single input i.e. x : (1, D)
        # y_k = argmax y(x)

        # Following equation when input is batched
        # x @ self._w : (N, D)@(D, num_classes) = (N, num_classes)
        return np.argmax(x @ self._w, axis=-1)  # type: ignore

    def decision_boundaries(self) -> dict[tuple[int, int], np.ndarray]:
        """
        Calculate the pairwise decision boundary coefficients with one-versus-one classifier.
        Make sure to call fit() first.

        It returns line coefficient [a, b, c, ..., n] where line equation is a + bx1 + cx2 + ... + n xn = 0

        Returns:
            A dictionary mapping each pair of classes to the
            coefficients of their decision boundary.
        """
        # self._w shape : (D, num_classes)
        n_classes = self._w.shape[1]

        return {
            (i, j): self._w[:, i] - self._w[:, j]
            for i, j in combinations(range(n_classes), 2)
        }
