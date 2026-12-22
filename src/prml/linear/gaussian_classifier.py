import matplotlib.pyplot as plt
import numpy as np


class GaussianClassifier:
    """
    Fit a two-class Gaussian classifier with shared covariance.
    It can be generalized for K class. To keep things simple, only 2 classes supported for now.

    PRML: Sections 4.2 and 4.2.1.

    """

    def __init__(
        self,
        prior: np.ndarray[np.float64] | None,
    ) -> None:
        """
        Creates Gaussian Classifier.

        prior : (D,) prior per class.
        """

        assert np.all((prior >= 0) & (prior <= 1)), (
            "Prior probabilities must be between 0 and 1."
        )

        self.prior = prior

    def fit(self, X, t):
        """
        X: (N, D) input data. D=2 here.
        t: (N,) class labels, e.g. 0 and 1
        """
        self.classes = np.unique(t)

        if len(self.classes) != 2:
            raise ValueError("This classifier supports exactly two classes.")

        X1 = X[t == self.classes[0]]  # (n_class_0, D)
        X2 = X[t == self.classes[1]]  # (n_class_1, D)

        self.N1, self.N2 = len(X1), len(X2)
        self.N = self.N1 + self.N2

        # Class means
        self.mu1 = X1.mean(axis=0)  # (D,)
        self.mu2 = X2.mean(axis=0)  # (D,)

        # Shared covariance matrix (maximum likelihood estimate)
        X1_centered = X1 - self.mu1  # (N, D)
        X2_centered = X2 - self.mu2  # (N, D)

        # (D, D)
        self.Sigma = (
            X1_centered.T @ X1_centered + X2_centered.T @ X2_centered
        ) / self.N

        # Class priors
        if self.prior is None:
            self.prior1 = self.N1 / self.N  # scalar
            self.prior2 = self.N2 / self.N  # scalar
        else:
            self.prior1 = self.prior[0]
            self.prior2 = self.prior[1]

        # Weights and bias Eq (4.66)
        self.w = np.linalg.solve(self.Sigma, self.mu1 - self.mu2)  # (D,)

        # Eq (4.67). This is more numerically stable than using pinv.
        Sigma_inv_mu1 = np.linalg.solve(self.Sigma, self.mu1)  # (D,)
        Sigma_inv_mu2 = np.linalg.solve(self.Sigma, self.mu2)  # (D,)

        # scalar
        self.w0 = (
            -0.5 * self.mu1 @ Sigma_inv_mu1
            + 0.5 * self.mu2 @ Sigma_inv_mu2
            + np.log(self.prior1 / self.prior2)
        )

        return self

    def decision_function(self, X):
        # `a` (input to sigmoid function)
        return X @ self.w + self.w0

    def decision_boundaries(self) -> dict[tuple[int, int], np.ndarray]:
        """
        Return hyperplane coefficients:
            [w0, w1, w2, ..., wD]

        The boundary equation is:
            w0 + w1*x1 + w2*x2 + ... + wD*xD = 0
        """
        return {(0, 1): np.concatenate(([self.w0], self.w))}

    def predict(self, X):
        scores = self.decision_function(X)

        return np.where(scores >= 0, self.classes[0], self.classes[1])

    def predict_proba(self, X):
        a = self.decision_function(X)

        p1 = 1 / (1 + np.exp(-a))
        p2 = 1 - p1

        return np.column_stack((p1, p2))
