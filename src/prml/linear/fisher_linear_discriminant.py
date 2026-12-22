import numpy as np

from prml.distributions.gaussian import Gaussian


class FisherLinearDiscriminant:
    """
    Fisher's Linear discriminant classifier for 2 class.
    """

    def __init__(self) -> None:
        """
        Creates a least squares classifier.
        """
        self._w: np.ndarray | None = None
        self._threshold = 0.0

    def fit(self, x: np.ndarray, t: np.ndarray) -> None:
        """
        Trains the classifier.

        D is number of features.

        :param x: (N, D) array holding the input training data
        :param t: (N,) array holding the target classes
        """

        assert len(np.unique(t)) == 2, f"Expected 2 classes, got {np.unique(t)}"

        x_1 = x[t == 0]  # class C_1 : (n_class_0, D)
        x_2 = x[t == 1]  # class C_2 : (n_class_1, D)

        self.m_1 = np.mean(x_1, axis=0)  # (D, )
        self.m_2 = np.mean(x_2, axis=0)  # (D, )

        # (D, D)
        sw = (x_1 - self.m_1).T @ (x_1 - self.m_1) + (x_2 - self.m_2).T @ (
            x_2 - self.m_2
        )

        # Estimate weights. This is Eq. 4.30 so we only care for direction here.
        # What does it mean? When we use these weights to project input to one dimension, we are only
        # interested in maximum separation between two classes. The magnitude after projection is of no
        # interest for classification task.
        self._w = np.linalg.inv(sw) @ (self.m_2 - self.m_1)  # Eq. 4.30 (D, )

        # Calculate between-class scatter. diff^T @ diff could work but diff need to reshape to (D,1)
        diff = self.m_2 - self.m_1
        s_b = np.outer(diff, diff)

        # Solve Sw @ A = Sb. This is more numerically stable than s_w^(-1)*s_b
        A = np.linalg.solve(sw, s_b)

        # Find eigenvalues and eigenvectors. A v = lambda v.
        eigenvalues, eigenvectors = np.linalg.eig(A)

        # Find the eigenvector with the largest eigenvalue. This maximize fisher criterion J(w). Eq. 4.26
        idx = np.argmax(eigenvalues)

        # largest eigen value shows direction corresponding to optimal weights. Drop imaginary part.
        self.largest_eig = eigenvectors[:, idx].real

        ##### Estimating optimal threshold #####
        # We assume inputs are IID and gaussian. With this assumption we can estimage mu, var of input features
        # Then optimal threshold is when p(y|C_1) = p(y|C_2). This equation is solved with `np.roots`

        # For feature x_1
        g1 = Gaussian()
        # project input features using weights
        # In text w^T @ x_1 but x_1 is stored as rows while in textbook it is column.
        #  So following equation is equivalent of Eq 4.20
        g1.ml(x_1 @ self._w)  # (n_class_0, )

        # For feature x_2
        g2 = Gaussian()
        g2.ml(x_2 @ self._w)  # (n_class_1, )

        # find the point where both Gaussian distributions have equal probability density
        root = np.roots(
            [
                g2.var - g1.var,
                2 * (g1.var * g2.mu - g2.var * g1.mu),
                g2.var * g1.mu**2
                - g1.var * g2.mu**2
                - g2.var * g1.var * np.log(g2.var / g1.var),
            ]
        )

        # keep the root that is located between of the two means
        self._threshold = (
            root[0] if g1.mu < root[0] < g2.mu or g2.mu < root[0] < g1.mu else root[1]
        )

    def predict(self, x: np.ndarray) -> np.ndarray:
        """
        Makes a prediction given an input.

        :param x: (N, D) array of samples to predict their output :return (N,) array
            holding the predicted classes
        """
        return (x @ self._w > self._threshold).astype(np.uint32)  # type: ignore

    def decision_boundaries(self) -> dict[tuple[int, int], np.ndarray]:
        """
        Return hyperplane coefficients:
            [-threshold, w1, w2, ..., wD]

        The boundary equation is:
            a + w1*x1 + w2*x2 + ... + wD*xD = 0
        """
        # only two class
        return {(0, 1): np.concatenate(([-self._threshold], self._w))}
