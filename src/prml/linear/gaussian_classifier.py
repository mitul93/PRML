from itertools import combinations

import numpy as np


class GaussianLinearClassifier:
    """
    Fit a K-class Gaussian classifier with shared covariance.

        It is a probabilistic generative model, also known as
        Gaussian Linear Discriminant Analysis (LDA).

        PRML: Sections 4.2 and 4.2.1.
    """

    def __init__(
        self,
        prior: np.ndarray[np.float64] | None,
    ) -> None:
        """
        prior: (K,) prior probability for each class.
               If None, priors are estimated from class frequencies.
        """
        if prior is not None:
            assert np.all(prior > 0), "Prior probabilities must be positive."
            assert np.isclose(prior.sum(), 1.0), "Prior probabilities must sum to 1."

        self.prior = prior

    def fit(self, X, t):
        """
        X: (N, D) input data. D=2 here.
        t: (N,) class labels, e.g. 0 and 1
        """
        self.classes = np.unique(t)
        self.K = len(self.classes)
        self.N, self.D = X.shape

        if self.K < 2:
            raise ValueError("At least two classes are required.")

        if self.prior is not None and len(self.classes) != len(self.prior):
            raise ValueError("Prior size do not match with number of classes.")

        self.means = []
        self.class_counts = []
        centered_data = []

        # Calculate class means and centered data
        for class_label in self.classes:
            Xk = X[t == class_label]

            self.class_counts.append(len(Xk))

            mu_k = Xk.mean(axis=0)
            self.means.append(mu_k)

            centered_data.append(Xk - mu_k)

        self.means = np.array(self.means)  # (K, D)
        self.class_counts = np.array(self.class_counts)  # (K,)

        # Shared covariance matrix (maximum likelihood estimate)
        X_centered = np.vstack(centered_data)  # (N, D)

        self.Sigma = (X_centered.T @ X_centered) / self.N  # (D, D)

        # Class priors
        if self.prior is None:
            self.priors = self.class_counts / self.N  # (K,)
        else:
            self.priors = self.prior

        # Calculate weights: w_k = Sigma^-1 @ mu_k (Eq. 4.69)
        # Shape: (K, D)
        self.W = np.linalg.solve(self.Sigma, self.means.T).T

        # Calculate biases:
        # w_k0 = -0.5 * mu_k.T @ Sigma^-1 @ mu_k + log(prior_k) (Eq. 4.70)
        # Shape: (K,)
        self.W0 = -0.5 * np.sum(self.means * self.W, axis=1) + np.log(self.priors)

        return self

    def decision_function(self, X):
        """
        Return discriminant scores.

        `a` in notebook.

        X:      (N, D)
        return: (N, K)
        """
        return X @ self.W.T + self.W0

    def decision_boundaries(self) -> dict:
        """
        Return pairwise hyperplane coefficients.

        Each boundary is:
            w0 + w1*x1 + ... + wD*xD = 0

        Returns:
            Dictionary keyed by pairs of class labels.
        """
        from itertools import combinations

        boundaries = {}

        for i, j in combinations(range(self.K), 2):
            weights = self.W[i] - self.W[j]
            bias = self.W0[i] - self.W0[j]

            boundaries[(self.classes[i], self.classes[j])] = np.concatenate(
                ([bias], weights)
            )

        return boundaries

    def predict(self, X):
        scores = self.decision_function(X)

        # Select the class with the highest discriminant score
        return self.classes[np.argmax(scores, axis=1)]

    def predict_proba(self, X):
        scores = self.decision_function(X)

        # Softmax, with numerical stabilization
        scores = scores - scores.max(axis=1, keepdims=True)

        exp_scores = np.exp(scores)

        return exp_scores / exp_scores.sum(axis=1, keepdims=True)


class GaussianQuadraticDiscriminator:
    """
    Fit a K-class Gaussian classifier with class-specific covariance matrices.

    This is Quadratic Discriminant Analysis (QDA).

    PRML: Section 4.2.

    Each class has its own mean and covariance matrix.
    """

    def __init__(
        self,
        prior: np.ndarray | None = None,
        reg_covar: float = 1e-6,
    ) -> None:
        """
        Creates a Gaussian Quadratic Discriminator.

        Parameters
        ----------
        prior : (K,) array or None
            Prior probability for each class.
            If None, priors are estimated from the training data.

        reg_covar : float
            Small value added to the covariance diagonal for
            numerical stability.
        """
        self.prior = prior
        self.reg_covar = reg_covar

        if prior is not None:
            assert np.all(prior > 0), "Prior probabilities must be positive."
            assert np.isclose(prior.sum(), 1.0), "Prior probabilities must sum to 1."

        if reg_covar < 0:
            raise ValueError("reg_covar must be non-negative.")

    def fit(
        self,
        X: np.ndarray,
        t: np.ndarray,
        means: np.ndarray | None = None,
        covariances: np.ndarray | None = None,
    ):
        """
        Fit the Gaussian distributions for each class.

        Parameters
        ----------
        X : (N, D)
            Input data.

        t : (N,)
            Class labels.

        means : (K, D) mean of gaussian distribution from where data was sampled
        covariances : (K, D, D) variance of gaussian distribution from where data
        """
        self.classes = np.unique(t)
        self.K = len(self.classes)
        self.N, self.D = X.shape

        if means is not None and means.shape != (self.K, self.D):
            raise ValueError("Invalid means shape.")

        if covariances is not None and covariances.shape != (self.K, self.D, self.D):
            raise ValueError("Invalid covariances shape.")

        if self.K < 2:
            raise ValueError("At least two classes are required.")

        if self.prior is not None and len(self.prior) != self.K:
            raise ValueError("Number of priors must match number of classes.")

        self.means = []
        self.covariances = []
        self.precisions = []
        self.log_determinants = []
        self.priors = []

        for k, class_label in enumerate(self.classes):
            Xk = X[t == class_label]
            Nk = len(Xk)

            # Estimate or use provided mean
            mu = Xk.mean(axis=0) if means is None else means[k]

            # Estimate or use provided covariance
            if covariances is None:
                Xk_centered = Xk - mu
                Sigma = (Xk_centered.T @ Xk_centered) / Nk
                Sigma += self.reg_covar * np.eye(self.D)
            else:
                Sigma = covariances[k]

            # Inverse covariance matrix
            precision = np.linalg.solve(
                Sigma,
                np.eye(self.D),
            )

            # Log determinant
            sign, logdet = np.linalg.slogdet(Sigma)

            if sign <= 0:
                raise ValueError(
                    f"Covariance matrix for class {class_label} "
                    "is not positive definite."
                )

            # Store parameters
            self.means.append(mu)
            self.covariances.append(Sigma)
            self.precisions.append(precision)
            self.log_determinants.append(logdet)

            # Class prior
            if self.prior is None:
                self.priors.append(Nk / self.N)
            else:
                self.priors.append(self.prior[k])

        self.means = np.array(self.means)
        self.covariances = np.array(self.covariances)
        self.precisions = np.array(self.precisions)
        self.log_determinants = np.array(self.log_determinants)
        self.priors = np.array(self.priors)

        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """
        Calculate discriminant scores for each class.

        Returns
        -------
        scores : (N, K)
            Discriminant score for each sample and class.
        """
        scores = []

        for k in range(self.K):
            diff = X - self.means[k]

            # Quadratic term
            quadratic = np.sum(
                (diff @ self.precisions[k]) * diff,
                axis=1,
            )

            # Discriminant function
            g = (
                -0.5 * self.log_determinants[k]
                - 0.5 * quadratic
                + np.log(self.priors[k])
            )

            scores.append(g)

        return np.column_stack(scores)

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)

        return self.classes[np.argmax(scores, axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)

        # Numerically stable softmax
        scores = scores - scores.max(axis=1, keepdims=True)

        exp_scores = np.exp(scores)

        return exp_scores / exp_scores.sum(axis=1, keepdims=True)

    def decision_boundaries(self) -> dict:
        """
        Return pairwise quadratic decision boundaries.

        Boundary equation:

            x.T @ A @ x + b.T @ x + c = 0

        Returns
        -------
        dict
            Keys are pairs of class labels.
            Each value contains A, b and c.
        """
        boundaries = {}

        for i, j in combinations(range(self.K), 2):
            mu_i = self.means[i]
            mu_j = self.means[j]

            P_i = self.precisions[i]
            P_j = self.precisions[j]

            # Quadratic coefficients
            A = -0.5 * (P_i - P_j)

            # Linear coefficients
            b = P_i @ mu_i - P_j @ mu_j

            # Constant term
            c = (
                -0.5 * mu_i @ P_i @ mu_i
                + 0.5 * mu_j @ P_j @ mu_j
                - 0.5 * self.log_determinants[i]
                + 0.5 * self.log_determinants[j]
                + np.log(self.priors[i] / self.priors[j])
            )

            boundaries[(self.classes[i], self.classes[j])] = {
                "A": A,
                "b": b,
                "c": c,
            }

        return boundaries
