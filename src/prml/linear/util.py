import matplotlib.pyplot as plt
import numpy as np

from prml.linear.least_square_classifier import LeastSquaresClassifier
from prml.preprocessing.linear_feature import LinearFeature


def plot_classifier(
    ax: plt.Axes,
    x_train: np.ndarray,
    t: np.ndarray,
    model: LeastSquaresClassifier,
    x_limits: tuple[float, float],
    y_limits: tuple[float, float],
) -> None:
    """Plot training data and the classifier decision boundaries."""

    x1_min, x1_max = x_limits
    x2_min, x2_max = y_limits

    # Create mesh grid
    xx, yy = np.meshgrid(
        np.linspace(x1_min, x1_max, 100),
        np.linspace(x2_min, x2_max, 100),
    )

    x_test = np.column_stack((xx.ravel(), yy.ravel()))

    # Transform features
    feature = LinearFeature()
    x_test_linear = feature.fit_transform(x_test)

    # Predict classes
    predicted = model.predict(x_test_linear)

    # Plot decision regions
    ax.contourf(
        xx,
        yy,
        predicted.reshape(xx.shape),
        alpha=0.2,
        levels=np.arange(model._w.shape[1] + 1) - 0.5,
    )

    # Plot training samples
    ax.scatter(x_train[:, 0], x_train[:, 1], c=t)

    # Plot decision boundaries
    boundaries = model.decision_boundaries()
    x1_line = np.linspace(x1_min, x1_max, 100)

    for (i, j), (a, b, c) in boundaries.items():
        if not np.isclose(c, 0):
            x2_line = -(a + b * x1_line) / c
            ax.plot(x1_line, x2_line, label=f"Class {i} vs {j}")
        elif not np.isclose(b, 0):
            x1_vertical = -a / b
            ax.axvline(x1_vertical, label=f"Class {i} vs {j}")

    ax.set_xlim(x1_min, x1_max)
    ax.set_ylim(x2_min, x2_max)
    ax.set_xlabel("$x_1$", fontsize=12)
    ax.set_ylabel("$x_2$", fontsize=12)
    ax.legend()
