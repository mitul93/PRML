import matplotlib.pyplot as plt
import numpy as np

from prml.linear.fisher_linear_discriminant import FisherLinearDiscriminant
from prml.linear.least_square_classifier import LeastSquaresClassifier
from prml.preprocessing.linear_feature import LinearFeature


def plot_classifier(
    ax: plt.Axes,
    x_train: np.ndarray,
    t: np.ndarray,
    model: LeastSquaresClassifier,
    linear_feature: bool,
) -> None:
    """Plot training data and the classifier decision boundaries."""

    x_center = (x_train[:, 0].max() + x_train[:, 0].min()) / 2
    y_center = (x_train[:, 1].max() + x_train[:, 1].min()) / 2

    half_range = (
        max(
            (x_train[:, 0].max() - x_train[:, 0].min()) / 2,
            (x_train[:, 1].max() - x_train[:, 1].min()) / 2,
        )
        + 2
    )

    x_limits = (x_center - half_range, x_center + half_range)
    y_limits = (y_center - half_range, y_center + half_range)

    x1_min, x1_max = x_limits
    x2_min, x2_max = y_limits

    # Create mesh grid
    xx, yy = np.meshgrid(
        np.linspace(x1_min, x1_max, 100),
        np.linspace(x2_min, x2_max, 100),
    )

    x_test = np.column_stack((xx.ravel(), yy.ravel()))

    # Transform features
    if linear_feature:
        feature = LinearFeature()
        x_test_linear = feature.fit_transform(x_test)

        # Predict classes
        predicted = model.predict(x_test_linear)
    else:
        predicted = model.predict(x_test)

    # Plot decision regions
    ax.contourf(
        xx,
        yy,
        predicted.reshape(xx.shape),
        alpha=0.2,
        levels=np.arange(len(np.unique(t)) + 1) - 0.5,
    )

    # Plot training samples
    # ax.scatter(x_train[:, 0], x_train[:, 1], c=t)
    for class_label in np.unique(t):
        ax.scatter(
            x_train[t == class_label, 0],
            x_train[t == class_label, 1],
            label=f"$C_{class_label}$",
        )

    # Plot decision boundaries
    boundaries = model.decision_boundaries()
    x1_line = np.linspace(x1_min, x1_max, 100)

    for a, b, c in boundaries.values():
        if not np.isclose(c, 0):
            x2_line = -(a + b * x1_line) / c
            ax.plot(x1_line, x2_line, label="decision boundary", color="purple")
        elif not np.isclose(b, 0):
            x1_vertical = -a / b
            ax.axvline(x1_vertical, label="decision boundary", color="purple")

    ax.set_xlim(x1_min, x1_max)
    ax.set_ylim(x2_min, x2_max)
    ax.set_xlabel("$x_1$", fontsize=12)
    ax.set_ylabel("$x_2$", fontsize=12)
    # ax.set_aspect("equal", adjustable="box")
    ax.legend()


def plot_eigenvector(
    origin: np.ndarray,
    direction: np.ndarray,
    ax: plt.Axes,
    **kwargs,
) -> None:
    ax.quiver(
        origin[0],
        origin[1],
        direction[0],
        direction[1],
        angles="xy",
        scale_units="xy",
        **kwargs,
    )


def plot_fisher_projection(
    x: np.ndarray,
    t: np.ndarray,
    model: FisherLinearDiscriminant,
    ax: plt.Axes,
    use_eigenvector: bool = False,
    title: str = "Fisher Projection",
) -> None:
    """Plot the class distributions projected onto the Fisher direction."""

    direction = model.largest_eig if use_eigenvector else model._w
    x_projected = x @ direction

    class_colors = {0: "C0", 1: "C1"}

    for class_label in np.unique(t):
        ax.hist(
            x_projected[t == class_label],
            bins=15,
            alpha=0.85,
            density=True,
            color=class_colors[class_label],
            label=f"$C_{class_label}$",
        )

    # Convert threshold if using the eigenvector projection.
    threshold = (
        model._threshold / (model._w @ direction)
        if use_eigenvector
        else model._threshold
    )

    ax.axvline(
        threshold,
        label=f"Threshold = {threshold:.2f}",
        color="purple",
    )

    ax.axvline(
        0,
        label="Zero",
        color="purple",
        linestyle="--",
    )

    ax.set_xlabel(f"Projection on {np.round(direction, 3)}")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend()
