import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import multivariate_normal

from prml.linear.fisher_linear_discriminant import FisherLinearDiscriminant
from prml.linear.gaussian_classifier import (
    GaussianLinearClassifier,
    GaussianQuadraticDiscriminator,
)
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


#####


def plot_gaussian_linear_classifier(
    x: np.ndarray,
    t: np.ndarray,
    model: GaussianLinearClassifier,
    ax: plt.Axes,
    posterior: bool = False,
) -> plt.Axes:
    classes = np.unique(t)

    X1 = x[t == classes[0]]
    X2 = x[t == classes[1]]

    # I use C_1 and C_2 instead of C_0 and C_1
    classes = classes + 1

    color1 = "tab:blue"
    color2 = "tab:orange"

    # Plot training data
    ax.scatter(
        X1[:, 0],
        X1[:, 1],
        color=color1,
        label=f"Class {classes[0]}",
        marker="o",
        zorder=-1,
    )
    ax.scatter(
        X2[:, 0],
        X2[:, 1],
        color=color2,
        label=f"Class {classes[1]}",
        marker="x",
        zorder=-1,
    )

    ### gaussian contours ###

    # Create grid for Gaussian contours
    x_min, x_max = x[:, 0].min() - 1, x[:, 0].max() + 1
    y_min, y_max = x[:, 1].min() - 1, x[:, 1].max() + 1

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300),
    )

    grid = np.column_stack((xx.ravel(), yy.ravel()))

    Z1 = multivariate_normal.pdf(
        grid,
        mean=model.mu1,
        cov=model.Sigma,
    ).reshape(xx.shape)

    Z2 = multivariate_normal.pdf(
        grid,
        mean=model.mu2,
        cov=model.Sigma,
    ).reshape(xx.shape)

    ax.contour(
        xx,
        yy,
        Z1,
        levels=5,
        colors=color1,
        alpha=0.8,
        zorder=-2,
    )
    ax.contour(
        xx,
        yy,
        Z2,
        levels=5,
        colors=color2,
        alpha=0.8,
        linestyles="dashed",
        zorder=-2,
    )

    ### Decision boundary: w[0]*x1 + w[1]*x2 + w0 = 0
    boundary = model.decision_boundaries()[(0, 1)]
    w0, w1, w2 = boundary

    if not np.isclose(w2, 0):
        x_line = np.linspace(x_min, x_max, 200)
        y_line = -(w1 * x_line + w0) / w2

        ax.plot(
            x_line,
            y_line,
            color="purple",
            linewidth=1.5,
            label="Decision boundary",
        )
    else:
        x_boundary = -w0 / w1
        ax.axvline(
            x_boundary,
            color="purple",
            linewidth=1.5,
            label="Decision boundary",
        )

    ### Posterior
    if posterior:
        Z = model.predict_proba(grid)[:, 0].reshape(xx.shape)
        contour = ax.contourf(
            xx,
            yy,
            Z,
            levels=np.linspace(0, 1, 11),
            cmap="cividis",
            alpha=0.6,
            zorder=-3,
        )

        #        Probability contour lines
        lines = ax.contour(
            xx, yy, Z, levels=[0.1, 0.3, 0.5, 0.7, 0.9], colors="black", linewidths=0.4
        )

        cbar = plt.colorbar(contour, ax=ax, shrink=0.5)
        ax.clabel(lines, inline=True, fontsize=9, fmt="%.1f")
        cbar.ax.set_xlabel(r"$p(C_1 \mid x)$", fontsize=9, labelpad=5, rotation=90)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_aspect("equal")
    ax.legend()
    ax.set_title(f"Gaussian Classifier. Prior = {model.prior}")

    return ax


def plot_gaussian_quadratic_discriminator(
    x: np.ndarray,
    t: np.ndarray,
    model: GaussianQuadraticDiscriminator,
    ax: plt.Axes,
    posterior: bool = False,
) -> plt.Axes:

    from itertools import combinations

    classes = model.classes
    K = len(classes)

    # Colors for classes
    colors = plt.get_cmap("tab10").colors

    # Plot training data
    for k, class_label in enumerate(classes):
        Xk = x[t == class_label]

        ax.scatter(
            Xk[:, 0],
            Xk[:, 1],
            color=colors[k],
            label=f"Class {k + 1}",
            marker="o" if k % 2 == 0 else "x",
            zorder=-1,
        )

    ### Gaussian contours ###

    # Create grid for Gaussian contours
    x_min, x_max = x[:, 0].min() - 1, x[:, 0].max() + 1
    y_min, y_max = x[:, 1].min() - 1, x[:, 1].max() + 1

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300),
    )

    grid = np.column_stack((xx.ravel(), yy.ravel()))

    # Plot Gaussian density contours for each class
    for k in range(K):
        Z = multivariate_normal.pdf(
            grid,
            mean=model.means[k],
            cov=model.covariances[k],
        ).reshape(xx.shape)

        ax.contour(
            xx,
            yy,
            Z,
            levels=5,
            colors=[colors[k]],
            alpha=0.8,
            linestyles="solid" if k % 2 == 0 else "dashed",
            zorder=-2,
        )

    ### Decision boundaries ###

    scores = model.decision_function(grid)

    # Plot pairwise boundaries: g_i(x) = g_j(x)
    for i, j in combinations(range(K), 2):
        score_diff = (scores[:, i] - scores[:, j]).reshape(xx.shape)

        # Only plot if the boundary crosses the grid
        if score_diff.min() <= 0 <= score_diff.max():
            ax.contour(
                xx,
                yy,
                score_diff,
                levels=[0],
                colors="purple",
                linewidths=1.5,
                zorder=1,
            )

    ### Posterior ###

    if posterior:
        Z = model.predict_proba(grid)[:, 0].reshape(xx.shape)

        contour = ax.contourf(
            xx,
            yy,
            Z,
            levels=np.linspace(0, 1, 11),
            cmap="cividis",
            alpha=0.6,
            zorder=-3,
        )

        # Probability contour lines
        lines = ax.contour(
            xx,
            yy,
            Z,
            levels=[0.1, 0.3, 0.5, 0.7, 0.9],
            colors="black",
            linewidths=0.4,
            zorder=0,
        )

        ax.clabel(lines, inline=True, fontsize=9, fmt="%.1f")

        cbar = plt.colorbar(contour, ax=ax, shrink=0.5)
        cbar.ax.set_xlabel(r"$p(C_1 \mid x)$", fontsize=9, labelpad=5, rotation=90)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_aspect("equal")
    ax.legend()
    ax.set_title(f"Gaussian Quadratic Discriminator. Prior = {model.priors}")

    return ax
