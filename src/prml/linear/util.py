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
    posterior_class: int = 0,
) -> plt.Axes:

    from itertools import combinations

    K = len(model.classes)
    colors = plt.get_cmap("tab10").colors

    # Create grid
    x_min, x_max = x[:, 0].min() - 1, x[:, 0].max() + 1
    y_min, y_max = x[:, 1].min() - 1, x[:, 1].max() + 1

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300),
    )

    grid = np.column_stack((xx.ravel(), yy.ravel()))

    ### Plot training data and Gaussian contours ###

    for k, class_label in enumerate(model.classes):
        Xk = x[t == class_label]
        color = colors[k % len(colors)]

        # Training data
        ax.scatter(
            Xk[:, 0],
            Xk[:, 1],
            color=color,
            label=f"Class {k + 1}",
            marker="o" if k % 2 == 0 else "x",
            zorder=-1,
        )

        # Gaussian contours
        Z = multivariate_normal.pdf(
            grid,
            mean=model.means[k],
            cov=model.Sigma,
        ).reshape(xx.shape)

        ax.contour(
            xx,
            yy,
            Z,
            levels=5,
            colors=[color],
            alpha=0.8,
            linestyles="solid" if k % 2 == 0 else "dashed",
            zorder=-2,
        )

    ### Decision boundaries ###

    boundaries = model.decision_boundaries()

    for i, j in combinations(range(K), 2):
        # Pairwise boundary coefficients:
        # w0 + w1*x1 + w2*x2 = 0
        boundary = boundaries[(model.classes[i], model.classes[j])]

        w0, w1, w2 = boundary

        if np.isclose(w1, 0) and np.isclose(w2, 0):
            continue

        if not np.isclose(w2, 0):
            x_line = np.linspace(x_min, x_max, 200)
            y_line = -(w1 * x_line + w0) / w2

            ax.plot(
                x_line,
                y_line,
                color="purple",
                linewidth=1.2,
                alpha=0.8,
                zorder=1,
            )

        else:
            x_boundary = -w0 / w1

            ax.axvline(
                x_boundary,
                color="purple",
                linewidth=1.2,
                alpha=0.8,
                zorder=1,
            )
    ### Posterior probabilities ###

    if posterior:
        if not 0 <= posterior_class < K:
            raise ValueError(f"posterior_class must be between 0 and {K - 1}.")

        probabilities = model.predict_proba(grid)

        Z = probabilities[:, posterior_class].reshape(xx.shape)

        contour = ax.contourf(
            xx,
            yy,
            Z,
            levels=np.linspace(0, 1, 11),
            cmap="cividis",
            alpha=0.6,
            zorder=-3,
        )

        lines = ax.contour(
            xx,
            yy,
            Z,
            levels=[0.1, 0.3, 0.5, 0.7, 0.9],
            colors="black",
            linewidths=0.4,
        )

        ax.clabel(
            lines,
            inline=True,
            fontsize=9,
            fmt="%.1f",
        )

        cbar = plt.colorbar(contour, ax=ax, shrink=0.5)

        cbar.ax.set_xlabel(
            rf"$p(C_{posterior_class + 1} \mid x)$",
            fontsize=9,
            labelpad=5,
        )

    ### Formatting ###

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_aspect("equal")
    ax.legend()

    ax.set_title(
        f"Gaussian Linear Classifier\n Prior = {model.priors}",
    )

    return ax


def plot_gaussian_quadratic_discriminator(
    x: np.ndarray,
    t: np.ndarray,
    model: GaussianQuadraticDiscriminator,
    ax: plt.Axes,
    posterior: bool = False,
    posterior_class: int = 0,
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
            contour = ax.contour(
                xx,
                yy,
                score_diff,
                levels=[0],
                colors="purple",
                linewidths=1.5,
                zorder=1,
            )

            # only if more than 2 classes
            if K > 2:
                ax.clabel(
                    contour,
                    fmt={0: rf"$C_{model.classes[i] + 1}-C_{model.classes[j] + 1}$"},
                    inline=True,
                    fontsize=9,
                )

    if posterior:
        if not 0 <= posterior_class < K:
            raise ValueError(f"posterior_class must be between 0 and {K - 1}.")

        probabilities = model.predict_proba(grid)

        Z = probabilities[:, posterior_class].reshape(xx.shape)

        contour = ax.contourf(
            xx,
            yy,
            Z,
            levels=np.linspace(0, 1, 11),
            cmap="cividis",
            alpha=0.6,
            zorder=-3,
        )

        lines = ax.contour(
            xx,
            yy,
            Z,
            levels=[0.1, 0.3, 0.5, 0.7, 0.9],
            colors="black",
            linewidths=0.4,
        )

        ax.clabel(
            lines,
            inline=True,
            fontsize=9,
            fmt="%.1f",
        )

        cbar = plt.colorbar(contour, ax=ax, shrink=0.5)

        cbar.ax.set_xlabel(
            rf"$p(C_{posterior_class + 1} \mid x)$",
            fontsize=9,
            labelpad=5,
        )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_aspect("equal")
    ax.legend()
    ax.set_title(f"Gaussian Quadratic Discriminator.\nPrior={model.priors}")

    return ax
