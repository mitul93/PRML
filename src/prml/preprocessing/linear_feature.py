from sklearn.preprocessing import PolynomialFeatures


class LinearFeature(PolynomialFeatures):
    """
    Linear basis functions.

    Transforms the input array by adding a bias.

    Example:
        x = [[a, b], [c, d]]

        y = LinearFeature().transform(x)

        y = [[1, a, b], [1, c, d]]
    """

    def __init__(self) -> None:
        super().__init__(degree=1, include_bias=True)
