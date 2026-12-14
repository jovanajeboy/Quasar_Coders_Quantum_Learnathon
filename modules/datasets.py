
import numpy as np

from sklearn.datasets import (
    make_moons,
    make_circles,
    make_classification
)


def generate_dataset(
    dataset_name="Two Moons",
    n_samples=200,
    noise=0.15,
    random_state=42
):
    """
    Generate binary classification datasets.

    Returns:
        X: Feature array with shape (n_samples, 2)
        y: Binary target labels (0 or 1)
    """

    if dataset_name == "Two Moons":

        X, y = make_moons(
            n_samples=n_samples,
            noise=noise,
            random_state=random_state
        )

    elif dataset_name == "Concentric Circles":

        X, y = make_circles(
            n_samples=n_samples,
            noise=noise,
            factor=0.45,
            random_state=random_state
        )

    elif dataset_name == "Linear":

        X, y = make_classification(
            n_samples=n_samples,
            n_features=2,
            n_informative=2,
            n_redundant=0,
            n_repeated=0,
            n_classes=2,
            n_clusters_per_class=1,
            class_sep=1.5,
            flip_y=noise,
            random_state=random_state
        )

    elif dataset_name == "Random":

        X, y = make_classification(
            n_samples=n_samples,
            n_features=2,
            n_informative=2,
            n_redundant=0,
            n_repeated=0,
            n_classes=2,
            n_clusters_per_class=2,
            class_sep=0.6,
            flip_y=noise,
            random_state=random_state
        )

    else:
        raise ValueError(
            f"Unknown dataset: {dataset_name}"
        )

    return np.asarray(X), np.asarray(y)


def get_dataset_info(X, y):

    return {
        "samples": len(X),
        "features": X.shape[1],
        "class_0": int(np.sum(y == 0)),
        "class_1": int(np.sum(y == 1))
    }
