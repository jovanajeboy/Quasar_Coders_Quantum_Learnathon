
import numpy as np

from modules.quantum_kernel import quantum_kernel


def generate_decision_boundary(
    X,
    classical_result,
    quantum_result,
    resolution=30
):
    """
    Generate actual decision regions for both trained models.

    Uses each model's own preprocessing scaler.
    """

    # Create a common grid in original feature space
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, resolution),
        np.linspace(y_min, y_max, resolution)
    )

    grid = np.column_stack([
        xx.ravel(),
        yy.ravel()
    ])

    # ----------------------------------
    # CLASSICAL SVM PREDICTIONS
    # ----------------------------------

    classical_grid = classical_result["scaler"].transform(grid)

    classical_predictions = (
        classical_result["model"].predict(classical_grid)
    )

    # ----------------------------------
    # QUANTUM SVM PREDICTIONS
    # ----------------------------------

    quantum_grid = quantum_result["scaler"].transform(grid)

    quantum_training_data = quantum_result["X_train"]

    # Calculate quantum fidelity kernel
    grid_kernel = quantum_kernel(
        quantum_grid,
        quantum_training_data
    )

    quantum_predictions = (
        quantum_result["model"].predict(grid_kernel)
    )

    # ----------------------------------
    # RETURN RESULTS
    # ----------------------------------

    return {
        "xx": xx,
        "yy": yy,
        "classical": classical_predictions.reshape(xx.shape),
        "quantum": quantum_predictions.reshape(xx.shape)
    }
