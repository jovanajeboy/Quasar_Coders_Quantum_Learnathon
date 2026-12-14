
import pennylane as qml
from pennylane import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, confusion_matrix


# ==========================================
# QUANTUM CIRCUIT CONFIGURATION
# ==========================================

N_QUBITS = 2

dev = qml.device(
    "default.qubit",
    wires=N_QUBITS
)


# ==========================================
# VARIATIONAL QUANTUM CIRCUIT
# ==========================================

@qml.qnode(dev, interface="autograd")
def quantum_circuit(inputs, weights):

    # Encode classical data
    qml.AngleEmbedding(
        inputs,
        wires=range(N_QUBITS),
        rotation="Y"
    )

    # Trainable quantum layers
    qml.StronglyEntanglingLayers(
        weights,
        wires=range(N_QUBITS)
    )

    # Measure first qubit
    return qml.expval(
        qml.PauliZ(0)
    )


# ==========================================
# MODEL PREDICTION
# ==========================================

def predict_probability(inputs, weights):

    output = quantum_circuit(
        inputs,
        weights
    )

    # Convert expectation value to probability
    probability = (1.0 - output) / 2.0

    return probability


# ==========================================
# BINARY CROSS-ENTROPY LOSS
# ==========================================

def binary_cross_entropy(weights, X, y):

    predictions = np.stack([
        predict_probability(x, weights)
        for x in X
    ])

    epsilon = 1e-7

    predictions = np.clip(
        predictions,
        epsilon,
        1.0 - epsilon
    )

    loss = -np.mean(
        y * np.log(predictions)
        + (1.0 - y) * np.log(1.0 - predictions)
    )

    return loss


# ==========================================
# TRAIN VQC
# ==========================================

def train_vqc(
    X,
    y,
    epochs=40,
    learning_rate=0.1,
    circuit_depth=2
):

    # Convert data to NumPy arrays
    X = np.asarray(X)
    y = np.asarray(y, dtype=float)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    # Scale features to quantum rotation angles
    scaler = MinMaxScaler(
        feature_range=(-np.pi, np.pi)
    )

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Initialize trainable circuit parameters
    shape = qml.StronglyEntanglingLayers.shape(
        n_layers=circuit_depth,
        n_wires=N_QUBITS
    )

    weights = np.array(
        np.random.uniform(
            low=-0.1,
            high=0.1,
            size=shape
        ),
        requires_grad=True
    )

    # Optimizer
    optimizer = qml.AdamOptimizer(
        stepsize=learning_rate
    )

    loss_history = []

    # Training loop
    for epoch in range(epochs):

        weights, loss = optimizer.step_and_cost(
            lambda w: binary_cross_entropy(
                w,
                X_train,
                y_train
            ),
            weights
        )

        loss_history.append(float(loss))

    # Final predictions
    test_probabilities = np.array([
        predict_probability(x, weights)
        for x in X_test
    ])

    predictions = (
        np.asarray(test_probabilities) >= 0.5
    ).astype(int)

    # Metrics
    accuracy = accuracy_score(
        y_test,
        predictions
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    return {
        "weights": weights,
        "scaler": scaler,
        "accuracy": accuracy,
        "predictions": predictions,
        "probabilities": np.asarray(test_probabilities),
        "y_test": y_test,
        "confusion_matrix": matrix,
        "loss_history": loss_history,
        "epochs": epochs,
        "circuit_depth": circuit_depth
    }
