
import numpy as np
import pennylane as qml

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix


N_QUBITS = 2

dev = qml.device(
    "default.qubit",
    wires=N_QUBITS
)


@qml.qnode(dev)
def quantum_feature_map(x):

    # Initial superposition
    for wire in range(N_QUBITS):
        qml.Hadamard(wires=wire)

    # Feature encoding
    qml.RY(x[0], wires=0)
    qml.RY(x[1], wires=1)

    qml.RZ(x[0], wires=0)
    qml.RZ(x[1], wires=1)

    # Entanglement
    qml.CNOT(wires=[0, 1])

    qml.RZ(
        2.0 * (np.pi - x[0]) * (np.pi - x[1]),
        wires=1
    )

    qml.CNOT(wires=[0, 1])

    return qml.state()


def quantum_kernel(X1, X2):

    states_1 = [
        np.asarray(quantum_feature_map(x))
        for x in X1
    ]

    states_2 = [
        np.asarray(quantum_feature_map(x))
        for x in X2
    ]

    states_1 = np.array(states_1)
    states_2 = np.array(states_2)

    # Quantum fidelity kernel
    overlaps = states_1.conj() @ states_2.T

    kernel_matrix = np.abs(overlaps) ** 2

    return np.real(kernel_matrix)


def train_quantum_svm(X, y, test_size=0.25):

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=y
    )

    # Scale to quantum rotation angles
    scaler = MinMaxScaler(
        feature_range=(-np.pi, np.pi)
    )

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Keep simulation small enough for a laptop
    if len(X_train) > 100:
        rng = np.random.default_rng(42)

        indices = rng.choice(
            len(X_train),
            size=100,
            replace=False
        )

        X_train = X_train[indices]
        y_train = y_train[indices]

    # Calculate training kernel
    K_train = quantum_kernel(
        X_train,
        X_train
    )

    # Train quantum kernel SVM
    model = SVC(
        kernel="precomputed",
        C=1.0
    )

    model.fit(K_train, y_train)

    # Calculate test kernel
    K_test = quantum_kernel(
        X_test,
        X_train
    )

    # Predict
    predictions = model.predict(K_test)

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
        "model": model,
        "scaler": scaler,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "predictions": predictions,
        "accuracy": accuracy,
        "confusion_matrix": matrix
    }
