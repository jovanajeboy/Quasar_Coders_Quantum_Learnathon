
import pennylane as qml
from pennylane import numpy as np
import numpy as onp


# ==========================================
# PART 1: QUANTUM COST FUNCTION
# ==========================================

dev = qml.device(
    "default.qubit",
    wires=2
)


@qml.qnode(dev, interface="autograd")
def optimization_circuit(params):

    # Encode two trainable parameters
    qml.RY(params[0], wires=0)
    qml.RY(params[1], wires=1)

    # Entangle qubits
    qml.CNOT(wires=[0, 1])

    # Additional trainable rotation
    qml.RY(
        params[0] * params[1],
        wires=1
    )

    # Measure both qubits
    return qml.expval(
        qml.PauliZ(0) @ qml.PauliZ(1)
    )


def quantum_cost(params):

    expectation = optimization_circuit(params)

    return (1.0 - expectation) / 2.0


# ==========================================
# PART 2: GRADIENT DESCENT
# ==========================================

def run_optimization(
    epochs=50,
    learning_rate=0.1,
    initial_parameters=None
):

    if initial_parameters is None:
        params = np.array(
            [2.5, 2.0],
            requires_grad=True
        )
    else:
        params = np.array(
            initial_parameters,
            requires_grad=True
        )

    optimizer = qml.GradientDescentOptimizer(
        stepsize=learning_rate
    )

    loss_history = []
    parameter_history = []
    gradient_history = []

    for epoch in range(epochs):

        gradient = qml.grad(quantum_cost)(params)

        loss = quantum_cost(params)

        loss_history.append(float(loss))

        parameter_history.append(
            onp.array(params, dtype=float).tolist()
        )

        gradient_history.append(
            float(onp.linalg.norm(gradient))
        )

        params = optimizer.step(
            quantum_cost,
            params
        )

    loss_history.append(float(quantum_cost(params)))

    parameter_history.append(
        onp.array(params, dtype=float).tolist()
    )

    return {
        "loss_history": loss_history,
        "parameter_history": parameter_history,
        "gradient_history": gradient_history,
        "final_parameters": onp.array(
            params,
            dtype=float
        ).tolist(),
        "final_loss": float(quantum_cost(params))
    }


# ==========================================
# PART 3: COST LANDSCAPE
# ==========================================

def generate_cost_landscape(
    resolution=50
):

    theta_1 = onp.linspace(-onp.pi, onp.pi, resolution)
    theta_2 = onp.linspace(-onp.pi, onp.pi, resolution)

    cost_values = onp.zeros(
        (resolution, resolution)
    )

    for i, a in enumerate(theta_1):

        for j, b in enumerate(theta_2):

            cost_values[j, i] = float(
                quantum_cost(
                    np.array(
                        [a, b],
                        requires_grad=False
                    )
                )
            )

    return theta_1, theta_2, cost_values


# ==========================================
# PART 4: EMPIRICAL GRADIENT VARIANCE
# ==========================================

def analyze_gradient_variance(
    n_qubits=4,
    depths=(1, 2, 4, 6),
    samples=20,
    seed=42
):

    if not 2 <= n_qubits <= 6:
        raise ValueError(
            "Choose between 2 and 6 qubits."
        )

    if samples < 2:
        raise ValueError(
            "At least two samples are required."
        )

    dev_gradient = qml.device(
        "default.qubit",
        wires=n_qubits
    )

    @qml.qnode(dev_gradient, interface="autograd")
    def random_circuit(weights):

        for layer in range(weights.shape[0]):

            for wire in range(n_qubits):

                qml.RX(
                    weights[layer, wire, 0],
                    wires=wire
                )

                qml.RY(
                    weights[layer, wire, 1],
                    wires=wire
                )

                qml.RZ(
                    weights[layer, wire, 2],
                    wires=wire
                )

            # Ring entanglement
            for wire in range(n_qubits - 1):

                qml.CNOT(
                    wires=[wire, wire + 1]
                )

            if n_qubits > 2:

                qml.CNOT(
                    wires=[n_qubits - 1, 0]
                )

        # Global observable
        observable = qml.PauliZ(0)

        for wire in range(1, n_qubits):

            observable = observable @ qml.PauliZ(wire)

        return qml.expval(observable)

    gradient_function = qml.grad(random_circuit)

    rng = onp.random.default_rng(seed)

    results = []

    for depth in depths:

        gradient_values = []

        for sample in range(samples):

            weights = np.array(
                rng.uniform(
                    low=-onp.pi,
                    high=onp.pi,
                    size=(depth, n_qubits, 3)
                ),
                requires_grad=True
            )

            gradients = gradient_function(weights)

            gradient_values.extend(
                onp.asarray(
                    gradients,
                    dtype=float
                ).flatten().tolist()
            )

        variance = float(
            onp.var(gradient_values)
        )

        results.append({
            "depth": int(depth),
            "gradient_variance": variance
        })

    return results
