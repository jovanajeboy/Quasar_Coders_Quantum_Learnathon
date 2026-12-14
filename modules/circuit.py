"""Small state-vector simulator for the Quantum AI Lab Circuit Playground."""
import numpy as np

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = (1 / np.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=complex)

def _single_gate(state, gate_matrix, target, n_qubits):
    """Apply a 2x2 gate to target qubit; q0 is the leftmost displayed wire."""
    tensor = state.reshape([2] * n_qubits)
    tensor = np.moveaxis(tensor, target, 0)
    tensor = np.tensordot(gate_matrix, tensor, axes=([1], [0]))
    tensor = np.moveaxis(tensor, 0, target)
    return tensor.reshape(-1)

def _cnot(state, control, target, n_qubits):
    out = np.zeros_like(state)
    for index, amplitude in enumerate(state):
        bits = list(format(index, f"0{n_qubits}b"))
        if bits[control] == "1":
            bits[target] = "0" if bits[target] == "1" else "1"
        out[int("".join(bits), 2)] += amplitude
    return out

def _gate_matrix(gate, angle):
    if gate == "H": return H
    if gate == "X": return X
    if gate == "Y": return Y
    if gate == "Z": return Z
    c, s = np.cos(angle / 2), np.sin(angle / 2)
    if gate == "RX": return np.array([[c, -1j*s], [-1j*s, c]], dtype=complex)
    if gate == "RY": return np.array([[c, -s], [s, c]], dtype=complex)
    if gate == "RZ": return np.array([[np.exp(-1j*angle/2), 0], [0, np.exp(1j*angle/2)]], dtype=complex)
    raise ValueError(f"Unsupported gate: {gate}")

def _bloch_vector(state, qubit, n_qubits):
    """Return <X>, <Y>, <Z> for the reduced state of one qubit."""
    tensor = state.reshape([2] * n_qubits)
    rho = np.tensordot(tensor, tensor.conj(), axes=(tuple(i for i in range(n_qubits) if i != qubit),
                                                      tuple(i for i in range(n_qubits) if i != qubit)))
    # tensordot ordering gives target row and target column axes
    return np.array([
        float(np.real(np.trace(rho @ X))),
        float(np.real(np.trace(rho @ Y))),
        float(np.real(np.trace(rho @ Z))),
    ])

def build_quantum_circuit(n_qubits=2, depth=2, gate="H", angle=0.5):
    """Apply the selected gate to every qubit in each layer, then a CNOT chain."""
    if not 2 <= int(n_qubits) <= 4:
        raise ValueError("The playground supports 2 to 4 qubits.")
    if not 1 <= int(depth) <= 5:
        raise ValueError("Circuit depth must be between 1 and 5.")
    state = np.zeros(2 ** n_qubits, dtype=complex)
    state[0] = 1.0
    matrix = _gate_matrix(gate, float(angle))
    for _layer in range(depth):
        for q in range(n_qubits):
            state = _single_gate(state, matrix, q, n_qubits)
        for q in range(n_qubits - 1):
            state = _cnot(state, q, q + 1, n_qubits)
    probabilities = np.abs(state) ** 2
    probabilities = probabilities / probabilities.sum()
    bloch_vectors = [_bloch_vector(state, q, n_qubits) for q in range(n_qubits)]
    diagram = f"{n_qubits}-qubit circuit | {depth} layers | {gate}"
    return {
        "statevector": state,
        "probabilities": probabilities,
        "bloch_vectors": bloch_vectors,
        "n_qubits": int(n_qubits),
        "depth": int(depth),
        "gate": gate,
        "diagram": diagram,
    }
