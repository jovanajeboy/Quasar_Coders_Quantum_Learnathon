"""Interactive Plotly visualizations for quantum circuits."""
import numpy as np
import plotly.graph_objects as go

GATE_EXPLANATIONS = {
    "H": ("Hadamard gate", "Creates an equal superposition from |0⟩ or |1⟩ (with a relative phase depending on the input)."),
    "X": ("Pauli-X gate", "Bit flip: exchanges |0⟩ and |1⟩. On the Bloch sphere it is a π rotation about the X axis."),
    "Y": ("Pauli-Y gate", "A π rotation about the Y axis, including a phase change."),
    "Z": ("Pauli-Z gate", "Phase flip: leaves |0⟩ unchanged and changes the sign of the |1⟩ amplitude."),
    "RX": ("X rotation", "Rotates the qubit state around the Bloch sphere's X axis by the chosen angle θ."),
    "RY": ("Y rotation", "Rotates the qubit state around the Bloch sphere's Y axis by the chosen angle θ."),
    "RZ": ("Z rotation", "Rotates the relative phase around the Bloch sphere's Z axis by the chosen angle θ."),
}

def create_circuit_diagram(n_qubits=2, depth=2, gate="H", angle=0.5):
    """Draw a hoverable gate-level circuit using Plotly vector traces."""
    fig = go.Figure()
    wire_y = list(range(n_qubits - 1, -1, -1))
    x_end = depth + 1.7
    for q, y in enumerate(wire_y):
        fig.add_shape(type="line", x0=0.15, x1=x_end, y0=y, y1=y,
                      line=dict(color="#91A0B8", width=2))
        fig.add_trace(go.Scatter(
            x=[0.35], y=[y], mode="text", text=[f"q{q}"],
            textfont=dict(color="#E6ECF8", size=13), hoverinfo="text",
            hovertext=f"Qubit q{q}: a two-level quantum system. The horizontal line is its wire."
        ))
    for layer in range(depth):
        x = 1.0 + layer
        for q, y in enumerate(wire_y):
            title, explanation = GATE_EXPLANATIONS[gate]
            label = gate if gate not in ("RX", "RY", "RZ") else f"{gate}<br>θ={angle:.2f}"
            fig.add_shape(type="rect", x0=x-0.22, x1=x+0.22, y0=y-0.22, y1=y+0.22,
                          line=dict(color="#A78BFA", width=2), fillcolor="#29234D")
            fig.add_trace(go.Scatter(
                x=[x], y=[y], mode="text", text=[label],
                textfont=dict(color="#FFFFFF", size=11), hovertemplate=
                f"<b>{title}</b><br>{explanation}<br>Layer: {layer+1}<br>Wire: q{q}<extra></extra>"
            ))
        # A nearest-neighbour CNOT chain follows the single-qubit gates in each layer.
        for q in range(n_qubits - 1):
            y_control, y_target = wire_y[q], wire_y[q+1]
            fig.add_shape(type="line", x0=x+0.38, x1=x+0.38, y0=y_control, y1=y_target,
                          line=dict(color="#38C9D4", width=2))
            fig.add_trace(go.Scatter(
                x=[x+0.38], y=[(y_control+y_target)/2], mode="markers",
                marker=dict(size=1, opacity=0),
                hovertemplate="<b>CNOT connection</b><br>A controlled-X operation links the control and target qubits. The target flips only when the control is |1⟩.<extra></extra>"
            ))
            fig.add_trace(go.Scatter(
                x=[x+0.38], y=[y_control], mode="markers",
                marker=dict(size=11, color="#38C9D4", line=dict(color="#D8FBFF", width=1)),
                hovertemplate="<b>Control dot</b><br>Reads the control qubit. The target operation is conditional on this qubit being |1⟩.<extra></extra>"
            ))
            fig.add_shape(type="circle", x0=x+0.24, x1=x+0.52, y0=y_target-0.14, y1=y_target+0.14,
                          line=dict(color="#38C9D4", width=2), fillcolor="#172B43")
            fig.add_trace(go.Scatter(
                x=[x+0.38], y=[y_target], mode="markers",
                marker=dict(symbol="circle", size=5, color="#38C9D4"),
                hovertemplate="<b>Target ⊕</b><br>The target qubit receives an X flip when the control qubit is |1⟩.<extra></extra>"
            ))
    # Measurement boxes at the end of each wire
    for q, y in enumerate(wire_y):
        x = x_end - 0.25
        fig.add_shape(type="rect", x0=x-0.16, x1=x+0.16, y0=y-0.22, y1=y+0.22,
                      line=dict(color="#F4C66A", width=1.8), fillcolor="#49391D")
        fig.add_trace(go.Scatter(
            x=[x], y=[y], mode="text", text=["M"],
            textfont=dict(color="#FFE6A8", size=12),
            hovertemplate="<b>Measurement</b><br>Converts the quantum state into a classical bit outcome. Outcomes follow the displayed probability distribution.<extra></extra>"
        ))
    fig.update_layout(
        template="plotly_dark", height=max(300, 115*n_qubits+80),
        margin=dict(l=35, r=25, t=35, b=25),
        paper_bgcolor="#0C1020", plot_bgcolor="#0C1020",
        xaxis=dict(visible=False, range=[0, x_end+0.2]),
        yaxis=dict(visible=False, range=[-0.7, n_qubits-0.3]),
        showlegend=False, hoverlabel=dict(bgcolor="#171F36", font=dict(color="white", size=12)),
    )
    return fig
