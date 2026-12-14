"""Bloch-sphere visualization for single-qubit and reduced-qubit states."""
import numpy as np
import plotly.graph_objects as go

def create_bloch_sphere(bloch_vector, title="Qubit State"):
    x, y, z = [float(v) for v in bloch_vector]
    radius = float(np.linalg.norm([x, y, z]))
    u = np.linspace(0, 2*np.pi, 48)
    v = np.linspace(0, np.pi, 32)
    sx = np.outer(np.cos(u), np.sin(v))
    sy = np.outer(np.sin(u), np.sin(v))
    sz = np.outer(np.ones_like(u), np.cos(v))
    fig = go.Figure()
    fig.add_trace(go.Surface(
        x=sx, y=sy, z=sz, opacity=0.16, showscale=False,
        colorscale=[[0, "#4B5D9A"], [1, "#8B5CF6"]],
        hoverinfo="skip", name="Bloch sphere"
    ))
    # Equator
    t = np.linspace(0, 2*np.pi, 160)
    fig.add_trace(go.Scatter3d(
        x=np.cos(t), y=np.sin(t), z=np.zeros_like(t), mode="lines",
        line=dict(color="#7C91B8", width=3), hoverinfo="skip", name="Equator"
    ))
    # Coordinate axes
    for axis, end, color in [
        ("X", ([1,0,0]), "#F59E0B"), ("Y", ([0,1,0]), "#22C55E"), ("Z", ([0,0,1]), "#38BDF8")
    ]:
        ex, ey, ez = end
        fig.add_trace(go.Scatter3d(
            x=[-ex, ex], y=[-ey, ey], z=[-ez, ez], mode="lines+text",
            text=["", axis], textposition="top center",
            line=dict(color=color, width=3), hovertemplate=f"{axis} axis<extra></extra>",
            showlegend=False
        ))
    # State vector from origin to the Bloch coordinates
    fig.add_trace(go.Scatter3d(
        x=[0, x], y=[0, y], z=[0, z], mode="lines+markers",
        line=dict(color="#F8FAFC", width=7),
        marker=dict(size=[2, 6], color=["#F8FAFC", "#F472B6"]),
        hovertemplate=f"<b>Qubit state vector</b><br>X: {x:.3f}<br>Y: {y:.3f}<br>Z: {z:.3f}<br>Length: {radius:.3f}<extra></extra>",
        name="State vector"
    ))
    fig.add_trace(go.Scatter3d(
        x=[x], y=[y], z=[z], mode="markers",
        marker=dict(size=5, color="#F472B6", line=dict(color="white", width=1)),
        hovertemplate=f"State coordinates<br>({x:.3f}, {y:.3f}, {z:.3f})<extra></extra>",
        showlegend=False
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#E8EEFF")),
        template="plotly_dark", height=370,
        margin=dict(l=0, r=0, t=40, b=0),
        paper_bgcolor="#0C1020", plot_bgcolor="#0C1020",
        scene=dict(
            bgcolor="#0C1020", aspectmode="cube",
            xaxis=dict(title="X", range=[-1.15,1.15], backgroundcolor="#0C1020", gridcolor="#26324A", zerolinecolor="#53627C"),
            yaxis=dict(title="Y", range=[-1.15,1.15], backgroundcolor="#0C1020", gridcolor="#26324A", zerolinecolor="#53627C"),
            zaxis=dict(title="Z", range=[-1.15,1.15], backgroundcolor="#0C1020", gridcolor="#26324A", zerolinecolor="#53627C"),
            camera=dict(eye=dict(x=1.5,y=1.5,z=1.25)),
        ),
        showlegend=False,
    )
    return fig
