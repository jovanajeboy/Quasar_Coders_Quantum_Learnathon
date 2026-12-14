import numpy as np
import hashlib
import streamlit as st
import pandas as pd
import plotly.express as px
from modules.classical_ml import train_classical_svm
from modules.quantum_kernel import train_quantum_svm
from modules.vqc import train_vqc
from modules.circuit import build_quantum_circuit
from modules.bloch_sphere import create_bloch_sphere
import plotly.graph_objects as go

from modules.decision_boundary import (
    generate_decision_boundary
)
from modules.optimization import (
    run_optimization,
    generate_cost_landscape,
    analyze_gradient_variance
)
from modules.datasets import (
    generate_dataset,
    get_dataset_info
)

from modules.learning_ui import render_learning_portal


# ==========================================
# BEGINNER-FRIENDLY EXPERIMENT INTRO
# ==========================================

def experiment_intro(experiment_id, title, explanation, steps):
    approved_key = f"{experiment_id}_approved"

    st.markdown("---")

    st.markdown(
        f"""
        <div style="
            background: linear-gradient(120deg, #282052, #183B55);
            padding: 24px;
            border-radius: 18px;
            border: 1px solid #7565C5;
        ">
            <h2 style="color:#FFFFFF;">🧒 Let's understand this first!</h2>
            <h3 style="color:#BDB0FF;">{title}</h3>
            <p style="font-size:17px;color:#F0EEFF;">
                {explanation}
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("### 🔬 What are we going to do?")

    for index, step in enumerate(steps, start=1):
        st.markdown(f"**{index}.** {step}")

    if st.session_state.get(approved_key, False):
        st.success("You're ready! Your experiment is unlocked.")
        return True

    if st.button(
        "🚀 Go ahead, let's try it!",
        key=f"{experiment_id}_go_ahead",
        width="stretch"
    ):
        st.session_state[approved_key] = True
        st.rerun()

    st.info("Take your time. Understand the idea before running the experiment.")

    return False

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Quantum AI Lab",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# QUANTUM AI LAB - VISUAL THEME
# ==========================================

st.markdown("""
<style>
.stApp {
    background: radial-gradient(circle at 15% 5%, #25204D 0%, transparent 34%),
                radial-gradient(circle at 90% 20%, #123B50 0%, transparent 30%),
                linear-gradient(135deg, #090E1D 0%, #15132D 55%, #101C32 100%);
    color: #F4F3FF;
}
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1280px; }
h1, h2, h3 { color: #F7F5FF !important; font-weight: 750 !important; }
p, label, [data-testid="stMarkdownContainer"] { color: #D8D9EA; }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #17152F, #0D1B30);
    border-right: 1px solid #39345F;
}
.sidebar-brand {font-size:19px;font-weight:850;letter-spacing:.08em;color:#F4F3FF;padding:8px 2px 2px}
.sidebar-subtitle {font-size:13px;color:#AEBBD4;padding:0 2px 22px}
.sidebar-section-label {font-size:11px;letter-spacing:.18em;font-weight:800;color:#8294B8;padding:8px 2px 10px}
[data-testid="stSidebar"] div.stButton > button {
    width:100%; text-align:left; justify-content:flex-start;
    min-height:46px; padding:10px 15px; margin:3px 0;
    border-radius:11px; font-size:15px; font-weight:650;
    letter-spacing:.01em; background:transparent;
    border:1px solid transparent; color:#D8DFF2;
    box-shadow:none; transition:all .18s ease;
}
[data-testid="stSidebar"] div.stButton > button:hover {
    background:rgba(126,111,220,.15); border-color:rgba(164,153,255,.28);
    color:#FFFFFF; transform:translateX(2px); box-shadow:none;
}
[data-testid="stSidebar"] div.stButton > button[kind="primary"] {
    background:linear-gradient(100deg,rgba(121,87,245,.26),rgba(35,141,187,.18));
    border-color:rgba(164,153,255,.38); color:#FFFFFF;
}
.stButton > button, .stDownloadButton > button {
    background: linear-gradient(100deg, #7957F5, #238DBB);
    color: white; border: 1px solid #8171D8; border-radius: 13px;
    padding: .65rem 1rem; font-weight: 700; transition: .2s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    color: white; border-color: #B9ADFF;
    box-shadow: 0 0 20px #7957F566; transform: translateY(-1px);
}
[data-testid="stMetric"], [data-testid="stExpander"], div[data-testid="stForm"] {
    background: rgba(36, 39, 75, .72);
    border: 1px solid #45416D; border-radius: 16px; padding: 14px;
}
[data-testid="stMetricValue"] { color: #A99BFF; }
.stTabs [data-baseweb="tab"] { color: #C7C5E9; font-weight: 600; }
.stTabs [aria-selected="true"] { color: #A99BFF !important; }
hr { border-color: #393657; }
</style>
""", unsafe_allow_html=True)


# ==========================================
# OPTIONAL BEGINNER LEARNING JOURNEY
# ==========================================

if render_learning_portal():
    st.stop()


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.markdown(
    "<div class='sidebar-brand'>QUANTUM AI LAB</div>"
    "<div class='sidebar-subtitle'>Interactive quantum machine learning</div>",
    unsafe_allow_html=True,
)
st.sidebar.markdown("<div class='sidebar-section-label'>WORKSPACES</div>", unsafe_allow_html=True)

def _navigate_main_page(target_page):
    st.session_state["main_page_navigation"] = target_page

navigation_pages = [
    ("Dashboard", "Overview"),
    ("Dataset Generator", "Dataset Studio"),
    ("Classical vs Quantum", "Model Benchmark"),
    ("Quantum Kernel", "Quantum Kernel Explorer"),
    ("VQC Simulator", "Variational Classifier"),
    ("Circuit Playground", "Circuit Workbench"),
    ("Barren Plateau Lab", "Optimization Observatory"),
    ("Learning Journey", "Learning Journey"),
    ("Q-Bot Learning Buddy", "Q-Bot"),
]
if "main_page_navigation" not in st.session_state:
    st.session_state["main_page_navigation"] = "Dashboard"

for target_page, label in navigation_pages:
    is_active = st.session_state["main_page_navigation"] == target_page
    st.sidebar.button(
        label,
        key=f"sidebar_link_{target_page.lower().replace(' ', '_')}",
        type="primary" if is_active else "secondary",
        use_container_width=True,
        on_click=_navigate_main_page,
        args=(target_page,),
    )

page = st.session_state["main_page_navigation"]


# ==========================================
# DASHBOARD PAGE
# ==========================================

if page == "Learning Journey":

    render_learning_portal(force=True)
    st.stop()


elif page == "Dashboard":

    # Main laboratory landing page: designed as a product dashboard,
    # not as a curriculum or list of lesson topics.
    st.markdown("""
    <style>
      .lab-hero {
        position:relative; overflow:hidden; padding:clamp(36px,7vw,88px);
        border-radius:26px; min-height:calc(100vh - 5rem);
        display:flex; flex-direction:column; justify-content:center;
        background:
          radial-gradient(circle at 82% 25%, rgba(67,210,230,.22), transparent 27%),
          radial-gradient(circle at 70% 100%, rgba(139,92,246,.30), transparent 38%),
          linear-gradient(115deg,#17162f 0%,#20204a 48%,#10364a 100%);
        border:1px solid rgba(151,164,230,.28);
        box-shadow:0 22px 65px rgba(0,0,0,.22);
      }
      .lab-eyebrow {font-size:11px;letter-spacing:2.4px;font-weight:800;color:#9de7ed;text-transform:uppercase}
      .lab-hero h1 {font-size:clamp(48px,7vw,88px);line-height:1.02;margin:22px 0 20px;color:#fff!important;letter-spacing:-2.5px;max-width:980px}
      .lab-hero p {font-size:clamp(18px,2vw,23px);line-height:1.65;max-width:760px;color:#d7def3;margin:0}
      .lab-hero-note {display:inline-flex;gap:8px;align-items:center;margin-top:22px;padding:8px 12px;border:1px solid rgba(185,202,240,.24);border-radius:999px;background:rgba(9,15,35,.28);font-size:12px;color:#dce9fa}
      .lab-section-kicker {font-size:11px;letter-spacing:2px;text-transform:uppercase;color:#9da8ca;font-weight:800;margin-bottom:5px}
      .lab-card {height:100%;min-height:172px;padding:20px 20px 17px;border:1px solid rgba(142,151,204,.22);border-radius:19px;background:linear-gradient(145deg,rgba(34,37,72,.88),rgba(17,31,52,.88));}
      .lab-card-number {font-size:11px;letter-spacing:1.6px;color:#8da8c9;font-weight:800}
      .lab-card h3 {font-size:19px;margin:10px 0 7px;color:#f4f5ff!important}
      .lab-card p {font-size:13px;line-height:1.55;color:#bfc8e0;margin:0;min-height:42px}
      .lab-card-tag {display:inline-block;margin-top:14px;padding:5px 9px;border-radius:7px;background:rgba(129,112,225,.13);color:#c7bcff;font-size:10px;letter-spacing:.8px;text-transform:uppercase}
      .lab-stat {padding:15px 17px;border-radius:15px;border:1px solid rgba(143,154,203,.18);background:rgba(30,34,65,.58)}
      .lab-stat-label {font-size:10px;letter-spacing:1.5px;text-transform:uppercase;color:#9ba8c8;font-weight:750}
      .lab-stat-value {font-size:23px;font-weight:750;color:#f1f3ff;margin-top:5px}
      .lab-stat-sub {font-size:11px;color:#aebbd4;margin-top:2px}
      .lab-panel {padding:20px;border-radius:19px;border:1px solid rgba(143,154,203,.2);background:rgba(21,27,53,.62)}
      div[data-testid="stButton"] button[kind="secondary"] {border:1px solid rgba(155,164,220,.35);background:rgba(92,91,153,.16)}
    </style>
    <section class="lab-hero">
      <div class="lab-eyebrow">Quantum machine learning · Interactive research environment</div>
      <h1>Explore the quantum<br>side of machine learning.</h1>
      <p>Build datasets, run classical and quantum classifiers, inspect circuits, and see how optimization behaves — all in one hands-on simulation lab.</p>
      <div class="lab-hero-note"><span style="color:#77e0e7">●</span> SIMULATION ENVIRONMENT <span style="opacity:.45">/</span> PENNYLANE + PYTHON</div>
    </section>
    """, unsafe_allow_html=True)

    st.write("")
    # High-level status indicators
    current_samples = len(st.session_state.get("X", [])) if "X" in st.session_state else 0
    dataset_label = st.session_state.get("dataset_name", "Not generated")
    classical_ready = "classical_result" in st.session_state
    quantum_ready = "quantum_result" in st.session_state
    m1, m2, m3, m4 = st.columns(4)
    for col, label, value, sub in [
        (m1, "ACTIVE DATASET", dataset_label if current_samples else "Not selected", f"{current_samples} samples" if current_samples else "Generate a dataset to begin"),
        (m2, "CLASSICAL MODEL", "Trained" if classical_ready else "Waiting", "RBF support vector machine"),
        (m3, "QUANTUM MODEL", "Trained" if quantum_ready else "Waiting", "Fidelity-kernel classifier"),
        (m4, "SIMULATION", "Ready", "Local PennyLane simulator"),
    ]:
        with col:
            st.markdown(f'<div class="lab-stat"><div class="lab-stat-label">{label}</div><div class="lab-stat-value">{value}</div><div class="lab-stat-sub">{sub}</div></div>', unsafe_allow_html=True)

    st.write("")
    left, right = st.columns([1.55, 1], gap="large")
    with left:
        st.markdown('<div class="lab-section-kicker">Start an experiment</div>', unsafe_allow_html=True)
        st.markdown("## Choose a place to begin")
        st.markdown("Select an experiment below. Each tool opens as a dedicated workspace with its own controls and visual results.")
        cards = [
            ("01", "Dataset Studio", "Create two-moons, circles, or linear data and inspect the feature space.", "DATA PREPARATION", "Dataset Generator"),
            ("02", "Model Benchmark", "Train classical and quantum classifiers on the same data and compare results.", "MODEL COMPARISON", "Classical vs Quantum"),
            ("03", "Quantum Kernel Explorer", "Map data into quantum states and inspect the fidelity kernel.", "FEATURE MAPS", "Quantum Kernel"),
            ("04", "Variational Classifier", "Train a parameterized quantum circuit and follow its loss curve.", "TRAINING", "VQC Simulator"),
            ("05", "Circuit Workbench", "Change gates, qubit count, and circuit depth; inspect the resulting state.", "CIRCUITS", "Circuit Playground"),
            ("06", "Optimization Observatory", "Explore cost landscapes, gradients, and barren-plateau behaviour.", "OPTIMIZATION", "Barren Plateau Lab"),
        ]
        for row in range(3):
            c1, c2 = st.columns(2, gap="medium")
            for col, item in zip((c1, c2), cards[row*2:row*2+2]):
                num, title, desc, tag, target = item
                with col:
                    st.markdown(f'<div class="lab-card"><div class="lab-card-number">EXPERIMENT {num}</div><h3>{title}</h3><p>{desc}</p><span class="lab-card-tag">{tag}</span></div>', unsafe_allow_html=True)
                    st.button(
                        f"Open {title} →",
                        key=f"dashboard_open_{target.replace(' ', '_').lower()}",
                        width="stretch",
                        on_click=_navigate_main_page,
                        args=(target,),
                    )

    with right:
        st.markdown('<div class="lab-section-kicker">Live workspace</div>', unsafe_allow_html=True)
        st.markdown("## Your feature space")
        st.markdown('<div class="lab-panel">', unsafe_allow_html=True)
        if "X" in st.session_state and "y" in st.session_state:
            preview_X = st.session_state["X"]
            preview_y = st.session_state["y"]
            preview_name = st.session_state.get("dataset_name", "Current dataset")
        else:
            preview_X, preview_y = generate_dataset("Two Moons", n_samples=180, noise=0.13)
            preview_name = "Preview · Two Moons"
        preview_df = pd.DataFrame({"Feature 1": preview_X[:, 0], "Feature 2": preview_X[:, 1], "Class": preview_y.astype(str)})
        preview_fig = px.scatter(preview_df, x="Feature 1", y="Feature 2", color="Class", color_discrete_map={"0":"#A78BFA", "1":"#42D6E5"}, title=preview_name)
        preview_fig.update_traces(marker={"size":7,"opacity":.82})
        preview_fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(9,15,31,.25)", font_color="#DCE4F7", height=310, margin=dict(l=8,r=8,t=42,b=8), legend_title_text="Class")
        st.plotly_chart(preview_fig, width="stretch", config={"displayModeBar":False})
        st.markdown('</div>', unsafe_allow_html=True)
        st.caption("A preview of the two-dimensional feature space. Generate your own dataset to use it in the experiments.")
        st.button(
            "Create or change dataset →",
            key="dashboard_dataset_cta",
            width="stretch",
            type="primary",
            on_click=_navigate_main_page,
            args=("Dataset Generator",),
        )

        st.write("")
        st.markdown('<div class="lab-panel"><div class="lab-section-kicker">Suggested workflow</div><h3 style="margin:7px 0 9px;color:#f4f5ff">From data to quantum model</h3><p style="font-size:13px;color:#bdc7df;line-height:1.7;margin:0">Prepare a dataset → establish a classical baseline → run the quantum kernel or variational model → inspect the circuit and optimization behaviour.</p></div>', unsafe_allow_html=True)

    st.write("")
    st.markdown('<div class="lab-section-kicker">Need a hand?</div>', unsafe_allow_html=True)
    help_col, bot_col, spacer_col = st.columns([1,1,2])
    with help_col:
        st.button(
            "Open Learning Journey", key="dashboard_learning_cta", width="stretch",
            on_click=_navigate_main_page, args=("Learning Journey",),
        )
    with bot_col:
        st.button(
            "Ask the Q-Bot", key="dashboard_qbot_cta", width="stretch",
            on_click=_navigate_main_page, args=("Q-Bot Learning Buddy",),
        )


# ==========================================
# DATASET GENERATOR PAGE
# ==========================================

elif page == "Dataset Generator":

    if not experiment_intro(
        "dataset_generator",
        "Make your own dot puzzle 🎨",
        "Think of a page full of red and blue dots. We will create those dots for the computer to learn from. Some patterns are easy, and some are twisty like a roller coaster!",
        [
            "Choose the kind of dot pattern.",
            "Choose how many dots to create.",
            "Choose how messy or noisy the pattern should be.",
            "Generate the dataset and explore it on the chart."
        ]
    ):
        st.stop()

    st.title("🎨 Dataset Generator")

    st.write(
        "Generate and visualize binary classification datasets."
    )

    st.divider()

    # --------------------------------------
    # DATASET CONTROLS
    # --------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        dataset_name = st.selectbox(
            "Select Dataset",
            [
                "Two Moons",
                "Concentric Circles",
                "Linear",
                "Random"
            ]
        )

    with col2:

        n_samples = st.slider(
            "Number of Samples",
            min_value=50,
            max_value=500,
            value=200,
            step=50
        )

    with col3:

        noise = st.slider(
            "Noise Level",
            min_value=0.0,
            max_value=0.5,
            value=0.15,
            step=0.05
        )

    # --------------------------------------
    # GENERATE BUTTON
    # --------------------------------------

    if st.button(
        "Generate Dataset",
        type="primary",
        width="stretch", key="generate_dataset_button"
    ):

        X, y = generate_dataset(
            dataset_name=dataset_name,
            n_samples=n_samples,
            noise=noise
        )

        st.session_state["X"] = X
        st.session_state["y"] = y

        st.session_state["dataset_name"] = dataset_name

    # Generate initial dataset automatically

    if "X" not in st.session_state:

        X, y = generate_dataset(
            dataset_name=dataset_name,
            n_samples=n_samples,
            noise=noise
        )

        st.session_state["X"] = X
        st.session_state["y"] = y

        st.session_state["dataset_name"] = dataset_name

    X = st.session_state["X"]
    y = st.session_state["y"]

    info = get_dataset_info(X, y)

    # --------------------------------------
    # DATASET STATISTICS
    # --------------------------------------

    st.divider()

    st.subheader("Dataset Statistics")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Samples",
        info["samples"]
    )

    c2.metric(
        "Features",
        info["features"]
    )

    c3.metric(
        "Class 0",
        info["class_0"]
    )

    c4.metric(
        "Class 1",
        info["class_1"]
    )

    # --------------------------------------
    # VISUALIZATION
    # --------------------------------------

    st.divider()

    st.subheader("Dataset Visualization")

    df = pd.DataFrame({
        "Feature 1": X[:, 0],
        "Feature 2": X[:, 1],
        "Class": y.astype(str)
    })

    fig = px.scatter(
        df,
        x="Feature 1",
        y="Feature 2",
        color="Class",
        color_discrete_map={
            "0": "#A78BFA",
            "1": "#22D3EE"
        },
        title=st.session_state["dataset_name"]
    )

    fig.update_traces(
        marker={
            "size": 9,
            "opacity": 0.85
        }
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0c0d16",
        plot_bgcolor="#151626",
        font_color="white",
        height=520
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    # --------------------------------------
    # DOWNLOAD DATASET
    # --------------------------------------

    st.divider()

    csv = df.to_csv(index=False)

    st.download_button(
        label="Download Dataset CSV",
        data=csv,
        file_name="quantum_dataset.csv",
        mime="text/csv"
    )

    st.success(
        "Dataset generated successfully!"
    )


# ==========================================
# FUTURE MODULES
# ==========================================



elif page == "Classical vs Quantum":

    st.title("⚖️ Classical vs Quantum")
    st.caption("Two approaches. One dataset. Let's see how they learn.")

    if not experiment_intro(
        "classical_quantum",
        "Two detectives solving the same puzzle 🕵️",
        "Imagine two friends sorting red and blue marbles. One uses a familiar sorting trick; the other uses a quantum-inspired way to compare patterns. We will give both the same dots and compare their answers.",
        [
            "Choose a dataset in Dataset Generator.",
            "Train a classical SVM and a quantum-kernel SVM.",
            "Compare their test accuracy.",
            "Explore the decision boundaries to see how each model separates the dots."
        ]
    ):
        st.stop()

    if "X" not in st.session_state:
        st.warning("Please generate a dataset first in Dataset Generator.")
        st.stop()

    X = st.session_state["X"]
    y = st.session_state["y"]
    dataset_name = st.session_state.get("dataset_name", "Current dataset")

    st.info(f"Current dataset: **{dataset_name}** · {len(X)} samples")

    if st.button("🚀 Train Both Models", type="primary",
                 width="stretch", key="train_both_models_button"):
        try:
            with st.spinner("Training classical SVM..."):
                classical = train_classical_svm(X, y)
            with st.spinner("Training quantum-kernel SVM..."):
                quantum = train_quantum_svm(X, y)

            st.session_state["classical_result"] = classical
            st.session_state["quantum_result"] = quantum
            st.session_state["trained_dataset"] = dataset_name
            st.session_state["trained_data_signature"] = hashlib.sha256(
                X.tobytes() + y.tobytes()
            ).hexdigest()
            st.session_state.pop("boundary_result", None)
            st.success("Both models have finished learning!")
        except Exception as error:
            st.error(f"Training failed: {error}")

    signature = hashlib.sha256(X.tobytes() + y.tobytes()).hexdigest()
    results_ready = (
        "classical_result" in st.session_state
        and "quantum_result" in st.session_state
        and st.session_state.get("trained_data_signature") == signature
    )

    if not results_ready:
        st.info("Train both models to unlock the comparison charts.")
        st.stop()

    classical = st.session_state["classical_result"]
    quantum = st.session_state["quantum_result"]

    left, right = st.columns(2)
    left.metric("Classical SVM accuracy", f"{classical['accuracy'] * 100:.1f}%")
    right.metric("Quantum-kernel SVM accuracy", f"{quantum['accuracy'] * 100:.1f}%")

    comparison = pd.DataFrame({
        "Model": ["Classical SVM", "Quantum-kernel SVM"],
        "Accuracy (%)": [classical["accuracy"] * 100, quantum["accuracy"] * 100]
    })
    fig = px.bar(comparison, x="Model", y="Accuracy (%)", color="Model",
                 text_auto=".1f", range_y=[0, 100],
                 color_discrete_sequence=["#A78BFA", "#22D3EE"])
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", showlegend=False, height=380)
    st.plotly_chart(fig, width="stretch")

    st.subheader("See how they draw the boundary")
    st.caption("The shaded regions show which class each trained model would predict.")
    if st.button("🪄 Generate Decision Boundaries", key="generate_boundaries_button"):
        try:
            with st.spinner("Calculating the prediction regions..."):
                st.session_state["boundary_result"] = generate_decision_boundary(
                    X, classical, quantum, resolution=30
                )
                st.session_state["boundary_signature"] = signature
        except Exception as error:
            st.error(f"Decision boundary calculation failed: {error}")

    if (st.session_state.get("boundary_signature") == signature
            and "boundary_result" in st.session_state):
        boundary = st.session_state["boundary_result"]
        c1, c2 = st.columns(2)
        for column, title, field in [
            (c1, "Classical SVM", "classical"),
            (c2, "Quantum-kernel SVM", "quantum")
        ]:
            with column:
                st.markdown(f"#### {title}")
                chart = go.Figure()
                chart.add_trace(go.Contour(
                    x=boundary["xx"][0], y=boundary["yy"][:, 0],
                    z=boundary[field],
                    colorscale=[[0, "#4C1D95"], [1, "#0891B2"]],
                    opacity=0.38, showscale=False,
                    contours=dict(coloring="fill", showlines=False)
                ))
                chart.add_trace(go.Scatter(
                    x=X[:, 0], y=X[:, 1], mode="markers",
                    marker=dict(color=y, colorscale=[[0, "#A78BFA"], [1, "#22D3EE"]],
                                size=7, line=dict(color="white", width=.5)),
                    name="Dataset points"
                ))
                chart.update_layout(
                    template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)", height=430,
                    xaxis_title="Feature 1", yaxis_title="Feature 2"
                )
                st.plotly_chart(chart, width="stretch")

    st.info(
        "A quantum model is not guaranteed to outperform a classical model. "
        "This project uses a classical simulator and compares the models on "
        "the same dataset and train/test split."
    )


elif page == "Quantum Kernel":

    st.title("🧬 Quantum Kernel Explorer")
    st.caption("A different way to measure how similar two data points are.")

    if not experiment_intro(
        "quantum_kernel",
        "The pattern detective 🔎",
        "Imagine you have two puzzle pieces. A quantum kernel gives us a way to compare how alike two data points look after a quantum circuit transforms them. The similarity scores help an SVM draw a dividing line.",
        [
            "Take the dataset you created.",
            "Map each point into a quantum state using a feature circuit.",
            "Compare pairs of states using their fidelity.",
            "Train a quantum-kernel SVM and inspect its result."
        ]
    ):
        st.stop()

    if "X" not in st.session_state:
        st.warning("Create a dataset first in Dataset Generator.")
        st.stop()

    X, y = st.session_state["X"], st.session_state["y"]
    st.write(f"Dataset: **{st.session_state.get('dataset_name', 'Current dataset')}**")
    if st.button("✨ Run Quantum Kernel Experiment", type="primary",
                 width="stretch", key="run_quantum_kernel_experiment"):
        try:
            with st.spinner("Mapping data into quantum states and training the model..."):
                result = train_quantum_svm(X, y)
            st.session_state["quantum_kernel_experiment"] = result
            st.success("Quantum-kernel experiment complete!")
        except Exception as error:
            st.error(f"Experiment failed: {error}")

    if "quantum_kernel_experiment" in st.session_state:
        result = st.session_state["quantum_kernel_experiment"]
        st.metric("Test accuracy", f"{result['accuracy'] * 100:.2f}%")
        st.subheader("Confusion matrix")
        cm_fig = px.imshow(result["confusion_matrix"], text_auto=True,
                           x=["Predicted 0", "Predicted 1"],
                           y=["Actual 0", "Actual 1"],
                           color_continuous_scale="Teal")
        cm_fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(cm_fig, width="stretch")
        st.caption(
            "The kernel compares quantum states using fidelity. "
            "This is a simulator-based experiment, not a run on quantum hardware."
        )


elif page == "VQC Simulator":

    if not experiment_intro(
        "vqc",
        "A tiny quantum learner 🧠",
        "Imagine a student who tries a question, checks the answer, and learns from mistakes. A variational quantum classifier does something similar: it adjusts circuit knobs to improve its predictions.",
        [
            "Choose how many learning rounds to run.",
            "Set the learning speed and circuit depth.",
            "Train the quantum circuit on your dataset.",
            "Watch the loss curve and check its predictions."
        ]
    ):
        st.stop()

    st.title("⚛️ Variational Quantum Classifier")

    st.write(
        "Train a parameterized quantum circuit "
        "for binary classification."
    )

    st.divider()

    if "X" not in st.session_state:

        st.warning(
            "Please generate a dataset first "
            "in the Dataset Generator."
        )

    else:

        X = st.session_state["X"]
        y = st.session_state["y"]

        st.subheader("Circuit Configuration")

        col1, col2, col3 = st.columns(3)

        with col1:
            epochs = st.slider(
                "Training epochs",
                min_value=5,
                max_value=100,
                value=25,
                step=5
            )

        with col2:
            learning_rate = st.slider(
                "Learning rate",
                min_value=0.01,
                max_value=0.5,
                value=0.1,
                step=0.01
            )

        with col3:
            circuit_depth = st.slider(
                "Circuit depth",
                min_value=1,
                max_value=4,
                value=2
            )

        st.info(
            f"Training on {len(X)} samples using "
            "a 2-qubit quantum circuit."
        )

        if st.button(
            "Train Quantum Classifier",
            type="primary",
            width="stretch",
            key="train_vqc_button"
        ):

            try:

                with st.spinner(
                    "Training quantum circuit..."
                ):

                    result = train_vqc(
                        X=X,
                        y=y,
                        epochs=epochs,
                        learning_rate=learning_rate,
                        circuit_depth=circuit_depth
                    )

                    st.session_state["vqc_result"] = result

                st.success(
                    "Quantum classifier trained successfully!"
                )

            except Exception as error:

                st.error(
                    f"Training failed: {error}"
                )

        # Display training results

        if "vqc_result" in st.session_state:

            result = st.session_state["vqc_result"]

            st.divider()

            st.subheader("Training Results")

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Test Accuracy",
                f"{result['accuracy'] * 100:.2f}%"
            )

            c2.metric(
    "Training Epochs",
    len(result["loss_history"]) - 1
)

            c3.metric(
                "Circuit Depth",
                result["circuit_depth"]
            )

            # Loss convergence

            st.divider()

            st.subheader("Cost Function Convergence")

            loss_df = pd.DataFrame({
                "Epoch": range(
                    1,
                    len(result["loss_history"]) + 1
                ),
                "Loss": result["loss_history"]
            })

            fig = px.line(
                loss_df,
                x="Epoch",
                y="Loss",
                markers=True,
                title="VQC Training Loss"
            )

            fig.update_traces(
                line_color="#A78BFA"
            )

            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#0c0d16",
                plot_bgcolor="#151626",
                height=400
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

            # Confusion matrix

            st.divider()

            st.subheader("Prediction Performance")

            fig = px.imshow(
                result["confusion_matrix"],
                text_auto=True,
                x=["Predicted 0", "Predicted 1"],
                y=["Actual 0", "Actual 1"],
                color_continuous_scale="Purples"
            )

            fig.update_layout(
                template="plotly_dark",
                height=400
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

            st.subheader("Prediction Examples")

            prediction_df = pd.DataFrame({
                "Actual": result["y_test"],
                "Predicted": result["predictions"],
                "Probability of Class 1": (
                    result["probabilities"]
                )
            })

            st.dataframe(
                prediction_df.head(15),
                width="stretch"
            )

            st.info(
                "The VQC uses trainable quantum circuit "
                "parameters optimized using gradient descent."
            )


elif page == "Circuit Playground":

    if not experiment_intro(
        "circuit_playground",
        "Build a tiny quantum machine ⚛️",
        "A qubit is like a special spinning coin. Quantum gates are instructions that change its state. You can choose gates, stack them into a circuit, and see the probabilities of different answers.",
        [
            "Choose the number of qubits.",
            "Choose the circuit depth and a gate.",
            "Set a rotation angle if your gate uses one.",
            "Run the simulator and inspect the circuit, probabilities and Bloch spheres."
        ]
    ):
        st.stop()

    st.title("⚛️ Quantum Circuit Playground")

    st.write(
        "Build, configure and simulate quantum circuits "
        "using interactive quantum gates."
    )

    st.divider()

    # CIRCUIT CONTROLS

    st.subheader("Circuit Configuration")

    col1, col2 = st.columns(2)

    with col1:

        n_qubits = st.slider(
            "Number of Qubits",
            min_value=2,
            max_value=4,
            value=2
        )

        circuit_depth = st.slider(
            "Circuit Depth",
            min_value=1,
            max_value=5,
            value=2
        )

    with col2:

        selected_gate = st.selectbox(
            "Select Quantum Gate",
            ["H", "X", "Y", "Z", "RX", "RY", "RZ"]
        )

        angle = st.slider(
            "Rotation Angle",
            min_value=0.0,
            max_value=6.28,
            value=0.5,
            step=0.1
        )

    st.divider()

    # GATE INFORMATION

    gate_info = {
        "H": "Hadamard: Creates superposition.",
        "X": "Pauli-X: Quantum NOT operation.",
        "Y": "Pauli-Y: Rotation around the Y axis by π.",
        "Z": "Pauli-Z: Changes the phase of the |1⟩ state.",
        "RX": "Rotation around the X axis.",
        "RY": "Rotation around the Y axis.",
        "RZ": "Rotation around the Z axis."
    }

    st.info(gate_info[selected_gate])

    # RUN CIRCUIT

    if st.button(
        "Run Quantum Circuit",
        type="primary",
        width="stretch", key="run_quantum_circuit_button"
    ):

        try:

            with st.spinner("Simulating quantum circuit..."):

                result = build_quantum_circuit(
                    n_qubits=n_qubits,
                    depth=circuit_depth,
                    gate=selected_gate,
                    angle=angle
                )

                st.session_state["circuit_result"] = result

            st.success("Quantum circuit executed successfully!")

        except Exception as error:

            st.error(f"Circuit error: {error}")

    # DISPLAY RESULTS

    if "circuit_result" in st.session_state:

        result = st.session_state["circuit_result"]

        st.divider()

        st.subheader("Circuit Information")

        c1, c2, c3 = st.columns(3)

        c1.metric("Qubits", result["n_qubits"])
        c2.metric("Circuit Depth", result["depth"])
        c3.metric("Selected Gate", result["gate"])

        # CIRCUIT DIAGRAM

        st.divider()

        st.subheader("Quantum Circuit Diagram")

        from modules.circuit_visualization import create_circuit_diagram

        circuit_fig = create_circuit_diagram(
            n_qubits=result["n_qubits"],
            depth=result["depth"],
            gate=result["gate"],
            angle=angle,
        )
        st.plotly_chart(
            circuit_fig,
            width="stretch",
            config={"displayModeBar": False},
            key="interactive_quantum_circuit_diagram",
        )
        st.caption(
            "Hover over a gate, control dot, connection, or qubit wire to inspect its role."
        )

        # MEASUREMENT PROBABILITIES

        st.divider()

        st.subheader("Measurement Probabilities")

        probabilities = result["probabilities"]

        outcomes = [
            format(i, f"0{result['n_qubits']}b")
            for i in range(len(probabilities))
        ]

        probability_df = pd.DataFrame({
            "Quantum State": outcomes,
            "Probability": probabilities
        })

        fig = px.bar(
            probability_df,
            x="Quantum State",
            y="Probability",
            color="Probability",
            color_continuous_scale="Purples",
            text_auto=".3f"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0c0d16",
            plot_bgcolor="#151626",
            yaxis_range=[0, 1],
            height=420
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

        st.metric(
            "Total Probability",
            f"{np.sum(probabilities):.4f}"
        )

        st.success(
            "Measurement probabilities calculated successfully."
        )

        # ==================================
        # BLOCH SPHERE VISUALIZATION
        # ==================================

        st.divider()

        st.subheader("3D Bloch Sphere")

        st.write(
            "Visualize the reduced state of each qubit "
            "after executing the quantum circuit."
        )

        bloch_vectors = result["bloch_vectors"]

        st.markdown(
            "Each sphere represents one qubit's **reduced state**. "
            "A vector on the surface represents a pure single-qubit state; "
            "a shorter vector can indicate a mixed reduced state caused by entanglement."
        )

        columns = st.columns(
            result["n_qubits"]
        )

        for i, column in enumerate(columns):

            with column:

                st.markdown(f"### Qubit {i}")

                bloch_fig = create_bloch_sphere(
                    bloch_vectors[i],
                    title=f"Qubit {i} State"
                )

                st.plotly_chart(
                    bloch_fig,
                    width="stretch",
                    key=f"bloch_qubit_{i}"
                )

                x, y, z = bloch_vectors[i]

                st.caption(
                    f"X: {x:.3f} | Y: {y:.3f} | Z: {z:.3f}"
                )



elif page == "Barren Plateau Lab":

    if not experiment_intro(
        "barren_plateau",
        "Why can learning get stuck? 🏔️",
        "Imagine walking across a huge flat field. If the ground is almost flat, it is hard to know which direction goes downhill. In quantum training, tiny gradients can make it difficult for the optimizer to improve the circuit.",
        [
            "Choose the number of qubits and random circuit samples.",
            "Measure gradients for circuits with different depths.",
            "Compare the gradient variance on a logarithmic chart.",
            "Discuss what the experiment suggests and what it cannot prove."
        ]
    ):
        st.stop()

    st.title("⚛️ Barren Plateau & Optimization Lab")

    st.write(
        "Explore quantum optimization, cost landscapes "
        "and vanishing gradients."
    )

    st.divider()

    # ======================================
    # OPTIMIZATION CONTROLS
    # ======================================

    st.subheader("Optimization Configuration")

    col1, col2, col3 = st.columns(3)

    with col1:
        epochs = st.slider(
            "Training epochs",
            min_value=10,
            max_value=150,
            value=50,
            step=10
        )

    with col2:
        learning_rate = st.slider(
            "Learning rate",
            min_value=0.01,
            max_value=0.5,
            value=0.1,
            step=0.01
        )

    with col3:
        resolution = st.slider(
            "Landscape resolution",
            min_value=20,
            max_value=70,
            value=40,
            step=10
        )

    # ======================================
    # RUN OPTIMIZATION
    # ======================================

    if st.button(
        "Run Quantum Optimization",
        type="primary",
        width="stretch",  key="run_optimization_button"
    ):

        with st.spinner("Optimizing quantum parameters..."):

            result = run_optimization(
                epochs=epochs,
                learning_rate=learning_rate
            )

            st.session_state["optimization_result"] = result

    if "optimization_result" in st.session_state:

        result = st.session_state["optimization_result"]

        st.divider()

        st.subheader("Optimization Results")

        c1, c2 = st.columns(2)

        c1.metric(
            "Final Cost",
            f"{result['final_loss']:.6f}"
        )

        c2.metric(
            "Training Epochs",
            result["final_parameters"].__len__()
            * 0 + len(result["loss_history"]) - 1
        )

        # ==================================
        # LOSS CONVERGENCE
        # ==================================

        st.subheader("Cost Function Convergence")

        loss_df = pd.DataFrame({
            "Epoch": range(
                len(result["loss_history"])
            ),
            "Cost": result["loss_history"]
        })

        fig = px.line(
            loss_df,
            x="Epoch",
            y="Cost",
            markers=True,
            title="Quantum Gradient Descent"
        )

        fig.update_traces(
            line_color="#A78BFA"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0c0d16",
            plot_bgcolor="#151626",
            height=400
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

        # ==================================
        # GRADIENT MAGNITUDE
        # ==================================

        st.subheader("Gradient Magnitude")

        gradient_df = pd.DataFrame({
            "Epoch": range(
                1,
                len(result["gradient_history"]) + 1
            ),
            "Gradient": result["gradient_history"]
        })

        fig = px.line(
            gradient_df,
            x="Epoch",
            y="Gradient",
            markers=True,
            title="Gradient Magnitude During Training"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0c0d16",
            plot_bgcolor="#151626",
            height=400
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

        st.success(
            "Quantum optimization completed."
        )

    # ======================================
    # COST LANDSCAPE
    # ======================================

    st.divider()

    st.subheader("Quantum Cost Landscape")

    st.write(
        "Explore how the cost function changes "
        "with two quantum circuit parameters."
    )

    if st.button("Generate Cost Landscape", key="generate_cost_landscape_button"):

        with st.spinner("Calculating cost landscape..."):

            theta_1, theta_2, costs = (
                generate_cost_landscape(
                    resolution=resolution
                )
            )

            st.session_state["landscape"] = (
                theta_1,
                theta_2,
                costs
            )

    if "landscape" in st.session_state:

        theta_1, theta_2, costs = (
            st.session_state["landscape"]
        )

        fig = px.imshow(
            costs,
            x=theta_1,
            y=theta_2,
            origin="lower",
            color_continuous_scale="Viridis",
            aspect="auto",
            labels={
                "x": "Parameter θ1",
                "y": "Parameter θ2",
                "color": "Cost"
            },
            title="Quantum Cost Function Landscape"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0c0d16",
            height=550
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    # ======================================
    # BARREN PLATEAU EXPERIMENT
    # ======================================

    st.divider()

    st.subheader("Barren Plateau Experiment")

    st.write(
        "Measure how gradient variance changes "
        "with quantum circuit depth."
    )

    col1, col2 = st.columns(2)

    with col1:

        n_qubits = st.slider(
            "Number of qubits",
            min_value=2,
            max_value=6,
            value=4,
            key="plateau_qubits"
        )

    with col2:

        samples = st.slider(
            "Random circuit samples",
            min_value=5,
            max_value=30,
            value=10,
            key="plateau_samples"
        )

    if st.button(
        "Analyze Barren Plateaus",
        type="primary",
        key="analyze_barren_plateaus_button"
    ):

        try:

            with st.spinner(
                "Calculating circuit gradients..."
            ):

                plateau_results = analyze_gradient_variance(
                    n_qubits=n_qubits,
                    depths=(1, 2, 4, 6),
                    samples=samples
                )

                st.session_state["plateau_results"] = (
                    plateau_results
                )

        except Exception as error:

            st.error(
                f"Gradient analysis failed: {error}"
            )

    if "plateau_results" in st.session_state:

        plateau_df = pd.DataFrame(
            st.session_state["plateau_results"]
        )

        st.subheader("Gradient Variance vs Circuit Depth")

        fig = px.line(
            plateau_df,
            x="depth",
            y="gradient_variance",
            markers=True,
            log_y=True,
            title="Empirical Gradient Variance"
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0c0d16",
            plot_bgcolor="#151626",
            xaxis_title="Circuit Depth",
            yaxis_title="Gradient Variance (log scale)",
            height=450
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

        st.dataframe(
            plateau_df,
            width="stretch"
        )

        st.info(
            "A barren plateau is associated with very small "
            "gradient variance. Results depend on circuit "
            "architecture, number of qubits, depth and "
            "random initialization. A decreasing trend is "
            "not guaranteed in every small simulation."
        )


elif page == "Q-Bot Learning Buddy":

    st.title("🤖 Q-Bot · Your Offline Quantum Learning Buddy")
    st.caption("A built-in learning assistant. No API key, internet connection, or paid credits required.")

    st.markdown(
        """
        <div style="background:linear-gradient(115deg,#30215F,#17445A);
        border:1px solid #6659A8;border-radius:18px;padding:20px 22px;margin-bottom:16px;">
          <div style="font-size:12px;letter-spacing:2px;color:#C7BBFF;font-weight:800;">YOUR FRIENDLY LAB COMPANION</div>
          <div style="font-size:25px;font-weight:800;color:#FFFFFF;margin:5px 0;">Big quantum ideas, made smaller ✨</div>
          <div style="color:#E4E4F8;">Ask a question, explore an idea, or ask Q-Bot to explain the results you've generated in this session.</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Build a factual snapshot from the experiments currently stored in this Streamlit session.
    qbot_context = {}
    if "X" in st.session_state:
        qbot_context["dataset"] = {
            "name": st.session_state.get("dataset_name", "Current dataset"),
            "samples": int(len(st.session_state["X"])),
            "features": int(st.session_state["X"].shape[1]),
        }
    if "classical_result" in st.session_state:
        qbot_context["classical"] = st.session_state["classical_result"]
    if "quantum_result" in st.session_state:
        qbot_context["quantum"] = st.session_state["quantum_result"]
    if "vqc_result" in st.session_state:
        qbot_context["vqc"] = st.session_state["vqc_result"]
    if "circuit_result" in st.session_state:
        qbot_context["circuit"] = st.session_state["circuit_result"]
    if "optimization_result" in st.session_state:
        qbot_context["optimization"] = st.session_state["optimization_result"]
    if "plateau_results" in st.session_state:
        qbot_context["plateau"] = st.session_state["plateau_results"]

    def qbot_offline_answer(question, context):
        """Small, transparent offline tutor using topic rules and live session results."""
        q = question.lower().strip()

        dataset = context.get("dataset")
        classical = context.get("classical")
        quantum = context.get("quantum")
        vqc = context.get("vqc")
        circuit = context.get("circuit")
        optimization = context.get("optimization")
        plateau = context.get("plateau")

        simple_intro = (
            "**Tiny version:** imagine teaching a computer with examples, "
            "like showing it lots of pictures of cats and dogs. It looks for patterns "
            "so it can make a good guess about a new example.\n\n"
        )

        if any(term in q for term in ["hello", "hi", "hey", "good morning", "good evening"]):
            return ("Hey, scientist! 👋 I'm Q-Bot. I work offline, so you don't need API credits. "
                    "Ask me about qubits, quantum gates, kernels, VQCs, accuracy, circuits, "
                    "optimization, or the results you've run in this app.")

        if any(term in q for term in ["my result", "my results", "my experiment", "what happened", "explain result", "explain my", "compare my"]):
            parts = ["**Here's what I can see in your current app session:**"]
            if dataset:
                parts.append(f"- Dataset: **{dataset['name']}**, with **{dataset['samples']} samples** and **{dataset['features']} features**.")
            else:
                parts.append("- No dataset has been generated in this session yet.")
            if classical:
                parts.append(f"- Classical SVM test accuracy: **{classical.get('accuracy', 0) * 100:.2f}%**.")
            if quantum:
                parts.append(f"- Quantum-kernel SVM test accuracy: **{quantum.get('accuracy', 0) * 100:.2f}%**.")
            if classical and quantum:
                delta = (quantum.get('accuracy', 0) - classical.get('accuracy', 0)) * 100
                if delta > 0.005:
                    parts.append(f"- In this run, the quantum-kernel model scored **{delta:.2f} percentage points higher**.")
                elif delta < -0.005:
                    parts.append(f"- In this run, the classical model scored **{abs(delta):.2f} percentage points higher**.")
                else:
                    parts.append("- The two models had approximately the same test accuracy in this run.")
                parts.append("This is only the result for this dataset and split. It does not show that one type of model is always better.")
            if vqc:
                parts.append(f"- VQC test accuracy: **{vqc.get('accuracy', 0) * 100:.2f}%**; recorded loss points: **{len(vqc.get('loss_history', []))}**.")
            if circuit:
                parts.append(f"- Latest circuit: **{circuit.get('n_qubits', '?')} qubits**, depth **{circuit.get('depth', '?')}**, selected gate **{circuit.get('gate', '?')}**.")
            if optimization:
                parts.append(f"- Latest optimization final cost: **{optimization.get('final_loss', float('nan')):.6f}**.")
            if plateau:
                parts.append("- You have also run the barren-plateau gradient-variance experiment.")
            if len(parts) == 1:
                parts.append("Run an experiment first, then ask me again and I'll summarize the results saved in this session.")
            return "\n\n".join(parts)

        if any(term in q for term in ["quiz", "test me", "question me", "practice question"]):
            return ("🎯 **Mini quiz!**\n\n"
                    "A normal computer bit stores either 0 or 1. What is special about a qubit?\n\n"
                    "A. It can be prepared in a quantum superposition of 0 and 1.\n"
                    "B. It is always both ordinary 0 and ordinary 1.\n"
                    "C. It stores every answer to every question.\n\n"
                    "**Think before revealing:** The best answer is **A**. Superposition is a quantum state, not simply a tiny classical switch doing two jobs at once.")

        if any(term in q for term in ["qubit", "superposition", "quantum bit"]):
            return (simple_intro + "**A qubit** is the basic unit of quantum information. A classical bit is 0 or 1. "
                    "A qubit can be prepared in a superposition of the basis states 0 and 1. "
                    "When measured in that basis, we get one outcome. The spinning-coin analogy can help at first, "
                    "but a qubit is not literally a coin spinning in the air.")

        if any(term in q for term in ["entangle", "entanglement"]):
            return ("**Tiny version:** imagine two special puzzle pieces that have to be described together. "
                    "**Entanglement** is a shared quantum state where the parts cannot be fully described "
                    "as independent states. Measuring one does not let us send a message faster than light.")

        if any(term in q for term in ["kernel", "fidelity", "feature map"]):
            return ("**Tiny version:** a kernel is a way to give two examples a similarity score. "
                    "Think of asking, ‘How alike are these two patterns?’\n\n"
                    "**In this project:** the quantum feature map turns each data point into a quantum state. "
                    "The fidelity kernel compares two states using the squared magnitude of their inner product. "
                    "A value near 1 means high state overlap; a value near 0 means low overlap.")

        if any(term in q for term in ["vqc", "variational", "trainable circuit"]):
            answer = ("**Tiny version:** a VQC is like a machine with adjustable knobs. It makes a guess, "
                     "checks how wrong it was, and adjusts its knobs to try to improve.\n\n"
                     "**Technical version:** a Variational Quantum Classifier uses a parameterized quantum circuit. "
                     "An optimizer updates its trainable parameters to reduce a loss function. Its performance "
                     "depends on the data, circuit, initialization and optimization process.")
            if vqc:
                losses = vqc.get("loss_history", [])
                answer += f"\n\n**Your latest VQC:** test accuracy is **{vqc.get('accuracy', 0) * 100:.2f}%** and there are **{len(losses)} recorded loss values**."
                if len(losses) >= 2:
                    answer += f" The recorded loss changed from **{losses[0]:.4f}** to **{losses[-1]:.4f}**."
            else:
                answer += "\n\nYou haven't trained a VQC in this session yet. Open the VQC Simulator to try it."
            return answer

        if any(term in q for term in ["accuracy", "classical vs", "which model", "better model", "svm"]):
            if classical and quantum:
                c_acc = classical.get("accuracy", 0) * 100
                q_acc = quantum.get("accuracy", 0) * 100
                delta = q_acc - c_acc
                winner = "quantum-kernel SVM" if delta > 0.005 else "classical SVM" if delta < -0.005 else "neither; they are approximately tied"
                return ("**Tiny version:** accuracy tells us what fraction of test examples the model guessed correctly.\n\n"
                        f"**Your current comparison:** classical SVM = **{c_acc:.2f}%**; quantum-kernel SVM = **{q_acc:.2f}%**. "
                        f"For this run, **{winner}** had the higher (or similar) score.\n\n"
                        "A single test split is not enough to prove that a model is generally better. Try another dataset or random split, and remember that both methods have different feature mappings and computational costs.")
            return ("**Tiny version:** accuracy is the number of test examples a model got right, divided by all test examples. "
                    "Go to **Classical vs Quantum** and train both models. Then ask me again and I'll compare their actual scores.")

        if any(term in q for term in ["gate", "hadamard", "pauli", "rx", "ry", "rz", "cnot", "circuit"]):
            if "hadamard" in q or " h gate" in q:
                detail = "The Hadamard gate takes a qubit in |0⟩ to an equal superposition of |0⟩ and |1⟩."
            elif "cnot" in q or "controlled not" in q:
                detail = "CNOT is a two-qubit gate: it flips the target qubit when the control qubit is |1⟩."
            elif "pauli-x" in q or " x gate" in q:
                detail = "Pauli-X swaps the computational basis states |0⟩ and |1⟩, like a quantum NOT gate."
            else:
                detail = "A quantum gate is an operation that changes a quantum state. A circuit is a sequence of gates applied to qubits. Rotation gates RX, RY and RZ rotate a qubit state around the corresponding Bloch-sphere axis."
            if circuit:
                detail += (f"\n\n**Your latest circuit:** {circuit.get('n_qubits', '?')} qubits, "
                          f"depth {circuit.get('depth', '?')}, selected gate {circuit.get('gate', '?')}. "
                          "The probability chart shows the possible computational-basis measurement outcomes from the simulated state.")
            else:
                detail += "\n\nTry the Circuit Playground to build and simulate a circuit."
            return detail

        if any(term in q for term in ["bloch", "sphere"]):
            return ("**Tiny version:** the Bloch sphere is a picture that helps us show the state of one qubit. "
                    "The arrow points in a direction that represents its state.\n\n"
                    "For a multi-qubit entangled state, the app displays each qubit's reduced state. Its Bloch vector can be shorter than the sphere's radius because that individual qubit can be mixed even when the full system is in a pure state.")

        if any(term in q for term in ["barren", "gradient", "plateau"]):
            answer = ("**Tiny version:** imagine trying to walk downhill, but the ground looks almost flat everywhere. "
                      "You can't easily tell which way to go.\n\n"
                      "**Technical version:** a barren plateau describes an optimization landscape where gradients "
                      "can become very small, making parameter updates difficult. Your lab estimates gradient "
                      "variance for selected random circuits. It is an empirical demonstration, not proof that every deeper circuit has a barren plateau.")
            if plateau:
                answer += "\n\nYou have run the gradient-variance experiment in this session. See the Barren Plateau Lab chart for the measured values."
            return answer

        if any(term in q for term in ["optimization", "cost", "loss", "learning rate", "epoch"]):
            answer = ("**Tiny version:** optimization is like adjusting a recipe after tasting it. The cost or loss "
                      "is a score for how wrong the current settings are; training tries to make that score smaller.\n\n"
                      "An epoch is one training pass as defined by the training routine. The learning rate controls "
                      "how large the parameter updates are. A very large rate can overshoot; a very small one can learn slowly.")
            if optimization:
                answer += f"\n\n**Your latest optimization:** final cost = **{optimization.get('final_loss', float('nan')):.6f}**."
            elif vqc:
                losses = vqc.get("loss_history", [])
                if losses:
                    answer += f"\n\n**Your latest VQC loss:** started at **{losses[0]:.4f}** and ended at **{losses[-1]:.4f}**."
            return answer

        if any(term in q for term in ["dataset", "two moons", "circles", "noise", "samples"]):
            if dataset:
                return (f"Your current dataset is **{dataset['name']}**, containing **{dataset['samples']} samples** "
                        f"and **{dataset['features']} features**.\n\nA dataset is a collection of examples the model learns from or is tested on. "
                        "Noise makes the examples less perfectly arranged, which can make classification harder.")
            return "A dataset is a collection of examples. In this lab, each example has two numerical features and a class label. Open Dataset Generator to create Two Moons, Concentric Circles, Linear or Random data."

        if any(term in q for term in ["real quantum", "quantum computer", "hardware", "pennylane"]):
            return ("This project uses **PennyLane with a simulator**, not a physical quantum computer. "
                    "The simulator calculates quantum states and measurement probabilities mathematically. "
                    "That makes it useful for learning and testing small circuits, but it does not demonstrate performance on quantum hardware.")

        return ("I can help with the topics built into my offline lesson library. Try asking me:\n\n"
                "- Explain a qubit or superposition like I'm seven.\n"
                "- What is quantum entanglement?\n"
                "- How does a quantum kernel work?\n"
                "- Explain my accuracy or VQC loss.\n"
                "- What does my Bloch sphere show?\n"
                "- Give me a mini quiz.\n\n"
                "I'm an offline, topic-based tutor, so I may not understand every open-ended question. I won't invent answers or experiment results.")

    # Keep chat history in session state. It resets when the Streamlit session is cleared.
    if "qbot_messages" not in st.session_state:
        st.session_state["qbot_messages"] = [{
            "role": "assistant",
            "content": (
                "Hi, I'm Q-Bot! 🌟 I'm your offline quantum learning buddy. "
                "No API credits needed. Ask me a question or choose a suggestion below. "
                "I'll explain the idea simply first, then add the science."
            )
        }]

    with st.expander("🧠 What can Q-Bot help with?", expanded=True):
        help_cols = st.columns(2)
        with help_cols[0]:
            st.markdown("- Qubits and superposition\n- Entanglement and quantum gates\n- Quantum kernels and fidelity")
        with help_cols[1]:
            st.markdown("- VQC training and loss\n- Accuracy and model comparison\n- Bloch spheres and barren plateaus")

    st.markdown("### 💬 Chat with Q-Bot")
    for message in st.session_state["qbot_messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("Ask about quantum AI or your experiment results...")
    if prompt:
        st.session_state["qbot_messages"].append({"role": "user", "content": prompt})
        answer = qbot_offline_answer(prompt, qbot_context)
        st.session_state["qbot_messages"].append({"role": "assistant", "content": answer})
        st.rerun()

    st.markdown("#### ✨ Try asking")
    suggestions = [
        "Explain quantum superposition like I'm 7",
        "Compare my model accuracy",
        "Explain my VQC loss",
        "Give me a mini quiz",
    ]
    suggestion_cols = st.columns(2)
    for index, suggestion in enumerate(suggestions):
        with suggestion_cols[index % 2]:
            if st.button(suggestion, key=f"qbot_suggestion_{index}", width="stretch"):
                st.session_state["qbot_messages"].append({"role": "user", "content": suggestion})
                answer = qbot_offline_answer(suggestion, qbot_context)
                st.session_state["qbot_messages"].append({"role": "assistant", "content": answer})
                st.rerun()

    if st.button("🧹 Clear chat", key="clear_qbot_chat", width="content"):
        st.session_state["qbot_messages"] = []
        st.rerun()


# ==========================================
# FOOTER
# ==========================================

st.sidebar.markdown("---")

st.sidebar.caption(
    "Quantum AI Lab | Educational Simulator"
)
