# QLEARNER
### Understand. Simulate. Experiment.

QLEARNER is an interactive Quantum Machine Learning platform designed to make quantum computing and machine learning easier to understand through practical demonstrations, simulations, and experiments.

The platform combines classical machine learning algorithms with quantum machine learning techniques, allowing users to explore their differences through interactive visualizations and hands-on experimentation.

## Project Overview

Quantum computing introduces new ways of processing information using quantum mechanical principles such as superposition and entanglement. QLEARNER provides an accessible environment to explore these concepts and understand how they can be applied to machine learning.

The application is built using Python and Streamlit, with PennyLane powering quantum circuit simulations and Scikit-learn supporting classical machine learning models.

## Features

### 1. Interactive Dashboard
- Central dashboard for accessing project modules.
- Overview of available experiments and learning tools.
- Navigation between quantum computing and machine learning features.

### 2. Dataset Exploration
- Generate and explore machine learning datasets.
- Work with datasets such as Moons, Circles, and Classification.
- Visualize dataset distributions.

### 3. Classical Machine Learning
- Train classical machine learning models.
- Implement Support Vector Machines (SVM).
- Explore model performance and decision boundaries.

### 4. Quantum Machine Learning
- Explore quantum machine learning algorithms.
- Implement quantum kernel methods.
- Compare classical and quantum model performance.
- Experiment with Variational Quantum Classifiers (VQC).

### 5. Quantum Circuit Playground
- Build and simulate quantum circuits.
- Experiment with quantum gates.
- Configure the number of qubits and circuit depth.
- Explore statevectors and measurement probabilities.
- Visualize quantum states and Bloch spheres.

### 6. Optimization and Barren Plateau Exploration
- Understand quantum model optimization.
- Explore cost functions and gradient-based optimization.
- Visualize optimization landscapes.
- Investigate gradient variance and barren plateau behaviour.

### 7. Interactive Learning Journey
- Follow a structured learning path from quantum computing fundamentals to quantum machine learning.
- Learn about qubits, superposition, measurement, gates, and entanglement.
- Explore quantum feature maps, kernels, and variational classifiers.
- Complete quizzes to test understanding.
- Progress through lessons at an individual pace.

### 8. Q-Bot Learning Assistant
- Ask questions about quantum computing and machine learning.
- Get explanations of concepts and algorithms.
- Understand experiment results.
- Use a locally running AI model through Ollama.
- Run the assistant locally without relying on external AI APIs.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| PennyLane | Quantum circuit simulation |
| Scikit-learn | Classical machine learning |
| NumPy | Numerical computation |
| Pandas | Data manipulation |
| Plotly | Interactive visualizations |
| Matplotlib | Scientific plotting |
| SciPy | Scientific computing |
| Ollama | Local AI model integration |

## Project Structure

```text
quantum-ai/
│
├── app.py
├── requirements.txt
│
├── modules/
│   ├── __init__.py
│   ├── datasets.py
│   ├── classical_ml.py
│   ├── quantum_kernel.py
│   ├── vqc.py
│   ├── circuit.py
│   ├── optimization.py
│   ├── decision_boundary.py
│   ├── bloch_sphere.py
│   ├── learning_content.py
│   └── learning_ui.py
│
└── assets/
```

The `modules` directory contains the individual components responsible for dataset generation, machine learning algorithms, quantum simulations, optimization, visualizations, and learning content.

## Installation and Setup

### Prerequisites

Install the following before running the project:

- Python 3.10 or later
- Visual Studio Code or another Python IDE
- Git (optional, for repository management)

### 1. Clone the Repository

```bash
git clone https://github.com/jovanajeboy/Quasar_Coders_Quantum_Learnathon.git
```

Navigate into the project directory:

```bash
cd Quasar_Coders_Quantum_Learnathon
```

### 2. Create a Virtual Environment

On Windows:

```powershell
python -m venv venv
```

Activate the environment:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

If Ollama integration is included in your local project, install its Python package:

```bash
pip install ollama
```

Make sure `ollama` is also included in `requirements.txt`.

### 4. Run the Application

Start the Streamlit application:

```bash
python -m streamlit run app.py
```

The application will open in your browser, usually at:

```text
http://localhost:8501
```

## Running Q-Bot with Ollama

QLEARNER can integrate Ollama to run an AI learning assistant locally.

### 1. Install Ollama

Download and install Ollama for Windows:

https://ollama.com/download/windows

### 2. Download a Model

For example, download the Llama 3.2 3B model:

```bash
ollama run llama3.2:3b
```

For systems with limited memory, a smaller model can be used:

```bash
ollama run llama3.2:1b
```

### 3. Start QLEARNER

Keep Ollama running in the background and launch the Streamlit application in your project environment:

```powershell
python -m streamlit run app.py
```

Q-Bot communicates with the locally running Ollama service. The model must be downloaded before it can be used offline.

## How to Use

1. Launch the QLEARNER application.
2. Explore the dashboard and available modules.
3. Select a dataset to begin an experiment.
4. Train classical and quantum machine learning models.
5. Compare model results and visualizations.
6. Explore quantum circuits and their measurement outcomes.
7. Follow the Learning Journey to understand the underlying concepts.
8. Use Q-Bot to ask questions and explore experiment results.

## Learning Objectives

Through QLEARNER, users can:

- Understand the fundamentals of quantum computing.
- Distinguish classical bits from quantum bits.
- Explore superposition, measurement, and entanglement.
- Understand quantum gates and quantum circuits.
- Learn the fundamentals of quantum machine learning.
- Compare classical and quantum machine learning approaches.
- Explore quantum kernels and variational quantum classifiers.
- Understand optimization challenges in quantum machine learning.

## Important Notes

- Quantum circuits are simulated using software; the application does not automatically execute experiments on real quantum hardware.
- Model performance depends on the selected dataset, parameters, and simulation settings.
- Q-Bot requires Ollama and a downloaded local model when using the Ollama integration.
- Some quantum simulations may take longer depending on circuit size and system resources.

## Future Improvements

Potential extensions include:

- Additional quantum machine learning algorithms.
- More quantum circuit visualization tools.
- Support for additional datasets.
- Improved model evaluation and comparison.
- More interactive quantum computing lessons.
- Expanded local AI assistant capabilities.
- Integration with real quantum computing hardware.

## Contributors

**Project:** QLEARNER  
**Repository:** [Quasar Coders – Quantum Learnathon](https://github.com/jovanajeboy/Quasar_Coders_Quantum_Learnathon)

## License

Add the appropriate license information before distributing or reusing this project.

---

**QLEARNER — Understand. Simulate. Experiment.**