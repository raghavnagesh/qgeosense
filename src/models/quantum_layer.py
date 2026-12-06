"""PennyLane-based quantum layer wrapped for PyTorch.

Provides `QuantumLayer` which projects inputs to 4 angles, runs
a 4-qubit variational circuit, and returns a scalar logit per sample.
"""
import torch
import torch.nn as nn
try:
    import pennylane as qml
except Exception as e:
    raise ImportError("PennyLane is required for the quantum layer. Install with `pip install pennylane`.")


class QuantumLayer(nn.Module):
    def __init__(self, input_dim: int, n_qubits: int = 4, n_layers: int = 2):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        # classical projection to circuit input size (angles)
        self.proj = nn.Linear(input_dim, n_qubits)

        dev = qml.device('default.qubit', wires=n_qubits)

        weight_shapes = {"weights": (n_layers, n_qubits, 3)}

        @qml.qnode(dev, interface='torch', diff_method='backprop')
        def circuit(inputs, weights):
            # inputs: shape (n_qubits,)
            qml.templates.AngleEmbedding(inputs, wires=list(range(n_qubits)))
            qml.templates.StronglyEntanglingLayers(weights, wires=list(range(n_qubits)))
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        # TorchLayer maps the QNode into an nn.Module
        self.qlayer = qml.qnn.TorchLayer(circuit, weight_shapes)

        # map expectation outputs to single logit
        self.post = nn.Linear(n_qubits, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, input_dim) or (N, input_dim)
        angles = torch.tanh(self.proj(x)) * 3.14159265  # scale to [-pi, pi]
        q_out = self.qlayer(angles)  # (batch, n_qubits)
        out = self.post(q_out)  # (batch, 1)
        return out.squeeze(-1)
