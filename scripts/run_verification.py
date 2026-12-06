"""Quick verification script for PyTorch, PennyLane, PyG."""

def test_torch():
    try:
        import torch
        print("PyTorch version:", torch.__version__)
        print("CUDA available:", torch.cuda.is_available())
    except Exception as e:
        print("PyTorch import failed:", e)

def test_pennylane():
    try:
        import pennylane as qml
        import numpy as np
        dev = qml.device("default.qubit", wires=4)
        @qml.qnode(dev)
        def circuit(x):
            qml.AngleEmbedding(x, wires=range(4))
            for i in range(4):
                qml.RY(0.1, wires=i)
            return [qml.expval(qml.PauliZ(i)) for i in range(4)]
        x = np.array([0.1,0.2,0.3,0.4])
        out = circuit(x)
        print("PennyLane circuit output length:", len(out))
    except Exception as e:
        print("PennyLane test failed:", e)

def test_pyg():
    try:
        from torch_geometric.data import Data
        import torch
        x = torch.randn((4,3))
        edge_index = torch.tensor([[0,1,2],[1,2,3]], dtype=torch.long)
        data = Data(x=x, edge_index=edge_index)
        print("PyG Data created: nodes=", data.num_nodes)
    except Exception as e:
        print("PyTorch Geometric test failed or not installed:", e)

if __name__ == "__main__":
    test_torch()
    print("---")
    test_pennylane()
    print("---")
    test_pyg()
