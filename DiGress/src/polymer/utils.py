"""
utils.py
========
Shared utilities: atom vocabulary, normalization helpers,
RDKit/ASE conversion, validity checking.
"""

from __future__ import annotations

from typing import Optional
import numpy as np
import torch
from torch import Tensor

from polymer.cif_parser import ATOM_VOCAB, ATOM2IDX, BOND_VOCAB, BOND2IDX


# ---------------------------------------------------------------------------
# Graph validity checking (using RDKit)
# ---------------------------------------------------------------------------

def graph_to_rdkit_mol(node_types: Tensor, edge_index: Tensor, edge_types: Tensor):
    """
    Convert a generated graph to an RDKit molecule for validity checking.

    Args:
        node_types:  LongTensor [N]   — atom type indices
        edge_index:  LongTensor [2,E] — edges
        edge_types:  LongTensor [E]   — bond type indices

    Returns:
        rdkit.Chem.Mol if valid, None otherwise
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import RWMol, BondType

        BOND_IDX_TO_RDKIT = {
            1: BondType.SINGLE,
            2: BondType.DOUBLE,
            3: BondType.TRIPLE,
            4: BondType.AROMATIC,
        }

        mol = RWMol()

        # Add atoms
        for nt in node_types.tolist():
            sym = ATOM_VOCAB[nt] if nt < len(ATOM_VOCAB) else "C"
            if sym == "UNKNOWN":
                sym = "C"
            atom = Chem.Atom(sym)
            mol.AddAtom(atom)

        # Add bonds (deduplicate: only add i<j edges)
        added_edges = set()
        src = edge_index[0].tolist()
        dst = edge_index[1].tolist()
        et = edge_types.tolist()

        for i, j, bt in zip(src, dst, et):
            if i >= j:
                continue
            if (i, j) in added_edges:
                continue
            if bt == 0:  # NO_BOND
                continue
            rdkit_bt = BOND_IDX_TO_RDKIT.get(bt, BondType.SINGLE)
            mol.AddBond(i, j, rdkit_bt)
            added_edges.add((i, j))

        mol = mol.GetMol()
        Chem.SanitizeMol(mol)
        return mol

    except Exception:
        return None


def check_validity(graphs: list) -> dict:
    """
    Check validity of a list of generated PyG graphs.

    Returns:
        dict with keys: valid_count, valid_rate, smiles_list
    """
    valid = 0
    smiles_list = []

    for g in graphs:
        mol = graph_to_rdkit_mol(g.node_type, g.edge_index, g.edge_type)
        if mol is not None:
            valid += 1
            try:
                from rdkit import Chem
                smi = Chem.MolToSmiles(mol)
                smiles_list.append(smi)
            except Exception:
                smiles_list.append(None)

    return {
        "valid_count": valid,
        "valid_rate": valid / max(len(graphs), 1),
        "smiles_list": smiles_list,
    }


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

class Normalizer:
    """
    Simple z-score normalizer with optional log transform.
    Stores mean and std for denormalization.
    """

    def __init__(self, log_transform: bool = True):
        self.log_transform = log_transform
        self.mean: float = 0.0
        self.std: float = 1.0
        self._fitted = False

    def fit(self, values: np.ndarray) -> "Normalizer":
        if self.log_transform:
            values = np.log(np.clip(values, 1e-8, None))
        self.mean = float(np.mean(values))
        self.std = float(np.std(values))
        if self.std < 1e-8:
            self.std = 1.0
        self._fitted = True
        return self

    def transform(self, value: float) -> float:
        if self.log_transform:
            value = np.log(value + 1e-8)
        return (value - self.mean) / self.std

    def inverse_transform(self, value: float) -> float:
        raw = value * self.std + self.mean
        if self.log_transform:
            raw = np.exp(raw) - 1e-8
        return float(raw)

    def to_dict(self) -> dict:
        return {"mean": self.mean, "std": self.std, "log_transform": self.log_transform}

    @classmethod
    def from_dict(cls, d: dict) -> "Normalizer":
        n = cls(log_transform=d.get("log_transform", True))
        n.mean = d["mean"]
        n.std = d["std"]
        n._fitted = True
        return n


# ---------------------------------------------------------------------------
# DiGress data format helpers
# ---------------------------------------------------------------------------

def pyg_to_digress_format(data) -> dict:
    """
    Convert a PyG Data object to the dense tensor format DiGress expects.

    DiGress typically uses dense [N, N] adjacency matrices rather than
    sparse COO edge_index. This function performs the conversion.

    Returns:
        X: LongTensor [N, num_node_types]  — one-hot node types
        E: LongTensor [N, N, num_edge_types] — one-hot edge types (dense)
        y: FloatTensor [1, 1]              — graph-level property
    """
    N = data.num_nodes
    K = len(ATOM_VOCAB)
    J = len(BOND_VOCAB)

    # One-hot node types
    X = torch.zeros(N, K, dtype=torch.float32)
    nt = data.node_type.clamp(0, K - 1)
    X.scatter_(1, nt.unsqueeze(1), 1.0)

    # Dense adjacency with bond types
    E = torch.zeros(N, N, J, dtype=torch.float32)
    # Index 0 = NO_BOND everywhere initially
    E[:, :, 0] = 1.0

    src, dst = data.edge_index
    et = data.edge_type.clamp(0, J - 1)
    # Overwrite no-bond with actual bond type
    E[src, dst, 0] = 0.0
    E[src, dst].scatter_(1, et.unsqueeze(1), 1.0)

    y = data.y.view(1, -1) if hasattr(data, "y") and data.y is not None \
        else torch.zeros(1, 1)

    return {"X": X, "E": E, "y": y}


def digress_format_to_pyg(X: Tensor, E: Tensor, y: Optional[Tensor] = None):
    """
    Convert DiGress dense format back to sparse PyG Data.

    Args:
        X: [N, K] — one-hot or soft node types
        E: [N, N, J] — one-hot or soft edge types
    """
    from torch_geometric.data import Data

    N = X.shape[0]
    J = E.shape[2]

    # Discrete node types (argmax)
    node_type = X.argmax(dim=-1)  # [N]

    # Sparse edge representation (exclude NO_BOND edges)
    edge_type_dense = E.argmax(dim=-1)  # [N, N]
    mask = edge_type_dense != 0  # True where there's a bond
    # Also exclude self-loops
    mask.fill_diagonal_(False)

    src, dst = mask.nonzero(as_tuple=True)
    edge_index = torch.stack([src, dst], dim=0)
    edge_type = edge_type_dense[src, dst]

    # Dummy continuous features (ones)
    x = torch.ones(N, 10, dtype=torch.float32)
    edge_attr = torch.ones(edge_index.shape[1], 1, dtype=torch.float32)

    return Data(
        x=x,
        node_type=node_type,
        edge_index=edge_index,
        edge_attr=edge_attr,
        edge_type=edge_type,
        y=y,
        num_nodes=N,
    )


# ---------------------------------------------------------------------------
# ASE structure export
# ---------------------------------------------------------------------------

def pyg_to_ase_atoms(data):
    """
    Convert a PyG Data object to an ASE Atoms object.

    Useful for visualization and further analysis with ASE.
    """
    try:
        from ase import Atoms

        symbols = [
            ATOM_VOCAB[int(nt)] if int(nt) < len(ATOM_VOCAB) else "C"
            for nt in data.node_type
        ]
        symbols = [s if s != "UNKNOWN" else "C" for s in symbols]

        if hasattr(data, "pos") and data.pos is not None:
            positions = data.pos.numpy()
        else:
            positions = np.random.randn(data.num_nodes, 3)

        return Atoms(symbols=symbols, positions=positions)

    except ImportError:
        raise ImportError("ASE not installed. Run: pip install ase")


if __name__ == "__main__":
    # Quick test
    import torch

    node_types = torch.tensor([1, 2, 3, 4])  # H, C, N, O
    edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    edge_types = torch.tensor([1, 1, 2, 2])  # SINGLE, SINGLE, DOUBLE, DOUBLE

    mol = graph_to_rdkit_mol(node_types, edge_index, edge_types)
    if mol:
        from rdkit import Chem
        print(f"Valid molecule: {Chem.MolToSmiles(mol)}")
    else:
        print("Invalid molecule (expected for random graph)")
