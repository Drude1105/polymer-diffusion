"""
cif_parser.py
=============
Parse CIF files into graph representations compatible with DiGress.

Pipeline:
  CIF file → pymatgen Structure → atom graph dict → PyG Data

Two bonding strategies:
  1. Distance cutoff (fast, deterministic)
  2. CrystalNN (chemistry-aware, recommended for polymers)

Atom vocabulary is fixed so that node type indices are consistent
across the entire dataset. See ATOM_VOCAB below.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch_geometric.data import Data

# pymatgen
from pymatgen.core import Structure, Element
from pymatgen.io.cif import CifParser
from pymatgen.analysis.local_env import CrystalNN

warnings.filterwarnings("ignore")  # pymatgen is chatty

# ---------------------------------------------------------------------------
# Atom vocabulary
# ---------------------------------------------------------------------------
# Extend this list as needed. Index 0 is reserved for "unknown".
# Keep this fixed across your entire project — never reorder!
ATOM_VOCAB: list[str] = [
    "UNKNOWN",  # index 0
    "H",  "C",  "N",  "O",  "F",  "Si", "P",  "S",
    "Cl", "Br", "I",  "B",  "Al", "Se", "Te",
]

ATOM2IDX: dict[str, int] = {sym: i for i, sym in enumerate(ATOM_VOCAB)}

# Edge / bond type vocabulary
# Index 0: no bond (DiGress convention)
# Index 1: single bond, 2: double, 3: triple, 4: aromatic, 5: other/crystal
BOND_VOCAB: list[str] = ["NO_BOND", "SINGLE", "DOUBLE", "TRIPLE", "AROMATIC", "OTHER"]
BOND2IDX: dict[str, int] = {b: i for i, b in enumerate(BOND_VOCAB)}


# ---------------------------------------------------------------------------
# CIF metadata extraction
# ---------------------------------------------------------------------------

def extract_cif_metadata(cif_path: str | Path) -> dict:
    """
    Extract numeric properties encoded in CIF comment lines.

    DiGress convention: labels come from data.csv, but CIF metadata
    is useful for sanity-checking and as fallback.

    Example CIF comment format:
        # Dielectric constant, total: 3.78210E+00
        # Band gap at the HSE06 level (eV): 7.47570E+00
    """
    metadata: dict = {}
    pattern = re.compile(r"#\s*(.+?):\s*([-+]?\d*\.?\d+[eE]?[-+]?\d*)")

    with open(cif_path, "r", errors="ignore") as f:
        for line in f:
            m = pattern.search(line)
            if m:
                key = m.group(1).strip().lower().replace(" ", "_").replace(",", "")
                value = float(m.group(2))
                metadata[key] = value

    return metadata


# ---------------------------------------------------------------------------
# Structure loading
# ---------------------------------------------------------------------------

def load_structure(cif_path: str | Path) -> Structure:
    """
    Load a pymatgen Structure from a CIF file.

    Returns the first structure parsed (most CIF files contain one).
    Primitive cell is used (fewer atoms → smaller graphs).
    """
    cif_path = Path(cif_path)
    parser = CifParser(str(cif_path), occupancy_tolerance=2.0)
    structures = parser.get_structures(primitive=True)
    if not structures:
        raise ValueError(f"No structures found in {cif_path}")
    return structures[0]


# ---------------------------------------------------------------------------
# Atom feature extraction
# ---------------------------------------------------------------------------

def atom_features(element: Element) -> np.ndarray:
    """
    Continuous atom features (used as auxiliary node features alongside the
    discrete node type index required by DiGress).

    Returns a float32 array of shape [num_features].
    """
    def safe(val, default=0.0):
        try:
            v = float(val)
            return v if np.isfinite(v) else default
        except (TypeError, ValueError):
            return default

    feats = [
        safe(element.Z),                          # atomic number
        safe(element.X),                          # Pauling electronegativity
        safe(element.atomic_radius),              # atomic radius (Å)
        safe(element.row),                        # period
        safe(element.group),                      # group
        safe(element.number_of_shells()),         # electron shells
        safe(element.common_oxidation_states[0]  # most common oxidation state
             if element.common_oxidation_states else 0),
        1.0 if element.is_metal else 0.0,
        1.0 if element.is_metalloid else 0.0,
        1.0 if element.is_noble_gas else 0.0,
    ]
    return np.array(feats, dtype=np.float32)


NODE_FEAT_DIM = 10   # must match atom_features() output length


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def structure_to_graph_cutoff(
    structure: Structure,
    cutoff: float = 3.5,
    max_neighbors: int = 12,
    include_hydrogen: bool = True,
) -> dict:
    """
    Build a graph using a simple distance cutoff.

    Fast and deterministic, but may include spurious long-range edges.
    Good for prototyping.

    Returns a dict with keys:
        node_types  : np.ndarray [N]          — atom type indices
        node_feats  : np.ndarray [N, d]       — continuous atom features
        edge_index  : np.ndarray [2, E]       — COO format edges (undirected)
        edge_attr   : np.ndarray [E, 1]       — bond distance
        edge_types  : np.ndarray [E]          — bond type indices (all = OTHER)
        positions   : np.ndarray [N, 3]       — Cartesian coordinates
        elements    : list[str]               — element symbols, length N
    """
    sites = structure.sites

    # Optionally remove hydrogen
    if not include_hydrogen:
        sites = [s for s in sites if s.species_string != "H"]

    N = len(sites)
    if N == 0:
        raise ValueError("Empty structure after filtering")

    # Node features
    node_types = []
    node_feats = []
    elements = []
    positions = []

    for site in sites:
        sym = site.species_string
        elem = Element(sym)
        node_types.append(ATOM2IDX.get(sym, 0))  # 0 = UNKNOWN
        node_feats.append(atom_features(elem))
        elements.append(sym)
        positions.append(site.coords)

    node_types = np.array(node_types, dtype=np.int64)
    node_feats = np.stack(node_feats, axis=0)  # [N, d]
    positions = np.array(positions, dtype=np.float32)

    # Build site-to-index map for the filtered sites
    # (needed when structure is periodic and returns neighbor indices by original ordering)
    site_to_idx = {}
    for i, site in enumerate(sites):
        # Use a tuple of fractional coords as key (unique per site)
        key = tuple(np.round(structure.get_fractional_coordinates(site.coords), 6))
        site_to_idx[key] = i

    # Edge construction
    edge_src, edge_dst, edge_dist = [], [], []

    for i, site in enumerate(sites):
        neighbors = structure.get_neighbors(site, r=cutoff)
        # Sort by distance, take closest max_neighbors
        neighbors = sorted(neighbors, key=lambda n: n.nn_distance)[:max_neighbors]

        for nbr in neighbors:
            # Find the index of the neighbor in our filtered list
            nbr_sym = nbr.species_string
            if not include_hydrogen and nbr_sym == "H":
                continue
            nbr_key = tuple(np.round(structure.get_fractional_coordinates(nbr.coords), 6))
            j = site_to_idx.get(nbr_key)
            if j is None or j == i:
                continue
            edge_src.append(i)
            edge_dst.append(j)
            edge_dist.append(nbr.nn_distance)

    if not edge_src:
        # Fallback: fully-connected graph (shouldn't happen with reasonable cutoff)
        for i in range(N):
            for j in range(N):
                if i != j:
                    edge_src.append(i)
                    edge_dst.append(j)
                    d = np.linalg.norm(positions[i] - positions[j])
                    edge_dist.append(d)

    edge_index = np.array([edge_src, edge_dst], dtype=np.int64)  # [2, E]
    edge_attr = np.array(edge_dist, dtype=np.float32).reshape(-1, 1)  # [E, 1]
    edge_types = np.full(len(edge_src), BOND2IDX["OTHER"], dtype=np.int64)

    return {
        "node_types": node_types,
        "node_feats": node_feats,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "edge_types": edge_types,
        "positions": positions,
        "elements": elements,
    }


def structure_to_graph_crystalnn(
    structure: Structure,
    include_hydrogen: bool = False,
) -> dict:
    """
    Build a graph using pymatgen's CrystalNN bonding algorithm.

    CrystalNN uses Voronoi tessellation + electronegativity weighting
    to identify chemically meaningful bonds. Recommended for polymers.

    Falls back to distance-cutoff method if CrystalNN fails.
    """
    try:
        nn_finder = CrystalNN(search_cutoff=7.0, cation_anion=False)
        bonded = nn_finder.get_bonded_structure(structure)
    except Exception as e:
        warnings.warn(f"CrystalNN failed ({e}), falling back to cutoff method")
        return structure_to_graph_cutoff(structure, include_hydrogen=include_hydrogen)

    sites = structure.sites
    if not include_hydrogen:
        # Map original indices to filtered indices
        filtered_indices = [i for i, s in enumerate(sites) if s.species_string != "H"]
        orig_to_new = {orig: new for new, orig in enumerate(filtered_indices)}
    else:
        filtered_indices = list(range(len(sites)))
        orig_to_new = {i: i for i in filtered_indices}

    N = len(filtered_indices)
    node_types, node_feats, elements, positions = [], [], [], []

    for i in filtered_indices:
        site = sites[i]
        sym = site.species_string
        elem = Element(sym)
        node_types.append(ATOM2IDX.get(sym, 0))
        node_feats.append(atom_features(elem))
        elements.append(sym)
        positions.append(site.coords)

    node_types = np.array(node_types, dtype=np.int64)
    node_feats = np.stack(node_feats, axis=0)
    positions = np.array(positions, dtype=np.float32)

    edge_src, edge_dst, edge_dist = [], [], []
    bond_type_list = []

    for orig_i in filtered_indices:
        new_i = orig_to_new[orig_i]
        for site_nn in bonded.get_connected_sites(orig_i):
            orig_j = site_nn.index
            if orig_j not in orig_to_new:
                continue
            new_j = orig_to_new[orig_j]
            if new_i == new_j:
                continue
            edge_src.append(new_i)
            edge_dst.append(new_j)
            edge_dist.append(site_nn.dist)
            # CrystalNN doesn't give bond order; use OTHER
            bond_type_list.append(BOND2IDX["OTHER"])

    if not edge_src:
        return structure_to_graph_cutoff(
            structure, include_hydrogen=include_hydrogen
        )

    edge_index = np.array([edge_src, edge_dst], dtype=np.int64)
    edge_attr = np.array(edge_dist, dtype=np.float32).reshape(-1, 1)
    edge_types = np.array(bond_type_list, dtype=np.int64)

    return {
        "node_types": node_types,
        "node_feats": node_feats,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "edge_types": edge_types,
        "positions": positions,
        "elements": elements,
    }


# ---------------------------------------------------------------------------
# Convert graph dict → PyG Data
# ---------------------------------------------------------------------------

def graph_dict_to_pyg(
    graph: dict,
    y: Optional[float] = None,
    y_class: Optional[int] = None,
    cif_id: str = "",
) -> Data:
    """
    Convert a graph dict (from structure_to_graph_*) to a PyG Data object.

    Fields produced:
        x            FloatTensor [N, node_feat_dim]   — continuous atom feats
        node_type    LongTensor  [N]                  — discrete atom type index
        edge_index   LongTensor  [2, E]               — COO edges
        edge_attr    FloatTensor [E, 1]               — bond distance
        edge_type    LongTensor  [E]                  — discrete bond type index
        pos          FloatTensor [N, 3]               — Cartesian coords
        y            FloatTensor [1]                  — target property (ε)
        y_class      LongTensor  [1]                  — discretized class
        cif_id       str                              — provenance
    """
    data = Data()

    data.x = torch.from_numpy(graph["node_feats"])           # [N, d]
    data.node_type = torch.from_numpy(graph["node_types"])   # [N]
    data.edge_index = torch.from_numpy(graph["edge_index"])  # [2, E]
    data.edge_attr = torch.from_numpy(graph["edge_attr"])    # [E, 1]
    data.edge_type = torch.from_numpy(graph["edge_types"])   # [E]
    data.pos = torch.from_numpy(graph["positions"])          # [N, 3]

    if y is not None:
        data.y = torch.tensor([y], dtype=torch.float32)
    if y_class is not None:
        data.y_class = torch.tensor([y_class], dtype=torch.long)

    data.cif_id = cif_id
    data.num_nodes = graph["node_feats"].shape[0]

    return data


# ---------------------------------------------------------------------------
# High-level entry point
# ---------------------------------------------------------------------------

def parse_cif_to_pyg(
    cif_path: str | Path,
    y: Optional[float] = None,
    y_class: Optional[int] = None,
    method: str = "crystalnn",
    include_hydrogen: bool = False,
    cutoff: float = 3.5,
) -> Data:
    """
    Full pipeline: CIF file → PyG Data object.

    Args:
        cif_path:          Path to the .cif file
        y:                 Target property value (e.g., dielectric constant)
        y_class:           Discretized class index (for classifier guidance)
        method:            'crystalnn' (recommended) or 'cutoff'
        include_hydrogen:  Whether to include H atoms as nodes
        cutoff:            Distance cutoff in Å (only used if method='cutoff')

    Returns:
        PyG Data object ready for training
    """
    cif_path = Path(cif_path)
    structure = load_structure(cif_path)

    if method == "crystalnn":
        graph = structure_to_graph_crystalnn(structure, include_hydrogen=include_hydrogen)
    else:
        graph = structure_to_graph_cutoff(structure, cutoff=cutoff,
                                          include_hydrogen=include_hydrogen)

    return graph_dict_to_pyg(
        graph,
        y=y,
        y_class=y_class,
        cif_id=cif_path.stem,
    )


# ---------------------------------------------------------------------------
# Dielectric constant binning (for classifier guidance)
# ---------------------------------------------------------------------------

# These thresholds define 5 classes of dielectric constant.
# Adjust based on your dataset's distribution!
DIELECTRIC_BINS = [2.0, 3.5, 5.0, 8.0]  # boundaries
# Class 0: ε < 2.0    (ultra-low, excellent insulator)
# Class 1: 2.0 ≤ ε < 3.5  (low dielectric, target zone)
# Class 2: 3.5 ≤ ε < 5.0  (medium)
# Class 3: 5.0 ≤ ε < 8.0  (high)
# Class 4: ε ≥ 8.0    (very high)

def dielectric_to_class(eps: float) -> int:
    """Convert a dielectric constant value to a class index."""
    for i, threshold in enumerate(DIELECTRIC_BINS):
        if eps < threshold:
            return i
    return len(DIELECTRIC_BINS)


# ---------------------------------------------------------------------------
# Batch parsing utility
# ---------------------------------------------------------------------------

def parse_cif_directory(
    cif_dir: str | Path,
    property_map: dict[str, float],  # cif_id → dielectric value
    method: str = "crystalnn",
    include_hydrogen: bool = False,
    verbose: bool = True,
) -> list[Data]:
    """
    Parse all CIF files in a directory, attaching labels from property_map.

    Args:
        cif_dir:       Directory containing .cif files
        property_map:  Dict mapping cif_id (filename stem) → dielectric value
        method:        Bonding method ('crystalnn' or 'cutoff')

    Returns:
        List of PyG Data objects
    """
    cif_dir = Path(cif_dir)
    cif_files = sorted(cif_dir.glob("*.cif"))

    if not cif_files:
        raise FileNotFoundError(f"No .cif files found in {cif_dir}")

    dataset = []
    errors = []

    for cif_path in cif_files:
        cif_id = cif_path.stem
        y = property_map.get(cif_id)
        if y is None:
            if verbose:
                print(f"  [skip] {cif_id}: not in property_map")
            continue

        try:
            data = parse_cif_to_pyg(
                cif_path,
                y=y,
                y_class=dielectric_to_class(y),
                method=method,
                include_hydrogen=include_hydrogen,
            )
            dataset.append(data)
            if verbose:
                n = data.num_nodes
                e = data.edge_index.shape[1]
                print(f"  [ok] {cif_id}  nodes={n}  edges={e}  ε={y:.4f}")
        except Exception as ex:
            errors.append((cif_id, str(ex)))
            if verbose:
                print(f"  [err] {cif_id}: {ex}")

    if errors and verbose:
        print(f"\n{len(errors)} files failed to parse:")
        for cid, msg in errors:
            print(f"  {cid}: {msg}")

    print(f"\nParsed {len(dataset)} structures successfully.")
    return dataset


if __name__ == "__main__":
    # Quick test: parse a single CIF file
    import sys

    if len(sys.argv) < 2:
        print("Usage: python cif_parser.py path/to/file.cif")
        sys.exit(1)

    cif_file = sys.argv[1]
    print(f"Parsing {cif_file} ...")

    meta = extract_cif_metadata(cif_file)
    print(f"CIF metadata: {meta}")

    data = parse_cif_to_pyg(
        cif_file,
        y=meta.get("dielectric_constant_total", 0.0),
        method="crystalnn",
        include_hydrogen=False,
    )
    print(f"\nPyG Data object:")
    print(f"  Nodes:      {data.num_nodes}")
    print(f"  Edges:      {data.edge_index.shape[1]}")
    print(f"  Node types: {data.node_type.unique().tolist()}")
    print(f"  y (ε):      {data.y.item():.4f}")
    print(f"  x shape:    {data.x.shape}")
