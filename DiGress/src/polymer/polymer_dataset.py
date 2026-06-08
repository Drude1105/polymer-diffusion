"""
polymer_dataset.py
==================
PyTorch Geometric Dataset for polymer graph diffusion.

Responsibilities:
  1. Match CIF files to data.csv rows (three auto-detected strategies)
  2. Parse CIF → graph using cif_parser.py
  3. Normalize target properties
  4. Cache processed graphs to disk (so parsing runs once)
  5. Provide train/val/test splits

Compatibility:
  Designed to mirror DiGress's abstract dataset interface so you can
  swap it in with minimal changes to the training loop.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data, InMemoryDataset
from torch_geometric.loader import DataLoader

from polymer.cif_parser import (
    parse_cif_to_pyg,
    extract_cif_metadata,
    dielectric_to_class,
    ATOM_VOCAB,
    BOND_VOCAB,
    NODE_FEAT_DIM,
)


# ---------------------------------------------------------------------------
# Matching strategies
# ---------------------------------------------------------------------------

class CifCsvMatcher:
    """
    Figures out how CIF filenames correspond to data.csv rows.

    Three auto-detected strategies (tried in order):
      A. CSV has a column with values like '0001', '0002' that match CIF stems
      B. CSV row index (0-based) + 1 == CIF numeric stem (e.g., row 0 → '0001.cif')
      C. CSV has a column containing full filenames (e.g., '0001.cif')

    Usage:
        matcher = CifCsvMatcher(df, cif_dir)
        cif_path, row = matcher.get(0)  # get CIF and CSV row for item 0
    """

    def __init__(self, df: pd.DataFrame, cif_dir: Path):
        self.df = df.reset_index(drop=True)
        self.cif_dir = cif_dir
        self.strategy, self.id_col = self._detect_strategy()
        print(f"[CifCsvMatcher] Using strategy '{self.strategy}'"
              + (f" with column '{self.id_col}'" if self.id_col else ""))

    def _detect_strategy(self) -> tuple[str, Optional[str]]:
        cif_stems = {p.stem for p in self.cif_dir.glob("*.cif")}

        # Strategy A: look for a column whose values match CIF stems
        for col in self.df.columns:
            col_values = self.df[col].astype(str)
            matches = sum(v in cif_stems for v in col_values)
            if matches >= 0.8 * len(self.df):
                return "column_id", col

        # Strategy C: look for a column with full filename values
        for col in self.df.columns:
            col_values = self.df[col].astype(str)
            matches = sum(v.replace(".cif", "") in cif_stems for v in col_values)
            if matches >= 0.8 * len(self.df):
                return "column_filename", col

        # Strategy B: row index → CIF number
        return "row_index", None

    def get_cif_path(self, row_idx: int) -> Optional[Path]:
        """Return the CIF path for a given DataFrame row index, or None if missing."""
        row = self.df.iloc[row_idx]

        if self.strategy == "column_id":
            stem = str(row[self.id_col]).strip()
            path = self.cif_dir / f"{stem}.cif"
        elif self.strategy == "column_filename":
            fname = str(row[self.id_col]).strip()
            stem = fname.replace(".cif", "")
            path = self.cif_dir / f"{stem}.cif"
        else:  # row_index
            # Row 0 → '0001.cif', row 1 → '0002.cif', etc.
            stem = str(row_idx + 1).zfill(4)
            path = self.cif_dir / f"{stem}.cif"

        return path if path.exists() else None

    def __len__(self) -> int:
        return len(self.df)


# ---------------------------------------------------------------------------
# PyG Dataset
# ---------------------------------------------------------------------------

class PolymerDataset(InMemoryDataset):
    """
    PyTorch Geometric dataset of polymer graphs.

    Args:
        root:            Root directory (processed data is cached in root/processed/)
        cif_dir:         Path to directory containing .cif files
        csv_path:        Path to data.csv with property labels
        target_col:      Column name for the conditioning target (dielectric constant)
        secondary_cols:  Additional property columns to include (e.g., ['bandgap'])
        method:          CIF parsing method: 'crystalnn' or 'cutoff'
        include_h:       Whether to include hydrogen atoms
        log_target:      If True, take log(target) — recommended for ε
        normalize:       If True, standardize target to zero mean, unit variance
        force_reload:    If True, re-parse all CIF files even if cache exists

    Example:
        dataset = PolymerDataset(
            root='data/',
            cif_dir='Polymer-CIF/',
            csv_path='data.csv',
            target_col='dielectric_constant',
        )
        loader = DataLoader(dataset, batch_size=32, shuffle=True)
    """

    def __init__(
        self,
        root: str,
        cif_dir: str,
        csv_path: str,
        target_col: str = "dielectric_constant",
        secondary_cols: list[str] | None = None,
        method: str = "crystalnn",
        include_h: bool = False,
        log_target: bool = True,
        normalize: bool = True,
        force_reload: bool = False,
        transform=None,
        pre_transform=None,
    ):
        self.cif_dir = Path(cif_dir)
        self.csv_path = Path(csv_path)
        self.target_col = target_col
        self.secondary_cols = secondary_cols or []
        self.method = method
        self.include_h = include_h
        self.log_target = log_target
        self.normalize = normalize

        # Statistics (filled after processing)
        self.target_mean: float = 0.0
        self.target_std: float = 1.0

        super().__init__(root, transform, pre_transform,
                         force_reload=force_reload)

        # Load cached data
        self.data, self.slices = torch.load(self.processed_paths[0],
                                            weights_only=False)

        # Load normalization stats
        stats_path = Path(self.processed_dir) / "stats.json"
        if stats_path.exists():
            with open(stats_path) as f:
                stats = json.load(f)
            self.target_mean = stats["mean"]
            self.target_std = stats["std"]

    @property
    def raw_file_names(self) -> list[str]:
        return [self.csv_path.name]

    @property
    def processed_file_names(self) -> list[str]:
        tag = f"{self.target_col}_{self.method}_h{int(self.include_h)}"
        return [f"polymer_dataset_{tag}.pt"]

    def download(self):
        pass  # Data is provided by the user

    def process(self):
        df = pd.read_csv(self.csv_path)

        # Validate target column
        if self.target_col not in df.columns:
            available = list(df.columns)
            raise KeyError(
                f"Column '{self.target_col}' not found in CSV.\n"
                f"Available columns: {available}"
            )

        matcher = CifCsvMatcher(df, self.cif_dir)

        data_list = []
        skipped = 0

        print(f"\nProcessing {len(df)} rows from {self.csv_path.name}...")

        for i in range(len(df)):
            row = df.iloc[i]
            cif_path = matcher.get_cif_path(i)

            if cif_path is None:
                skipped += 1
                continue

            target_val = row[self.target_col]
            if pd.isna(target_val):
                skipped += 1
                continue

            # Optional log transform
            if self.log_target:
                target_val = np.log(float(target_val) + 1e-8)
            else:
                target_val = float(target_val)

            # Secondary properties
            secondary_vals = []
            for col in self.secondary_cols:
                if col in df.columns and not pd.isna(row[col]):
                    secondary_vals.append(float(row[col]))
                else:
                    secondary_vals.append(0.0)

            try:
                data = parse_cif_to_pyg(
                    cif_path,
                    y=target_val,
                    y_class=dielectric_to_class(float(row[self.target_col])),
                    method=self.method,
                    include_hydrogen=self.include_h,
                )

                if secondary_vals:
                    data.y_secondary = torch.tensor(
                        secondary_vals, dtype=torch.float32
                    )

                # Store raw index for debugging
                data.csv_idx = torch.tensor([i], dtype=torch.long)

                if self.pre_transform is not None:
                    data = self.pre_transform(data)

                data_list.append(data)

            except Exception as ex:
                skipped += 1
                print(f"  [warn] row {i} ({cif_path.stem}): {ex}")

        print(f"\nSuccessfully processed: {len(data_list)}")
        print(f"Skipped: {skipped}")

        # Normalize target
        if self.normalize and data_list:
            ys = torch.stack([d.y for d in data_list]).squeeze()
            mean = ys.mean().item()
            std = ys.std().item()
            if std < 1e-8:
                std = 1.0
            for d in data_list:
                d.y = (d.y - mean) / std
            self.target_mean = mean
            self.target_std = std
            print(f"Target normalized: mean={mean:.4f}, std={std:.4f}")
        else:
            ys = torch.stack([d.y for d in data_list]).squeeze()
            self.target_mean = ys.mean().item()
            self.target_std = ys.std().item()

        # Save normalization stats
        stats = {"mean": self.target_mean, "std": self.target_std}
        with open(Path(self.processed_dir) / "stats.json", "w") as f:
            json.dump(stats, f, indent=2)

        # Collate and save
        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])

    def denormalize_target(self, y_normalized: torch.Tensor) -> torch.Tensor:
        """Convert normalized target back to original scale."""
        y = y_normalized * self.target_std + self.target_mean
        if self.log_target:
            y = torch.exp(y) - 1e-8
        return y

    def normalize_target(self, y: torch.Tensor) -> torch.Tensor:
        """Convert raw target value to normalized scale."""
        if self.log_target:
            y = torch.log(y + 1e-8)
        return (y - self.target_mean) / self.target_std

    # ------------------------------------------------------------------
    # Splits
    # ------------------------------------------------------------------

    def split(
        self,
        ratios: list[float] = [0.8, 0.1, 0.1],
        seed: int = 42,
    ) -> tuple["PolymerDataset", "PolymerDataset", "PolymerDataset"]:
        """
        Random train/val/test split.

        Returns three subsets that share the same underlying data tensors.
        """
        assert abs(sum(ratios) - 1.0) < 1e-6, "Ratios must sum to 1"

        n = len(self)
        rng = np.random.default_rng(seed)
        indices = rng.permutation(n)

        n_train = int(ratios[0] * n)
        n_val = int(ratios[1] * n)

        train_idx = indices[:n_train].tolist()
        val_idx = indices[n_train:n_train + n_val].tolist()
        test_idx = indices[n_train + n_val:].tolist()

        train_set = self.index_select(train_idx)
        val_set = self.index_select(val_idx)
        test_set = self.index_select(test_idx)

        print(f"Split: train={len(train_set)}, val={len(val_set)}, test={len(test_set)}")
        return train_set, val_set, test_set

    def split_by_dielectric(
        self,
        low_threshold: float = 3.5,
        train_ratio: float = 0.8,
        seed: int = 42,
    ) -> tuple["PolymerDataset", "PolymerDataset", "PolymerDataset"]:
        """
        Stratified split: ensure both low-ε and high-ε polymers appear in each split.
        """
        # Get raw dielectric values (denormalize)
        all_y = torch.stack([self[i].y for i in range(len(self))]).squeeze()
        all_y_raw = self.denormalize_target(all_y)

        low_mask = (all_y_raw < low_threshold).numpy()
        low_idx = np.where(low_mask)[0]
        high_idx = np.where(~low_mask)[0]

        rng = np.random.default_rng(seed)
        rng.shuffle(low_idx)
        rng.shuffle(high_idx)

        def _split_group(idx):
            n = len(idx)
            n_train = int(train_ratio * n)
            n_val = (n - n_train) // 2
            return idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]

        low_train, low_val, low_test = _split_group(low_idx)
        high_train, high_val, high_test = _split_group(high_idx)

        train_idx = np.concatenate([low_train, high_train]).tolist()
        val_idx = np.concatenate([low_val, high_val]).tolist()
        test_idx = np.concatenate([low_test, high_test]).tolist()

        print(f"Stratified split: train={len(train_idx)} (low={len(low_train)}, high={len(high_train)})")
        print(f"  val={len(val_idx)}, test={len(test_idx)}")

        return (
            self.index_select(train_idx),
            self.index_select(val_idx),
            self.index_select(test_idx),
        )

    # ------------------------------------------------------------------
    # DiGress compatibility properties
    # ------------------------------------------------------------------

    @property
    def num_node_types(self) -> int:
        """Number of discrete atom types (for DiGress node type vocabulary)."""
        return len(ATOM_VOCAB)

    @property
    def num_edge_types(self) -> int:
        """Number of discrete bond types (for DiGress edge type vocabulary)."""
        return len(BOND_VOCAB)

    @property
    def node_feat_dim(self) -> int:
        """Dimension of continuous node features."""
        return NODE_FEAT_DIM

    def get_marginal_distributions(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute marginal distributions over node types and edge types.

        DiGress uses these to set the noise schedule endpoint (the
        absorbing distribution for the discrete diffusion process).

        Returns:
            node_marginals:  FloatTensor [num_node_types]  — normalized
            edge_marginals:  FloatTensor [num_edge_types]  — normalized
        """
        node_counts = torch.zeros(self.num_node_types)
        edge_counts = torch.zeros(self.num_edge_types)

        for i in range(len(self)):
            d = self[i]
            for nt in d.node_type:
                node_counts[nt.clamp(0, self.num_node_types - 1)] += 1
            for et in d.edge_type:
                edge_counts[et.clamp(0, self.num_edge_types - 1)] += 1

        node_marginals = node_counts / node_counts.sum().clamp(min=1)
        edge_marginals = edge_counts / edge_counts.sum().clamp(min=1)

        return node_marginals, edge_marginals

    def summary(self) -> dict:
        """Print and return dataset statistics."""
        n = len(self)
        sizes = [self[i].num_nodes for i in range(n)]
        edges = [self[i].edge_index.shape[1] for i in range(n)]
        ys = self.denormalize_target(
            torch.stack([self[i].y for i in range(n)]).squeeze()
        )

        stats = {
            "num_graphs": n,
            "avg_nodes": float(np.mean(sizes)),
            "max_nodes": int(np.max(sizes)),
            "avg_edges": float(np.mean(edges)),
            "target_min": float(ys.min()),
            "target_max": float(ys.max()),
            "target_mean": float(ys.mean()),
            "target_std": float(ys.std()),
            "num_node_types": self.num_node_types,
            "num_edge_types": self.num_edge_types,
        }

        print("\n=== PolymerDataset Summary ===")
        for k, v in stats.items():
            print(f"  {k:25s}: {v}")
        return stats


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------

def make_dataloaders(
    dataset: PolymerDataset,
    batch_size: int = 32,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
    num_workers: int = 4,
    stratify: bool = True,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train/val/test DataLoaders from a PolymerDataset.
    """
    if stratify:
        train_set, val_set, test_set = dataset.split_by_dielectric(
            train_ratio=train_ratio, seed=seed
        )
    else:
        train_set, val_set, test_set = dataset.split(
            ratios=[train_ratio, val_ratio, 1.0 - train_ratio - val_ratio],
            seed=seed,
        )

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    import sys

    cif_dir = sys.argv[1] if len(sys.argv) > 1 else "Polymer-CIF"
    csv_path = sys.argv[2] if len(sys.argv) > 2 else "data.csv"

    dataset = PolymerDataset(
        root="data/",
        cif_dir=cif_dir,
        csv_path=csv_path,
        target_col="dielectric_constant",
        method="crystalnn",
        include_h=False,
        log_target=True,
        normalize=True,
    )

    dataset.summary()

    train, val, test = dataset.split()
    print(f"\nFirst training graph: {train[0]}")
