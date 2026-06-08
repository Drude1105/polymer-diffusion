"""
preprocess.py
=============
Build the processed PyG dataset from CIF files.

Labels can come from two sources (--label_source):
  cif  (default) — read "Dielectric constant, total" directly from each CIF comment
  csv            — read a column from data.csv

Usage:
    # From CIF metadata (recommended):
    python scripts/preprocess.py \
        --cif_dir Polymer-CIF/ \
        --label_source cif \
        --output_dir data/ \
        --log_target

    # From CSV column:
    python scripts/preprocess.py \
        --cif_dir Polymer-CIF/ \
        --csv data.csv \
        --label_source csv \
        --target_col eib \
        --log_target
"""

import argparse
import sys
import os
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from polymer.cif_parser import (
    load_structure, structure_to_graph_crystalnn, structure_to_graph_cutoff,
    graph_dict_to_pyg, extract_cif_metadata, dielectric_to_class
)


def build_dataset_from_cif(
    cif_dir, output_dir, method, include_h, log_target, normalize, force_reload
):
    """
    Read dielectric constant directly from each CIF file's comment section.
    Label key: 'dielectric_constant_total'
    """
    import json
    import numpy as np
    import torch
    from torch_geometric.data import InMemoryDataset

    cif_dir = Path(cif_dir)
    output_dir = Path(output_dir)
    processed_dir = output_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    cache_path = processed_dir / f"polymer_cif_labels_{method}_h{int(include_h)}.pt"

    if cache_path.exists() and not force_reload:
        print(f"Cache found at {cache_path}. Use --force_reload to re-parse.")
        data, slices = torch.load(cache_path, weights_only=False)
        stats = json.load(open(processed_dir / "stats.json"))
        print(f"Loaded {slices['x'].shape[0] - 1} graphs from cache.")
        return data, slices, stats

    cif_files = sorted(cif_dir.glob("*.cif"))
    if not cif_files:
        raise FileNotFoundError(f"No .cif files found in {cif_dir}")

    print(f"\nParsing {len(cif_files)} CIF files (label source: CIF metadata)...")
    print(f"Bonding method: {method} | Include H: {include_h}\n")

    data_list = []
    skipped = 0

    for cif_path in cif_files:
        # Extract dielectric constant from CIF comments
        meta = extract_cif_metadata(cif_path)
        eps = meta.get("dielectric_constant_total")

        if eps is None:
            print(f"  [skip] {cif_path.stem}: no 'Dielectric constant, total' found")
            skipped += 1
            continue

        try:
            structure = load_structure(cif_path)
            if method == "crystalnn":
                graph = structure_to_graph_crystalnn(structure, include_hydrogen=include_h)
            else:
                graph = structure_to_graph_cutoff(structure, include_hydrogen=include_h)

            y_raw = float(np.log(eps + 1e-8)) if log_target else float(eps)

            data = graph_dict_to_pyg(
                graph,
                y=y_raw,
                y_class=dielectric_to_class(eps),
                cif_id=cif_path.stem,
            )
            data_list.append(data)
            n = data.num_nodes
            e = data.edge_index.shape[1]
            print(f"  [ok] {cif_path.stem}  nodes={n:3d}  edges={e:3d}  ε={eps:.4f}")

        except Exception as ex:
            print(f"  [err] {cif_path.stem}: {ex}")
            skipped += 1

    print(f"\nParsed {len(data_list)} structures, skipped {skipped}.")

    if not data_list:
        raise RuntimeError("No structures parsed successfully. Check CIF format.")

    # Normalize target
    ys = torch.stack([d.y for d in data_list]).squeeze()
    mean = ys.mean().item()
    std = max(ys.std().item(), 1e-8)

    if normalize:
        for d in data_list:
            d.y = (d.y - mean) / std
        print(f"Target normalized: mean={mean:.4f}, std={std:.4f}")

    stats = {"mean": mean, "std": std, "log_target": log_target, "label_source": "cif"}
    with open(processed_dir / "stats.json", "w") as f:
        import json
        json.dump(stats, f, indent=2)

    # Collate
    from torch_geometric.data import InMemoryDataset
    data, slices = InMemoryDataset.collate(data_list)
    torch.save((data, slices), cache_path)
    print(f"Saved to {cache_path}")

    return data, slices, stats


def build_dataset_from_csv(args):
    """Read labels from a CSV column (original behaviour)."""
    from polymer.polymer_dataset import PolymerDataset
    dataset = PolymerDataset(
        root=args.output_dir,
        cif_dir=args.cif_dir,
        csv_path=args.csv,
        target_col=args.target_col,
        secondary_cols=args.secondary_cols,
        method=args.method,
        include_h=args.include_h,
        log_target=args.log_target,
        normalize=not args.no_normalize,
        force_reload=args.force_reload,
    )
    dataset.summary()
    return dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cif_dir", default="Polymer-CIF/")
    parser.add_argument("--label_source", choices=["cif", "csv"], default="cif",
                        help="'cif' = read ε from CIF comment; 'csv' = read from CSV column")
    # CSV options (only needed if --label_source csv)
    parser.add_argument("--csv", default="data.csv")
    parser.add_argument("--target_col", default="eib")
    parser.add_argument("--secondary_cols", nargs="*", default=[])
    # Shared options
    parser.add_argument("--output_dir", default="data/")
    parser.add_argument("--method", choices=["crystalnn", "cutoff"], default="crystalnn")
    parser.add_argument("--log_target", action="store_true")
    parser.add_argument("--no_normalize", action="store_true")
    parser.add_argument("--include_h", action="store_true")
    parser.add_argument("--force_reload", action="store_true")
    args = parser.parse_args()

    print("=" * 60)
    print("Polymer Dataset Preprocessing")
    print("=" * 60)
    print(f"  CIF directory : {args.cif_dir}")
    print(f"  Label source  : {args.label_source}")
    print(f"  Method        : {args.method}")
    print(f"  log(target)   : {args.log_target}")
    print(f"  Output dir    : {args.output_dir}")
    print()

    if args.label_source == "cif":
        build_dataset_from_cif(
            cif_dir=args.cif_dir,
            output_dir=args.output_dir,
            method=args.method,
            include_h=args.include_h,
            log_target=args.log_target,
            normalize=not args.no_normalize,
            force_reload=args.force_reload,
        )
    else:
        build_dataset_from_csv(args)

    print("\n" + "=" * 60)
    print("Preprocessing complete!")
    print(f"Processed dataset saved to: {args.output_dir}/processed/")
    print()
    print("Next steps:")
    print("  1. Train regressor:")
    print(f"     python DiGress/scripts/train_regressor.py --data_dir {args.output_dir}")


if __name__ == "__main__":
    main()
