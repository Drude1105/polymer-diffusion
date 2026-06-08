"""
preprocess.py
=============
Build the processed PyG dataset from CIF files + data.csv.

Usage:
    python scripts/preprocess.py \
        --cif_dir Polymer-CIF/ \
        --csv data.csv \
        --target_col dielectric_constant \
        --output_dir data/ \
        --method crystalnn \
        --log_target
"""

import argparse
import sys
import os

# Make src/ importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from polymer.polymer_dataset import PolymerDataset


def main():
    parser = argparse.ArgumentParser(description="Preprocess polymer CIF + CSV → PyG dataset")
    parser.add_argument("--cif_dir", default="Polymer-CIF/", help="Directory of .cif files")
    parser.add_argument("--csv", default="data.csv", help="CSV file with property labels")
    parser.add_argument("--target_col", default="dielectric_constant",
                        help="Column name for target property in CSV")
    parser.add_argument("--secondary_cols", nargs="*", default=[],
                        help="Additional property columns (e.g., bandgap)")
    parser.add_argument("--output_dir", default="data/",
                        help="Root directory for processed dataset cache")
    parser.add_argument("--method", choices=["crystalnn", "cutoff"], default="crystalnn",
                        help="Bonding algorithm (crystalnn recommended)")
    parser.add_argument("--log_target", action="store_true",
                        help="Take log(target) before normalization (recommended for ε)")
    parser.add_argument("--no_normalize", action="store_true",
                        help="Skip z-score normalization of target")
    parser.add_argument("--include_h", action="store_true",
                        help="Include hydrogen atoms in graphs (default: False)")
    parser.add_argument("--force_reload", action="store_true",
                        help="Re-parse all CIFs even if processed cache exists")
    args = parser.parse_args()

    print("=" * 60)
    print("Polymer Dataset Preprocessing")
    print("=" * 60)
    print(f"  CIF directory : {args.cif_dir}")
    print(f"  CSV file      : {args.csv}")
    print(f"  Target column : {args.target_col}")
    print(f"  Method        : {args.method}")
    print(f"  log(target)   : {args.log_target}")
    print(f"  Output dir    : {args.output_dir}")
    print()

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

    stats = dataset.summary()

    print("\n" + "=" * 60)
    print("Preprocessing complete!")
    print(f"Processed dataset saved to: {args.output_dir}/processed/")
    print()
    print("Next steps:")
    print("  1. Train regressor:")
    print(f"     python scripts/train_regressor.py --data_dir {args.output_dir}")
    print("  2. Train conditional DiGress:")
    print(f"     python scripts/train_conditional.py --data_dir {args.output_dir}")


if __name__ == "__main__":
    main()
