"""
train_regressor.py
==================
Train a GNN regressor to predict dielectric constant from polymer graphs.

Key design: the regressor is trained on NOISY graphs (with random DiGress
noise levels applied) so it can serve as a guidance signal during sampling.

Usage:
    python scripts/train_regressor.py \
        --data_dir data/ \
        --target_col dielectric_constant \
        --epochs 100 \
        --lr 1e-3 \
        --hidden_dim 128 \
        --num_layers 4 \
        --noise_augment \
        --output_dir checkpoints/
"""

import argparse
import os
import sys
import json
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch_geometric.loader import DataLoader

from polymer.polymer_dataset import PolymerDataset, make_dataloaders
from polymer.property_predictor import build_regressor, RegressorLoss


# ---------------------------------------------------------------------------
# Noise augmentation (forward diffusion mock)
# ---------------------------------------------------------------------------

def apply_marginal_noise(batch, t_values, num_node_types=16, num_edge_types=6):
    """
    Apply DiGress-style noise to a batch of graphs.

    For simplicity, we use uniform noise (which is a valid endpoint for
    DiGress's marginal noise schedule). For exact DiGress noise, import
    the DiGress diffusion module and call its forward process.

    Args:
        batch:          PyG Batch of clean graphs
        t_values:       LongTensor [B] — noise level for each graph
        num_node_types: Size of node type vocabulary
        num_edge_types: Size of edge type vocabulary

    Returns:
        noisy_batch (copy of batch with node_type and edge_type corrupted)
    """
    import copy
    noisy = copy.copy(batch)

    T_max = 500  # must match your DiGress T

    # Compute per-node and per-edge noise probabilities
    # p(corrupt) = t / T  (linear schedule)
    t_node = t_values[batch.batch].float() / T_max        # [N]
    t_edge = t_values[batch.batch[batch.edge_index[0]]].float() / T_max  # [E]

    # Node type corruption: with probability p, replace with random type
    node_type_orig = batch.node_type.clone()
    corrupt_mask_n = torch.rand(node_type_orig.shape[0]) < t_node
    random_node_types = torch.randint(0, num_node_types, node_type_orig.shape)
    noisy_node_type = torch.where(corrupt_mask_n, random_node_types, node_type_orig)
    noisy.node_type = noisy_node_type

    # Edge type corruption
    edge_type_orig = batch.edge_type.clone()
    corrupt_mask_e = torch.rand(edge_type_orig.shape[0]) < t_edge
    random_edge_types = torch.randint(0, num_edge_types, edge_type_orig.shape)
    noisy_edge_type = torch.where(corrupt_mask_e, random_edge_types, edge_type_orig)
    noisy.edge_type = noisy_edge_type

    return noisy


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, loader, device, loss_fn):
    model.eval()
    total_mse = 0.0
    total_mae = 0.0
    n = 0

    for batch in loader:
        batch = batch.to(device)
        t = torch.zeros(batch.num_graphs, dtype=torch.long, device=device)
        pred = model.predict_from_batch(batch, t=t)
        losses = loss_fn(pred, batch.y, t)
        total_mse += losses["mse"].item() * batch.num_graphs
        total_mae += losses["mae"].item() * batch.num_graphs
        n += batch.num_graphs

    return {"mse": total_mse / n, "mae": total_mae / n}


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    # Load dataset
    dataset = PolymerDataset(
        root=args.data_dir,
        cif_dir=args.cif_dir,
        csv_path=args.csv,
        target_col=args.target_col,
    )
    train_set, val_set, _ = dataset.split_by_dielectric(train_ratio=0.8)

    train_loader = DataLoader(train_set, batch_size=args.batch_size,
                              shuffle=True, num_workers=2)
    val_loader = DataLoader(val_set, batch_size=args.batch_size,
                            shuffle=False, num_workers=2)

    # Build model
    model_kwargs = dict(
        node_feat_dim=dataset.node_feat_dim,
        num_node_types=dataset.num_node_types,
        edge_feat_dim=1,
        num_edge_types=dataset.num_edge_types,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        use_time_embedding=args.noise_augment,
        output_dim=1,
    )
    model = build_regressor(**model_kwargs).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr / 100)
    loss_fn = RegressorLoss()

    os.makedirs(args.output_dir, exist_ok=True)

    best_val_mse = float("inf")
    history = {"train_mse": [], "val_mse": [], "val_mae": []}

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_mse = 0.0

        for batch in train_loader:
            batch = batch.to(device)
            B = batch.num_graphs

            # Sample random noise level for each graph
            if args.noise_augment:
                t = torch.randint(0, 500, (B,), device=device)
                noisy_batch = apply_marginal_noise(batch, t)
                pred = model.predict_from_batch(noisy_batch, t=t)
            else:
                t = torch.zeros(B, dtype=torch.long, device=device)
                pred = model.predict_from_batch(batch, t=t)

            losses = loss_fn(pred, batch.y, t)
            optimizer.zero_grad()
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_mse += losses["mse"].item()

        scheduler.step()

        # Validation
        val_metrics = evaluate(model, val_loader, device, loss_fn)
        history["train_mse"].append(epoch_mse / len(train_loader))
        history["val_mse"].append(val_metrics["mse"])
        history["val_mae"].append(val_metrics["mae"])

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:4d}/{args.epochs}  "
                  f"train_mse={history['train_mse'][-1]:.4f}  "
                  f"val_mse={val_metrics['mse']:.4f}  "
                  f"val_mae={val_metrics['mae']:.4f}")

        # Save best checkpoint
        if val_metrics["mse"] < best_val_mse:
            best_val_mse = val_metrics["mse"]
            ckpt_path = Path(args.output_dir) / "regressor_best.pt"
            torch.save({
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "val_mse": best_val_mse,
                "model_kwargs": model_kwargs,
                "dataset_mean": dataset.target_mean,
                "dataset_std": dataset.target_std,
                "log_target": True,
            }, ckpt_path)
            print(f"  → Saved best checkpoint (val_mse={best_val_mse:.4f})")

    # Save training history
    with open(Path(args.output_dir) / "regressor_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining complete. Best val MSE: {best_val_mse:.4f}")
    print(f"Checkpoint: {Path(args.output_dir) / 'regressor_best.pt'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/", help="Root data directory (with processed/)")
    parser.add_argument("--cif_dir", default="Polymer-CIF/")
    parser.add_argument("--csv", default="data.csv")
    parser.add_argument("--target_col", default="dielectric_constant")
    parser.add_argument("--output_dir", default="checkpoints/")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--noise_augment", action="store_true",
                        help="Train on noisy graphs (required for guidance)")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
