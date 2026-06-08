"""
train_conditional.py
====================
Train conditional DiGress for polymer generation.

This script wraps the original DiGress training loop with:
  - Conditioning injection (AdaLN or concat)
  - CFG dropout (for classifier-free guidance)
  - PolymerDataset as the data source

Integration with DiGress:
  The script expects the DiGress codebase to be at DIGRESS_DIR.
  It imports DiGress's model and diffusion modules, wraps the model
  with ConditionalWrapper, and patches the data loading to use
  PolymerDataset.

Usage:
    python scripts/train_conditional.py \
        --data_dir data/ \
        --digress_dir DiGress/ \
        --conditioning adaLN \
        --cfg_dropout 0.15 \
        --guidance_scale 5.0 \
        --epochs 500 \
        --output_dir checkpoints/
"""

import argparse
import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/")
    parser.add_argument("--cif_dir", default="Polymer-CIF/")
    parser.add_argument("--csv", default="data.csv")
    parser.add_argument("--target_col", default="dielectric_constant")
    parser.add_argument("--digress_dir", default="DiGress/",
                        help="Path to the original DiGress codebase")
    parser.add_argument("--conditioning", choices=["concat", "adaLN"], default="adaLN",
                        help="Conditioning strategy")
    parser.add_argument("--cfg_dropout", type=float, default=0.15,
                        help="Probability of null conditioning during training (for CFG)")
    parser.add_argument("--cond_emb_dim", type=int, default=128,
                        help="Dimension of conditioning embedding")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--output_dir", default="checkpoints/")
    parser.add_argument("--resume", default=None, help="Path to checkpoint to resume from")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load dataset
    # ------------------------------------------------------------------
    from polymer_dataset import PolymerDataset, make_dataloaders
    from torch_geometric.loader import DataLoader

    dataset = PolymerDataset(
        root=args.data_dir,
        cif_dir=args.cif_dir,
        csv_path=args.csv,
        target_col=args.target_col,
        log_target=True,
        normalize=True,
    )

    train_set, val_set, test_set = dataset.split_by_dielectric()
    train_loader = DataLoader(train_set, batch_size=args.batch_size,
                              shuffle=True, num_workers=2)
    val_loader = DataLoader(val_set, batch_size=args.batch_size,
                            shuffle=False, num_workers=2)

    print(f"Dataset: train={len(train_set)}, val={len(val_set)}, test={len(test_set)}")
    print(f"Node types: {dataset.num_node_types}")
    print(f"Edge types: {dataset.num_edge_types}")

    # ------------------------------------------------------------------
    # 2. Set up DiGress model
    # ------------------------------------------------------------------
    # Add DiGress to Python path
    digress_src = Path(args.digress_dir) / "src"
    if digress_src.exists():
        sys.path.insert(0, str(digress_src))
    else:
        sys.path.insert(0, str(args.digress_dir))

    import torch
    import torch.nn as nn
    from conditioning import ConditionalWrapper

    try:
        # Attempt to import DiGress model
        # Adjust these imports to match your DiGress codebase structure
        from digress.models.transformer_model import GraphTransformer as DiGressModel

        base_model = DiGressModel(
            n_layers=8,
            input_dims={
                "X": dataset.num_node_types,
                "E": dataset.num_edge_types,
                "y": 0,  # We handle y conditioning ourselves
            },
            hidden_mlp_dims={"X": 256, "E": 128, "y": 128, "pos_enc": 32},
            hidden_dims={"dx": 256, "de": 64, "dy": 0, "n_head": 8, "dim_ffX": 256,
                         "dim_ffE": 128, "dim_ffy": 0},
            output_dims={
                "X": dataset.num_node_types,
                "E": dataset.num_edge_types,
                "y": 0,
            },
            act_fn_in=nn.ReLU(),
            act_fn_out=nn.ReLU(),
        )
        print("[OK] Loaded DiGress GraphTransformer")

    except ImportError:
        # Fallback: use a placeholder model for testing
        print("[WARN] DiGress not found at the given path. Using placeholder model.")
        print(f"       Expected: {digress_src}")
        print("       Continuing with structure demonstration only.\n")

        class PlaceholderDigress(nn.Module):
            """
            Stand-in for the DiGress GraphTransformer.
            Replace this with the actual DiGress model import.
            """
            def __init__(self):
                super().__init__()
                self.lin = nn.Linear(10, 10)

            def forward(self, batch, t):
                N = batch.x.shape[0]
                E = batch.edge_index.shape[1]
                return {
                    "node_logits": torch.zeros(N, dataset.num_node_types),
                    "edge_logits": torch.zeros(E, dataset.num_edge_types),
                }

        base_model = PlaceholderDigress()

    # Wrap with conditioning
    model = ConditionalWrapper(
        base_model=base_model,
        y_dim=1,
        cond_emb_dim=args.cond_emb_dim,
        strategy=args.conditioning,
        cfg_dropout=args.cfg_dropout,
        node_feat_dim=dataset.node_feat_dim,
        hidden_dim=256,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    # ------------------------------------------------------------------
    # 3. Optimizer and scheduler
    # ------------------------------------------------------------------
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    # ------------------------------------------------------------------
    # 4. Loss function
    # ------------------------------------------------------------------
    # DiGress loss: cross-entropy on predicted node/edge types
    # Conditioning makes no change to the loss function —
    # we simply add y as input and train the same denoising objective.
    def compute_digress_loss(pred_dict, batch):
        """
        DiGress training loss: cross-entropy on G_0 predictions.

        In the full DiGress codebase, the loss is computed inside
        the diffusion module. Here we show the principle.

        pred_dict:  {'node_logits': [N, K], 'edge_logits': [E, J]}
        batch:      PyG Batch with clean node_type [N] and edge_type [E]
        """
        node_loss = torch.nn.functional.cross_entropy(
            pred_dict["node_logits"],
            batch.node_type.clamp(0, dataset.num_node_types - 1),
        )
        edge_loss = torch.nn.functional.cross_entropy(
            pred_dict["edge_logits"],
            batch.edge_type.clamp(0, dataset.num_edge_types - 1),
        )
        return node_loss + edge_loss

    # ------------------------------------------------------------------
    # 5. Training loop
    # ------------------------------------------------------------------
    import json

    best_val_loss = float("inf")
    history = {"train_loss": [], "val_loss": []}

    print(f"\nStarting training: {args.epochs} epochs, {len(train_loader)} batches/epoch")
    print(f"Conditioning: {args.conditioning}, CFG dropout: {args.cfg_dropout}")
    print("=" * 60)

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0

        for batch in train_loader:
            batch = batch.to(device)
            B = batch.num_graphs

            # Sample random timestep (DiGress training objective)
            t = torch.randint(0, 500, (B,), device=device)

            # NOTE: In full DiGress, you would:
            # 1. Apply forward noise to get G_t
            # 2. Pass G_t (not clean batch) to the model
            # 3. Compute cross-entropy against clean G_0 labels
            # Here we demonstrate the structure; integrate with DiGress's
            # diffusion.py for the actual noisy forward pass.

            # Forward with conditioning (CFG dropout is applied inside)
            pred = model(batch, t, y=batch.y)

            loss = compute_digress_loss(pred, batch)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()

        scheduler.step()
        avg_loss = epoch_loss / len(train_loader)
        history["train_loss"].append(avg_loss)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                B = batch.num_graphs
                t = torch.zeros(B, dtype=torch.long, device=device)
                pred = model(batch, t, y=batch.y)
                val_loss += compute_digress_loss(pred, batch).item()
        val_loss /= len(val_loader)
        history["val_loss"].append(val_loss)

        if epoch % 20 == 0 or epoch == 1:
            print(f"Epoch {epoch:4d}/{args.epochs}  "
                  f"train={avg_loss:.4f}  val={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "val_loss": best_val_loss,
                "conditioning": args.conditioning,
                "cfg_dropout": args.cfg_dropout,
                "cond_emb_dim": args.cond_emb_dim,
                "dataset_mean": dataset.target_mean,
                "dataset_std": dataset.target_std,
            }, Path(args.output_dir) / "conditional_digress_best.pt")

    with open(Path(args.output_dir) / "conditional_training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining done. Best val loss: {best_val_loss:.4f}")
    print(f"Next: run scripts/sample_conditioned.py to generate polymers")


if __name__ == "__main__":
    main()
