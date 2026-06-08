"""
sample_conditioned.py
=====================
Sample polymer graphs from conditional DiGress with guidance.

Supports:
  --guidance_type regressor   (regressor gradient guidance)
  --guidance_type cfg         (classifier-free guidance)

Usage:
    # Regressor guidance (low dielectric constant):
    python scripts/sample_conditioned.py \
        --digress_ckpt checkpoints/conditional_digress_best.pt \
        --regressor_ckpt checkpoints/regressor_best.pt \
        --guidance_type regressor \
        --guidance_scale 5.0 \
        --target_dielectric 2.5 \
        --n_samples 100 \
        --output_dir generated/

    # Classifier-free guidance:
    python scripts/sample_conditioned.py \
        --digress_ckpt checkpoints/conditional_digress_best.pt \
        --guidance_type cfg \
        --guidance_scale 5.0 \
        --target_dielectric 2.5 \
        --n_samples 100
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch
import numpy as np


def load_conditional_model(ckpt_path: str, digress_dir: str, device: str):
    """
    Load the conditional DiGress model from checkpoint.
    """
    sys.path.insert(0, str(Path(digress_dir) / "src"))
    sys.path.insert(0, digress_dir)

    from conditioning import ConditionalWrapper

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    # Rebuild base DiGress model (adjust imports for your DiGress version)
    try:
        from digress.models.transformer_model import GraphTransformer
        # TODO: load model config from ckpt or separate config file
        base_model = GraphTransformer(...)
    except ImportError:
        import torch.nn as nn

        class _Placeholder(nn.Module):
            def forward(self, batch, t):
                N = batch.x.shape[0]
                E = batch.edge_index.shape[1]
                return {
                    "node_logits": torch.randn(N, 16),
                    "edge_logits": torch.randn(E, 6),
                }
        base_model = _Placeholder()

    model = ConditionalWrapper(
        base_model=base_model,
        y_dim=1,
        cond_emb_dim=ckpt.get("cond_emb_dim", 128),
        strategy=ckpt.get("conditioning", "adaLN"),
        cfg_dropout=0.0,  # no dropout at inference
    )
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device)
    model.eval()

    return model, ckpt


def sample_with_regressor_guidance(
    model,
    regressor_ckpt: str,
    target_dielectric: float,
    n_samples: int,
    n_nodes: int,
    device: str,
    guidance_scale: float,
    guidance_schedule: str,
    T: int = 500,
    dataset_meta: dict = None,
):
    """
    Generate polymer graphs using regressor gradient guidance.

    Detailed sampling loop:
      For t = T-1, T-2, ..., 0:
        1. Run denoising model → predicted G̃_0 logits
        2. Compute guidance gradient from regressor
        3. Update logits with gradient
        4. Sample G_{t-1} from posterior q(G_{t-1} | G_t, guided G̃_0)
    """
    from guidance import make_regressor_guidance, GuidedSampler

    meta = dataset_meta or {}

    guidance = make_regressor_guidance(
        regressor_path=regressor_ckpt,
        target_dielectric=target_dielectric,
        dataset_mean=meta.get("mean", 0.0),
        dataset_std=meta.get("std", 1.0),
        log_target=meta.get("log_target", True),
        guidance_scale=guidance_scale,
        guidance_schedule=guidance_schedule,
        device=device,
    )

    sampler = GuidedSampler(guidance=guidance, T=T)

    print(f"\nGenerating {n_samples} polymers with regressor guidance")
    print(f"  Target ε   : {target_dielectric}")
    print(f"  w_max      : {guidance_scale}")
    print(f"  Schedule   : {guidance_schedule}")
    print(f"  Nodes/graph: {n_nodes}")
    print()

    generated = []

    # ----------------------------------------------------------------
    # DiGress reverse diffusion loop (pseudocode — adapt to your setup)
    # ----------------------------------------------------------------
    # from digress.diffusion.discrete_diffusion import DiscreteDiffusion
    # diffusion = DiscreteDiffusion(T=T, ...)
    # G_T = diffusion.sample_prior(n_samples, n_nodes)  # pure noise
    #
    # for t_int in reversed(range(T)):
    #     t_tensor = torch.full((n_samples,), t_int, dtype=torch.long, device=device)
    #
    #     # Denoising model predicts clean G_0
    #     with torch.no_grad():
    #         pred = model(G_T, t_tensor, y=target_y)
    #     node_logits = pred["node_logits"]
    #     edge_logits = pred["edge_logits"]
    #
    #     # Apply regressor guidance (adds gradient to logits)
    #     node_logits, edge_logits = sampler.guide(
    #         node_logits, edge_logits, G_T, t_int, T
    #     )
    #
    #     # Sample G_{t-1} from posterior using guided predicted G_0
    #     G_T = diffusion.posterior_sample(node_logits, edge_logits, G_T, t_int)
    #
    # generated.append(G_T)
    # ----------------------------------------------------------------

    print("[NOTE] Insert DiGress reverse loop here (see pseudocode in script)")
    print("       Using sampler.guide() to inject guidance at each step.\n")

    # Placeholder: generate random graphs for testing
    from torch_geometric.data import Data
    for _ in range(n_samples):
        N = n_nodes
        E = N * 2
        generated.append(Data(
            node_type=torch.randint(0, 16, (N,)),
            edge_index=torch.randint(0, N, (2, E)),
            edge_type=torch.randint(0, 6, (E,)),
            num_nodes=N,
        ))

    return generated


def sample_with_cfg(
    model,
    target_dielectric: float,
    n_samples: int,
    n_nodes: int,
    device: str,
    guidance_scale: float,
    guidance_schedule: str,
    T: int = 500,
    dataset_meta: dict = None,
):
    """
    Generate polymer graphs using classifier-free guidance.
    """
    from guidance import CFGuidance, GuidedSampler

    meta = dataset_meta or {}

    # Normalize the target
    y_raw = float(np.log(target_dielectric + 1e-8)) if meta.get("log_target", True) \
            else target_dielectric
    y_norm = (y_raw - meta.get("mean", 0.0)) / max(meta.get("std", 1.0), 1e-8)
    y_target = torch.tensor([[y_norm]], dtype=torch.float32, device=device)

    guidance = CFGuidance(
        conditional_model=model,
        target_y=y_target,
        guidance_scale=guidance_scale,
        guidance_schedule=guidance_schedule,
    )
    sampler = GuidedSampler(guidance=guidance, T=T)

    print(f"\nGenerating {n_samples} polymers with CFG")
    print(f"  Target ε (normalized): {y_norm:.4f}")
    print(f"  w_max                : {guidance_scale}")
    print()

    # Same loop structure as regressor guidance — insert DiGress reverse loop here
    from torch_geometric.data import Data
    generated = []
    for _ in range(n_samples):
        N = n_nodes
        E = N * 2
        generated.append(Data(
            node_type=torch.randint(0, 16, (N,)),
            edge_index=torch.randint(0, N, (2, E)),
            edge_type=torch.randint(0, 6, (E,)),
            num_nodes=N,
        ))
    return generated


def save_generated_graphs(graphs, output_dir: str, prefix: str = "polymer"):
    """Save generated graphs as individual .pt files."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    for i, g in enumerate(graphs):
        path = out / f"{prefix}_{i:04d}.pt"
        torch.save(g, path)

    print(f"Saved {len(graphs)} graphs to {output_dir}/")


def evaluate_generated(graphs, regressor, dataset_meta, device):
    """
    Run the regressor on generated graphs to estimate their dielectric constants.
    This is a quick sanity check — not a ground truth prediction.
    """
    import numpy as np
    from torch_geometric.data import Batch

    preds = []
    regressor.eval()

    for g in graphs:
        # Add dummy continuous features if missing
        if not hasattr(g, "x") or g.x is None:
            g.x = torch.zeros(g.num_nodes, 10)
        if not hasattr(g, "edge_attr") or g.edge_attr is None:
            g.edge_attr = torch.ones(g.edge_index.shape[1], 1)

    batch = Batch.from_data_list(graphs).to(device)
    t = torch.zeros(batch.num_graphs, dtype=torch.long, device=device)

    with torch.no_grad():
        pred_norm = regressor.predict_from_batch(batch, t=t).cpu().numpy()

    meta = dataset_meta or {}
    mean = meta.get("mean", 0.0)
    std = meta.get("std", 1.0)
    log_t = meta.get("log_target", True)

    pred_raw = pred_norm * std + mean
    if log_t:
        pred_eps = np.exp(pred_raw) - 1e-8
    else:
        pred_eps = pred_raw

    print(f"\nPredicted ε distribution (from regressor):")
    print(f"  Mean  : {pred_eps.mean():.3f}")
    print(f"  Std   : {pred_eps.std():.3f}")
    print(f"  Min   : {pred_eps.min():.3f}")
    print(f"  Max   : {pred_eps.max():.3f}")

    return pred_eps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--digress_ckpt", required=True)
    parser.add_argument("--digress_dir", default="DiGress/")
    parser.add_argument("--regressor_ckpt", default=None,
                        help="Required if guidance_type=regressor")
    parser.add_argument("--guidance_type", choices=["regressor", "cfg"],
                        default="regressor")
    parser.add_argument("--guidance_scale", type=float, default=5.0)
    parser.add_argument("--guidance_schedule",
                        choices=["constant", "linear", "cosine", "step"],
                        default="linear")
    parser.add_argument("--target_dielectric", type=float, default=2.5,
                        help="Target dielectric constant (raw physical units)")
    parser.add_argument("--n_samples", type=int, default=100)
    parser.add_argument("--n_nodes", type=int, default=20,
                        help="Number of atoms per generated polymer (approx)")
    parser.add_argument("--T", type=int, default=500,
                        help="Number of diffusion steps")
    parser.add_argument("--output_dir", default="generated/")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print(f"Device: {device}")

    # Load model
    model, ckpt = load_conditional_model(args.digress_ckpt, args.digress_dir, device)
    dataset_meta = {
        "mean": ckpt.get("dataset_mean", 0.0),
        "std": ckpt.get("dataset_std", 1.0),
        "log_target": True,
    }

    # Generate
    if args.guidance_type == "regressor":
        if args.regressor_ckpt is None:
            raise ValueError("--regressor_ckpt required for regressor guidance")
        graphs = sample_with_regressor_guidance(
            model=model,
            regressor_ckpt=args.regressor_ckpt,
            target_dielectric=args.target_dielectric,
            n_samples=args.n_samples,
            n_nodes=args.n_nodes,
            device=device,
            guidance_scale=args.guidance_scale,
            guidance_schedule=args.guidance_schedule,
            T=args.T,
            dataset_meta=dataset_meta,
        )
    else:
        graphs = sample_with_cfg(
            model=model,
            target_dielectric=args.target_dielectric,
            n_samples=args.n_samples,
            n_nodes=args.n_nodes,
            device=device,
            guidance_scale=args.guidance_scale,
            guidance_schedule=args.guidance_schedule,
            T=args.T,
            dataset_meta=dataset_meta,
        )

    # Save
    save_generated_graphs(graphs, args.output_dir,
                          prefix=f"eps{args.target_dielectric:.1f}")

    # Quick evaluation
    if args.regressor_ckpt:
        from property_predictor import build_regressor
        ckpt_r = torch.load(args.regressor_ckpt, map_location=device, weights_only=False)
        regressor = build_regressor(**ckpt_r.get("model_kwargs", {})).to(device)
        regressor.load_state_dict(ckpt_r["state_dict"])
        evaluate_generated(graphs, regressor, dataset_meta, device)


if __name__ == "__main__":
    main()
