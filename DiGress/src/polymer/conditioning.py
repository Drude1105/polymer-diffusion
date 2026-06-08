"""
conditioning.py
===============
Conditioning injection wrappers for DiGress.

Two strategies (both implemented):

  1. FEATURE CONCAT (simple)
     Embed y into a vector c, expand to [N, d_cond],
     concatenate to node features before the transformer.
     Adjust input projection widths to match.

  2. ADAPTIVE LAYER NORM (AdaLN, recommended)
     Embed y into scale + shift parameters.
     Applied inside each transformer layer's LayerNorm:
       h = LayerNorm(h) * (1 + scale) + shift
     This is the approach used in DiT (Diffusion Transformers)
     and gives stronger conditioning without feature dimension bloat.

  3. CLASSIFIER-FREE GUIDANCE SUPPORT
     Replaces y with a learned null embedding during training (p_drop chance).
     At sampling time, interpolate conditional vs. unconditional logits.

Usage:
    # Wrap the DiGress transformer model
    from conditioning import ConditionalDiGressWrapper
    cond_model = ConditionalDiGressWrapper(digress_model, strategy='adaLN', y_dim=1)

    # In training loop:
    loss = cond_model(noisy_graph, t, y=batch.y)

    # At sampling with CFG:
    from conditioning import cfg_logits
    guided = cfg_logits(model, noisy_graph, t, y_target, guidance_scale=5.0)
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


# ---------------------------------------------------------------------------
# Property encoder: scalar → embedding vector
# ---------------------------------------------------------------------------

class PropertyEncoder(nn.Module):
    """
    Encodes a scalar (or vector) property y into a conditioning embedding c.

    For a single property (dielectric constant):
        y shape: [B, 1] or [B]

    For multiple properties (dielectric + bandgap):
        y shape: [B, 2]

    Output: c of shape [B, emb_dim]
    """

    def __init__(self, y_dim: int = 1, emb_dim: int = 128, num_layers: int = 2):
        super().__init__()
        layers = [nn.Linear(y_dim, emb_dim), nn.SiLU()]
        for _ in range(num_layers - 1):
            layers += [nn.Linear(emb_dim, emb_dim), nn.SiLU()]
        self.net = nn.Sequential(*layers)

    def forward(self, y: Tensor) -> Tensor:
        """
        Args:
            y: FloatTensor [B] or [B, y_dim]
        Returns:
            c: FloatTensor [B, emb_dim]
        """
        if y.dim() == 1:
            y = y.unsqueeze(-1)  # [B, 1]
        return self.net(y)  # [B, emb_dim]


# ---------------------------------------------------------------------------
# AdaLN (Adaptive Layer Norm) conditioning block
# ---------------------------------------------------------------------------

class AdaLNLayer(nn.Module):
    """
    Wraps a standard LayerNorm with condition-dependent scale and shift.

    Given condition c ∈ R^{B, emb_dim}:
        scale, shift = Linear(c).chunk(2)  → each [B, hidden_dim]
        h_normed = LayerNorm(h) * (1 + scale[node]) + shift[node]

    To use, replace existing LayerNorm calls in DiGress transformer with this.
    """

    def __init__(self, hidden_dim: int, cond_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        # Projects condition → 2 * hidden_dim (scale and shift)
        self.ada_proj = nn.Linear(cond_dim, 2 * hidden_dim, bias=True)
        # Initialize to zero so initial behavior = standard LayerNorm
        nn.init.zeros_(self.ada_proj.weight)
        nn.init.zeros_(self.ada_proj.bias)

    def forward(self, h: Tensor, c_node: Tensor) -> Tensor:
        """
        Args:
            h:      FloatTensor [N, hidden_dim] — node (or edge) features
            c_node: FloatTensor [N, cond_dim]   — condition broadcast to each node
        Returns:
            FloatTensor [N, hidden_dim]
        """
        scale, shift = self.ada_proj(c_node).chunk(2, dim=-1)
        return self.norm(h) * (1.0 + scale) + shift


# ---------------------------------------------------------------------------
# Null condition embedding (for CFG)
# ---------------------------------------------------------------------------

class NullConditionEmbedding(nn.Module):
    """
    Learnable embedding used as the null condition for classifier-free guidance.
    Replaces the actual y during training with probability cfg_dropout.
    """

    def __init__(self, emb_dim: int):
        super().__init__()
        self.null_emb = nn.Parameter(torch.randn(1, emb_dim) * 0.02)

    def forward(self, batch_size: int) -> Tensor:
        """Returns the null embedding replicated for the batch."""
        return self.null_emb.expand(batch_size, -1)


# ---------------------------------------------------------------------------
# Main conditioning wrapper for DiGress
# ---------------------------------------------------------------------------

class ConditionalWrapper(nn.Module):
    """
    Wraps a DiGress denoising network to add property conditioning.

    This is designed to be minimally invasive: it handles conditioning
    injection at the input level (feature concat or AdaLN hooks) while
    the core DiGress transformer remains unchanged.

    Args:
        base_model:      The original DiGress denoising network
        y_dim:           Dimension of the conditioning property vector
        cond_emb_dim:    Dimension of the condition embedding c
        strategy:        'concat' or 'adaLN'
        cfg_dropout:     Probability of replacing y with null during training
                         (0 = no CFG, 0.15 = 15% null = standard CFG)
        node_feat_dim:   Original node feature dimension in base_model
        hidden_dim:      Hidden dimension of base_model transformer

    Forward:
        out = wrapper(batch, t, y, use_cfg=False)

        If use_cfg=True during *sampling*, the forward runs both conditioned
        and unconditioned and returns guided logits.
    """

    def __init__(
        self,
        base_model: nn.Module,
        y_dim: int = 1,
        cond_emb_dim: int = 128,
        strategy: str = "adaLN",   # 'concat' or 'adaLN'
        cfg_dropout: float = 0.15,
        node_feat_dim: int = 10,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.base_model = base_model
        self.strategy = strategy
        self.cfg_dropout = cfg_dropout
        self.cond_emb_dim = cond_emb_dim

        # Property encoder: y → c
        self.encoder = PropertyEncoder(y_dim=y_dim, emb_dim=cond_emb_dim)

        # Null embedding for CFG
        self.null_cond = NullConditionEmbedding(cond_emb_dim)

        if strategy == "concat":
            # When using concat, the base model's first layer must accept
            # node_feat_dim + cond_emb_dim features.
            # We handle this with an input projection layer.
            self.input_proj = nn.Linear(node_feat_dim + cond_emb_dim, node_feat_dim)

        elif strategy == "adaLN":
            # We use a single AdaLN applied BEFORE the first transformer layer.
            # For a more thorough integration, apply one per layer inside the
            # DiGress transformer (requires editing transformer_model.py).
            self.adaLN = AdaLNLayer(hidden_dim=node_feat_dim, cond_dim=cond_emb_dim)

        else:
            raise ValueError(f"Unknown conditioning strategy: {strategy!r}. "
                             f"Choose 'concat' or 'adaLN'.")

    def get_condition_embedding(
        self,
        y: Optional[Tensor],
        batch_size: int,
        force_null: bool = False,
    ) -> Tensor:
        """
        Compute condition embedding c from y.

        During training: randomly replace with null embedding (cfg_dropout).
        During sampling with force_null=True: always use null (for CFG baseline).
        """
        if y is None or force_null:
            return self.null_cond(batch_size)

        c = self.encoder(y)  # [B, cond_emb_dim]

        if self.training and self.cfg_dropout > 0:
            # Randomly null out conditioning
            null_mask = (torch.rand(batch_size, device=y.device) < self.cfg_dropout)
            null_emb = self.null_cond(batch_size)
            c = torch.where(null_mask.unsqueeze(1), null_emb, c)

        return c

    def inject_condition(
        self,
        x: Tensor,           # [N, feat_dim]
        c: Tensor,           # [B, cond_emb_dim]
        batch: Tensor,       # [N] — graph membership
    ) -> Tensor:
        """
        Inject condition into node features using the chosen strategy.

        Args:
            x:     Node feature matrix [N, feat_dim]
            c:     Condition embedding [B, cond_emb_dim]
            batch: Node-to-graph assignment [N]

        Returns:
            Modified node features [N, out_feat_dim]
        """
        # Broadcast condition from graph-level to node-level
        c_node = c[batch]  # [N, cond_emb_dim]

        if self.strategy == "concat":
            # Concat then project back to original dimension
            x_aug = torch.cat([x, c_node], dim=-1)  # [N, feat_dim + cond_emb_dim]
            return self.input_proj(x_aug)             # [N, feat_dim]

        elif self.strategy == "adaLN":
            return self.adaLN(x, c_node)

    def forward(
        self,
        batch,              # PyG Batch object with noisy graph
        t: Tensor,          # [B] — timestep
        y: Optional[Tensor] = None,   # [B] or [B, y_dim] — property target
        guidance_scale: float = 1.0,  # for CFG at sampling time (>1 = conditional)
        return_both: bool = False,    # return (cond_out, uncond_out) for CFG
    ):
        """
        Forward pass with conditioning.

        Training:
            out = wrapper(batch, t, y=batch.y)

        CFG Sampling (guidance_scale > 1):
            # Option A: let wrapper handle CFG internally
            guided_logits = wrapper(batch, t, y=y_target, guidance_scale=5.0)

            # Option B: get both for custom interpolation
            cond, uncond = wrapper(batch, t, y=y_target, return_both=True)
            guided = uncond + 5.0 * (cond - uncond)
        """
        B = t.shape[0]

        # --- Inject conditioning into node features ---
        c = self.get_condition_embedding(y, B)
        x_conditioned = self.inject_condition(batch.x, c, batch.batch)

        # Temporarily swap node features
        original_x = batch.x
        batch.x = x_conditioned

        # Run the base DiGress model
        out_cond = self.base_model(batch, t)

        # Restore original features
        batch.x = original_x

        if return_both or (not self.training and guidance_scale != 1.0):
            # Run unconditional forward (null condition)
            c_null = self.get_condition_embedding(None, B, force_null=True)
            x_uncond = self.inject_condition(batch.x, c_null, batch.batch)
            batch.x = x_uncond
            out_uncond = self.base_model(batch, t)
            batch.x = original_x

            if return_both:
                return out_cond, out_uncond

            # Apply CFG: interpolate logits
            return self._apply_cfg(out_cond, out_uncond, guidance_scale)

        return out_cond

    def _apply_cfg(self, out_cond, out_uncond, guidance_scale: float):
        """
        Apply classifier-free guidance interpolation to model outputs.

        DiGress returns a dict or tuple of logits (node logits, edge logits).
        We handle both cases.

        Guidance formula:
            logits_guided = logits_uncond + w * (logits_cond - logits_uncond)
        where w = guidance_scale.
        """
        if isinstance(out_cond, dict):
            guided = {}
            for key in out_cond:
                if isinstance(out_cond[key], Tensor) and out_cond[key].is_floating_point():
                    guided[key] = (
                        out_uncond[key]
                        + guidance_scale * (out_cond[key] - out_uncond[key])
                    )
                else:
                    guided[key] = out_cond[key]
            return guided

        elif isinstance(out_cond, (tuple, list)):
            guided = []
            for x_c, x_u in zip(out_cond, out_uncond):
                if isinstance(x_c, Tensor) and x_c.is_floating_point():
                    guided.append(x_u + guidance_scale * (x_c - x_u))
                else:
                    guided.append(x_c)
            return type(out_cond)(guided)

        elif isinstance(out_cond, Tensor):
            return out_uncond + guidance_scale * (out_cond - out_uncond)

        else:
            raise TypeError(f"Unexpected model output type: {type(out_cond)}")


# ---------------------------------------------------------------------------
# Standalone CFG utility (for use without the wrapper)
# ---------------------------------------------------------------------------

def apply_cfg_guidance(
    node_logits_cond: Tensor,
    node_logits_uncond: Tensor,
    edge_logits_cond: Tensor,
    edge_logits_uncond: Tensor,
    guidance_scale: float,
) -> tuple[Tensor, Tensor]:
    """
    Apply classifier-free guidance to separate node/edge logit tensors.

    Args:
        node_logits_cond:   [N, num_node_types] — from conditional forward
        node_logits_uncond: [N, num_node_types] — from unconditional forward
        edge_logits_cond:   [E, num_edge_types]
        edge_logits_uncond: [E, num_edge_types]
        guidance_scale:     w ≥ 1.0; higher = stronger conditioning

    Returns:
        (guided_node_logits, guided_edge_logits)
    """
    guided_node = node_logits_uncond + guidance_scale * (
        node_logits_cond - node_logits_uncond
    )
    guided_edge = edge_logits_uncond + guidance_scale * (
        edge_logits_cond - edge_logits_uncond
    )
    return guided_node, guided_edge


# ---------------------------------------------------------------------------
# Conditioning config dataclass (used by training scripts)
# ---------------------------------------------------------------------------

from dataclasses import dataclass, field


@dataclass
class ConditioningConfig:
    """Configuration for the conditioning injection."""

    strategy: str = "adaLN"         # 'concat' or 'adaLN'
    y_dim: int = 1                   # 1 for single property, 2 for multi-objective
    cond_emb_dim: int = 128          # dimension of condition embedding
    cfg_dropout: float = 0.15        # null-conditioning dropout rate during training
    guidance_scale: float = 5.0      # w for CFG or regressor guidance at sampling
    guidance_schedule: str = "linear"  # how guidance_scale varies over timesteps
                                       # 'constant', 'linear' (ramp from 0 to w_max),
                                       # or 'cosine'

    def get_guidance_scale(self, t: int, T: int) -> float:
        """Return guidance scale at timestep t (decreasing toward t=T = full noise)."""
        if self.guidance_schedule == "constant":
            return self.guidance_scale
        elif self.guidance_schedule == "linear":
            # Scale = 0 at t=T (pure noise), w_max at t=0 (clean)
            return self.guidance_scale * (1.0 - t / T)
        elif self.guidance_schedule == "cosine":
            import math
            alpha = 0.5 * (1.0 + math.cos(math.pi * t / T))
            return self.guidance_scale * alpha
        else:
            raise ValueError(f"Unknown guidance schedule: {self.guidance_schedule}")


if __name__ == "__main__":
    # Smoke test
    import torch

    # Mock base model (returns a dict of logits)
    class FakeDigress(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(10, 10)

        def forward(self, batch, t):
            N = batch.x.shape[0]
            E = batch.edge_index.shape[1]
            return {
                "node_logits": torch.randn(N, 16),
                "edge_logits": torch.randn(E, 6),
            }

    from torch_geometric.data import Data, Batch

    def make_batch(n=4):
        graphs = []
        for _ in range(n):
            N, E = 8, 12
            graphs.append(Data(
                x=torch.randn(N, 10),
                edge_index=torch.randint(0, N, (2, E)),
                edge_attr=torch.rand(E, 1),
                y=torch.tensor([3.5]),
                num_nodes=N,
            ))
        return Batch.from_data_list(graphs)

    base = FakeDigress()
    wrapper = ConditionalWrapper(base, y_dim=1, cond_emb_dim=32,
                                 strategy="concat", cfg_dropout=0.15,
                                 node_feat_dim=10)

    batch = make_batch()
    t = torch.zeros(4, dtype=torch.long)
    y = batch.y.view(4)

    # Training forward
    wrapper.train()
    out = wrapper(batch, t, y=y)
    print(f"[concat, train] node_logits shape: {out['node_logits'].shape}")

    # AdaLN variant
    wrapper_adaLN = ConditionalWrapper(base, y_dim=1, cond_emb_dim=32,
                                       strategy="adaLN", cfg_dropout=0.15,
                                       node_feat_dim=10)
    wrapper_adaLN.train()
    out2 = wrapper_adaLN(batch, t, y=y)
    print(f"[adaLN, train] node_logits shape: {out2['node_logits'].shape}")

    # CFG sampling
    wrapper_adaLN.eval()
    out_guided = wrapper_adaLN(batch, t, y=y, guidance_scale=5.0)
    print(f"[adaLN, CFG w=5] node_logits shape: {out_guided['node_logits'].shape}")
    print("All conditioning tests passed.")
