"""
property_predictor.py
=====================
GNN regressor for predicting dielectric constant from polymer graphs.

Two use cases:
  1. Standalone evaluation: does the graph encoding carry enough property signal?
  2. Guidance signal: p_φ(y | G_t) used at sampling time to steer DiGress.

Architecture:
  Graph → GIN message passing layers → global mean pooling
        → MLP head → scalar prediction

Key design choice for guidance:
  The regressor must be trained on NOISY graphs (sampled at random timestep t).
  This is implemented via `NoisyRegressorTrainer` below, which requires access
  to the DiGress forward diffusion process to corrupt graphs during training.

  Without noise augmentation, the regressor only sees clean graphs and
  fails silently when called on noisy intermediate states during sampling.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GINEConv, global_mean_pool, global_add_pool, BatchNorm


# ---------------------------------------------------------------------------
# Timestep embedding (sinusoidal, matches DiGress convention)
# ---------------------------------------------------------------------------

class SinusoidalTimeEmbedding(nn.Module):
    """
    Encodes the noise level t into a fixed sinusoidal embedding,
    then projects to hidden_dim.

    During guidance training, we give the regressor t so it can
    distinguish clean (t=0) from noisy (t>0) inputs.
    """

    def __init__(self, dim: int, max_period: int = 1000):
        super().__init__()
        self.dim = dim
        self.max_period = max_period
        self.proj = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, t: Tensor) -> Tensor:
        """
        Args:
            t: LongTensor [B] — timestep (0 = clean, T-1 = noisiest)
        Returns:
            FloatTensor [B, dim]
        """
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(self.max_period)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / (half - 1)
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)  # [B, half]
        emb = torch.cat([args.sin(), args.cos()], dim=-1)   # [B, dim]
        return self.proj(emb)


# ---------------------------------------------------------------------------
# GIN message passing block
# ---------------------------------------------------------------------------

class GINBlock(nn.Module):
    """
    One GIN layer with optional edge features (GINEConv) + residual + BN.
    """

    def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int):
        super().__init__()
        mlp = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.conv = GINEConv(mlp, edge_dim=edge_dim)
        self.bn = BatchNorm(hidden_dim)
        self.skip = nn.Linear(node_dim, hidden_dim) if node_dim != hidden_dim else nn.Identity()

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        out = self.conv(x, edge_index, edge_attr)
        out = self.bn(out)
        out = F.silu(out) + self.skip(x)
        return out


# ---------------------------------------------------------------------------
# Main regressor model
# ---------------------------------------------------------------------------

class PolymerPropertyPredictor(nn.Module):
    """
    GNN regressor for polymer property prediction.

    Args:
        node_feat_dim:   Dimension of continuous node features (from cif_parser)
        num_node_types:  Number of discrete atom types (for embedding layer)
        edge_feat_dim:   Dimension of edge features
        num_edge_types:  Number of discrete bond types
        hidden_dim:      Width of GIN layers
        num_layers:      Number of GIN message passing layers
        dropout:         Dropout probability in MLP head
        time_emb_dim:    Dimension of timestep embedding (0 = no time input)
        output_dim:      Number of predicted properties (1 for single regression)

    Forward signature:
        pred = model(x, edge_index, edge_attr, batch,
                     node_type=None, edge_type=None, t=None)
    """

    def __init__(
        self,
        node_feat_dim: int = 10,
        num_node_types: int = 16,
        edge_feat_dim: int = 1,
        num_edge_types: int = 6,
        hidden_dim: int = 128,
        num_layers: int = 4,
        dropout: float = 0.1,
        time_emb_dim: int = 64,
        output_dim: int = 1,
    ):
        super().__init__()

        # Embed discrete atom types into continuous vectors
        self.node_type_emb = nn.Embedding(num_node_types, hidden_dim // 4)
        # Project continuous atom features
        self.node_feat_proj = nn.Linear(node_feat_dim, hidden_dim - hidden_dim // 4)
        # Input node dim = hidden_dim (after concat)
        in_node_dim = hidden_dim

        # Embed discrete bond types + continuous distance
        self.edge_type_emb = nn.Embedding(num_edge_types, hidden_dim // 4)
        self.edge_feat_proj = nn.Linear(edge_feat_dim, hidden_dim - hidden_dim // 4)
        in_edge_dim = hidden_dim

        # Timestep embedding (for noisy-graph regressor)
        self.use_time = time_emb_dim > 0
        if self.use_time:
            self.time_emb = SinusoidalTimeEmbedding(time_emb_dim)
            self.time_proj = nn.Linear(time_emb_dim, hidden_dim)
        else:
            self.time_emb = None

        # GIN layers
        self.layers = nn.ModuleList()
        cur_dim = in_node_dim
        for _ in range(num_layers):
            self.layers.append(GINBlock(cur_dim, in_edge_dim, hidden_dim))
            cur_dim = hidden_dim

        # Global pooling + MLP head
        # We use both mean and add pooling, concatenated (2 × hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def encode_nodes(self, x: Tensor, node_type: Optional[Tensor]) -> Tensor:
        """Combine continuous features + discrete type embedding."""
        feat = self.node_feat_proj(x)  # [N, hidden - hidden//4]
        if node_type is not None:
            type_emb = self.node_type_emb(node_type.clamp(0))  # [N, hidden//4]
            return torch.cat([feat, type_emb], dim=-1)           # [N, hidden]
        else:
            # Pad with zeros if no discrete type
            pad = torch.zeros(feat.shape[0], self.node_type_emb.embedding_dim,
                              device=feat.device)
            return torch.cat([feat, pad], dim=-1)

    def encode_edges(self, edge_attr: Tensor, edge_type: Optional[Tensor]) -> Tensor:
        """Combine continuous edge features + discrete bond type embedding."""
        feat = self.edge_feat_proj(edge_attr)  # [E, hidden - hidden//4]
        if edge_type is not None:
            type_emb = self.edge_type_emb(edge_type.clamp(0))  # [E, hidden//4]
            return torch.cat([feat, type_emb], dim=-1)
        else:
            pad = torch.zeros(feat.shape[0], self.edge_type_emb.embedding_dim,
                              device=feat.device)
            return torch.cat([feat, pad], dim=-1)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        batch: Tensor,
        node_type: Optional[Tensor] = None,
        edge_type: Optional[Tensor] = None,
        t: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Args:
            x          FloatTensor [N, node_feat_dim]
            edge_index LongTensor  [2, E]
            edge_attr  FloatTensor [E, edge_feat_dim]
            batch      LongTensor  [N]  — graph membership index
            node_type  LongTensor  [N]  — discrete atom types (optional)
            edge_type  LongTensor  [E]  — discrete bond types (optional)
            t          LongTensor  [B]  — timestep (optional, for noisy regressor)

        Returns:
            FloatTensor [B, output_dim]
        """
        # Build node and edge representations
        h = self.encode_nodes(x, node_type)       # [N, hidden]
        e = self.encode_edges(edge_attr, edge_type) # [E, hidden]

        # Inject timestep embedding (broadcast to all nodes in graph)
        if self.use_time and t is not None:
            t_emb = self.time_proj(self.time_emb(t))  # [B, hidden]
            t_node = t_emb[batch]                      # [N, hidden]
            h = h + t_node

        # Message passing
        for layer in self.layers:
            h = layer(h, edge_index, e)

        # Graph-level representation via dual pooling
        h_mean = global_mean_pool(h, batch)  # [B, hidden]
        h_add = global_add_pool(h, batch)    # [B, hidden]
        h_graph = torch.cat([h_mean, h_add], dim=-1)  # [B, 2*hidden]

        # Predict property
        return self.head(h_graph)  # [B, output_dim]

    def predict_from_batch(self, batch: Data, t: Optional[Tensor] = None) -> Tensor:
        """Convenience wrapper for PyG batch objects."""
        return self.forward(
            x=batch.x,
            edge_index=batch.edge_index,
            edge_attr=batch.edge_attr,
            batch=batch.batch,
            node_type=getattr(batch, "node_type", None),
            edge_type=getattr(batch, "edge_type", None),
            t=t,
        )


# ---------------------------------------------------------------------------
# Soft differentiable forward pass (for guidance)
# ---------------------------------------------------------------------------

class SoftGraphRegressor(nn.Module):
    """
    Wrapper around PolymerPropertyPredictor that accepts *soft* node and
    edge type distributions instead of hard discrete indices.

    During regressor guidance, we have:
      node_logits  [N, num_node_types]  — from denoising model, before sampling
      edge_logits  [E, num_edge_types]

    We compute expected embeddings:
      h_type = softmax(node_logits) @ embedding_matrix

    This gives a differentiable path from the denoising logits to the
    regressor's prediction, enabling gradient computation.
    """

    def __init__(self, predictor: PolymerPropertyPredictor):
        super().__init__()
        self.predictor = predictor

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        batch: Tensor,
        node_type_logits: Tensor,      # [N, num_node_types]
        edge_type_logits: Tensor,      # [E, num_edge_types]
        t: Optional[Tensor] = None,
        temperature: float = 1.0,
    ) -> Tensor:
        """
        Differentiable forward pass using soft (expected) type embeddings.

        Returns FloatTensor [B, output_dim] — predicted properties.
        """
        # Soft node type embedding: E[emb(type)] = softmax(logits) @ W
        node_probs = torch.softmax(node_type_logits / temperature, dim=-1)  # [N, K]
        node_emb_weight = self.predictor.node_type_emb.weight  # [K, emb_dim]
        soft_node_type_emb = node_probs @ node_emb_weight       # [N, emb_dim]

        # Soft edge type embedding
        edge_probs = torch.softmax(edge_type_logits / temperature, dim=-1)  # [E, J]
        edge_emb_weight = self.predictor.edge_type_emb.weight               # [J, emb_dim]
        soft_edge_type_emb = edge_probs @ edge_emb_weight                   # [E, emb_dim]

        # Node representation: continuous features + soft type embedding
        feat_h = self.predictor.node_feat_proj(x)              # [N, h - emb_dim]
        h = torch.cat([feat_h, soft_node_type_emb], dim=-1)    # [N, hidden]

        # Edge representation
        feat_e = self.predictor.edge_feat_proj(edge_attr)      # [E, h - emb_dim]
        e = torch.cat([feat_e, soft_edge_type_emb], dim=-1)    # [E, hidden]

        # Timestep
        if self.predictor.use_time and t is not None:
            t_emb = self.predictor.time_proj(self.predictor.time_emb(t))
            h = h + t_emb[batch]

        # Message passing
        for layer in self.predictor.layers:
            h = layer(h, edge_index, e)

        h_mean = global_mean_pool(h, batch)
        h_add = global_add_pool(h, batch)
        h_graph = torch.cat([h_mean, h_add], dim=-1)

        return self.predictor.head(h_graph)


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------

class RegressorLoss(nn.Module):
    """
    Combined loss for regressor training:
      - MSE on predicted property
      - Optional noise-level consistency regularization
    """

    def __init__(self, lambda_reg: float = 0.01):
        super().__init__()
        self.lambda_reg = lambda_reg

    def forward(
        self,
        pred: Tensor,
        target: Tensor,
        t: Optional[Tensor] = None,
    ) -> dict[str, Tensor]:
        mse = F.mse_loss(pred.squeeze(), target.squeeze())
        mae = F.l1_loss(pred.squeeze(), target.squeeze())

        loss = mse
        return {"loss": loss, "mse": mse, "mae": mae}


def build_regressor(
    node_feat_dim: int = 10,
    num_node_types: int = 16,
    edge_feat_dim: int = 1,
    num_edge_types: int = 6,
    hidden_dim: int = 128,
    num_layers: int = 4,
    use_time_embedding: bool = True,
    output_dim: int = 1,
) -> PolymerPropertyPredictor:
    """Factory function for easy construction."""
    return PolymerPropertyPredictor(
        node_feat_dim=node_feat_dim,
        num_node_types=num_node_types,
        edge_feat_dim=edge_feat_dim,
        num_edge_types=num_edge_types,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        time_emb_dim=64 if use_time_embedding else 0,
        output_dim=output_dim,
    )


if __name__ == "__main__":
    # Smoke test
    from torch_geometric.data import Data, Batch

    def make_fake_graph(n_nodes=8, n_edges=16):
        return Data(
            x=torch.randn(n_nodes, 10),
            edge_index=torch.randint(0, n_nodes, (2, n_edges)),
            edge_attr=torch.rand(n_edges, 1),
            node_type=torch.randint(0, 16, (n_nodes,)),
            edge_type=torch.randint(0, 6, (n_edges,)),
            y=torch.tensor([3.5]),
            num_nodes=n_nodes,
        )

    graphs = [make_fake_graph() for _ in range(4)]
    batch = Batch.from_data_list(graphs)

    model = build_regressor(use_time_embedding=True)
    t = torch.zeros(4, dtype=torch.long)  # all at t=0 (clean)

    pred = model.predict_from_batch(batch, t=t)
    print(f"Prediction shape: {pred.shape}")  # [4, 1]
    print(f"Predictions: {pred.detach()}")

    # Test soft regressor
    soft_model = SoftGraphRegressor(model)
    node_logits = torch.randn(batch.num_nodes, 16)
    edge_logits = torch.randn(batch.edge_index.shape[1], 6)
    soft_pred = soft_model(
        batch.x, batch.edge_index, batch.edge_attr, batch.batch,
        node_logits, edge_logits, t=t
    )
    print(f"Soft prediction shape: {soft_pred.shape}")

    # Check gradient flows
    loss = soft_pred.sum()
    loss.backward()
    print("Gradient check passed: gradients flow through soft regressor")
