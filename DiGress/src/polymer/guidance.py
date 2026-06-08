"""
guidance.py
===========
Guidance strategies for conditioned sampling from DiGress.

Two strategies:

  1. REGRESSOR GUIDANCE (soft gradient guidance)
     - Requires: trained PolymerPropertyPredictor (noisy-graph version)
     - At each step t: compute ∇_{logits} log p(y | G_t) using a soft
       (differentiable) relaxation, then add gradient to denoising logits.
     - Pros: works with any pretrained unconditional DiGress
     - Cons: requires a well-calibrated noisy-graph regressor; gradient
       through softmax can be noisy at high t

  2. CLASSIFIER-FREE GUIDANCE (CFG)
     - Requires: conditional DiGress trained with cfg_dropout > 0
     - At each step t: run model twice (with y and with null y),
       interpolate logits with guidance_scale w.
     - Pros: cleaner signal, no separate regressor needed
     - Cons: doubles inference cost; requires CFG-trained model

Both strategies modify only the *denoising step logits* — the posterior
sampling q(G_{t-1} | G_t, G̃_0) uses DiGress's analytic formula unchanged.

The entry point for your sampling loop is GuidedSampler.sample().
"""

from __future__ import annotations

import math
from typing import Optional, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from polymer.property_predictor import PolymerPropertyPredictor, SoftGraphRegressor
from polymer.conditioning import ConditionalWrapper, apply_cfg_guidance, ConditioningConfig


# ---------------------------------------------------------------------------
# Helper: guidance scale schedule
# ---------------------------------------------------------------------------

def get_guidance_scale(
    t: int,
    T: int,
    w_max: float,
    schedule: str = "linear",
) -> float:
    """
    Compute guidance scale at timestep t.

    Intuition:
      - At t = T (pure noise): no useful gradient signal → w = 0
      - At t = 0 (clean): maximum guidance → w = w_max
      - In between: ramp up as denoising proceeds

    Schedules:
      'constant': w = w_max (same at all t; can destabilize early steps)
      'linear':   w scales linearly from 0 at t=T to w_max at t=0
      'cosine':   smooth cosine ramp (gentler than linear)
      'step':     0 for t > T/2, then w_max (only guide the last half)
    """
    frac = 1.0 - t / max(T - 1, 1)  # 0 at t=T-1, 1 at t=0
    if schedule == "constant":
        return w_max
    elif schedule == "linear":
        return w_max * frac
    elif schedule == "cosine":
        return w_max * 0.5 * (1.0 - math.cos(math.pi * frac))
    elif schedule == "step":
        return w_max if frac > 0.5 else 0.0
    else:
        raise ValueError(f"Unknown schedule: {schedule}")


# ---------------------------------------------------------------------------
# Regressor guidance
# ---------------------------------------------------------------------------

class RegressorGuidance:
    """
    Guides DiGress sampling using gradients of a trained property regressor.

    The approach (soft guidance for discrete diffusion):

    1. Denoising model gives predicted G̃_0 as logits:
         node_logits [N, K], edge_logits [E, J]

    2. Convert to soft probabilities (differentiable):
         node_probs = softmax(node_logits / temperature)

    3. Compute expected property via soft forward pass through regressor:
         pred_y = regressor_soft(node_probs, edge_probs, ...)

    4. Compute gradient of log p(y | G̃_0) w.r.t. logits:
         grad = ∂ log p(y | G̃_0) / ∂ node_logits

    5. Update logits (in logit space, before posterior sampling):
         node_logits += guidance_scale * grad

    This is equivalent to tilting the predictive distribution toward
    the target property, implemented via automatic differentiation.

    Reference:
        Li et al., "Diffusion-LM Improves Controllable Text Generation", NeurIPS 2022
        (adapted here for graph-structured discrete diffusion)
    """

    def __init__(
        self,
        regressor: PolymerPropertyPredictor,
        target_y: float,
        guidance_scale: float = 5.0,
        guidance_schedule: str = "linear",
        temperature: float = 1.0,
        log_likelihood: str = "gaussian",  # 'gaussian' or 'laplace'
        sigma: float = 0.5,                # width of likelihood (smaller = sharper)
    ):
        """
        Args:
            regressor:         Trained noisy-graph property predictor
            target_y:          Target property value (normalized scale)
            guidance_scale:    w_max (peak guidance strength)
            guidance_schedule: How guidance_scale varies with t
            temperature:       Softmax temperature for soft relaxation
                               (lower = closer to argmax, higher = smoother)
            log_likelihood:    'gaussian': log p ∝ -(pred-y)²/(2σ²)
                               'laplace':  log p ∝ -|pred-y|/σ
            sigma:             Likelihood width (smaller = stronger guidance)
        """
        self.regressor = regressor
        self.soft_regressor = SoftGraphRegressor(regressor)
        self.target_y = target_y
        self.w_max = guidance_scale
        self.schedule = guidance_schedule
        self.temperature = temperature
        self.log_likelihood = log_likelihood
        self.sigma = sigma

        # Put in eval mode — we only use forward + autograd, not training
        self.regressor.eval()
        self.soft_regressor.eval()

    def compute_log_likelihood(self, pred_y: Tensor, target_y: float) -> Tensor:
        """log p(y | G̃_0) under chosen likelihood model."""
        target = torch.tensor(target_y, device=pred_y.device, dtype=pred_y.dtype)
        if self.log_likelihood == "gaussian":
            return -0.5 * ((pred_y.squeeze() - target) / self.sigma) ** 2
        elif self.log_likelihood == "laplace":
            return -(pred_y.squeeze() - target).abs() / self.sigma
        else:
            raise ValueError(f"Unknown likelihood: {self.log_likelihood}")

    @torch.enable_grad()
    def compute_gradient(
        self,
        node_logits: Tensor,     # [N, K]
        edge_logits: Tensor,     # [E, J]
        edge_index: Tensor,      # [2, E]
        edge_attr: Tensor,       # [E, feat_dim]
        x: Tensor,               # [N, node_feat_dim]
        batch: Tensor,           # [N]
        t: Tensor,               # [B] timestep
    ) -> tuple[Tensor, Tensor]:
        """
        Compute guidance gradients ∂ log p(y|G̃_0) / ∂ (node_logits, edge_logits).

        Returns:
            grad_node: [N, K] — gradient w.r.t. node logits
            grad_edge: [E, J] — gradient w.r.t. edge logits
        """
        # Enable gradient on logits
        node_logits_g = node_logits.detach().requires_grad_(True)
        edge_logits_g = edge_logits.detach().requires_grad_(True)

        # Soft forward pass
        pred_y = self.soft_regressor(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            batch=batch,
            node_type_logits=node_logits_g,
            edge_type_logits=edge_logits_g,
            t=t,
            temperature=self.temperature,
        )

        # Log-likelihood score
        log_p = self.compute_log_likelihood(pred_y, self.target_y)
        log_p_sum = log_p.sum()

        # Backpropagate
        log_p_sum.backward()

        grad_node = node_logits_g.grad.detach()
        grad_edge = edge_logits_g.grad.detach()

        # Clip gradients to prevent instability at high noise levels
        max_norm = 1.0
        grad_node = grad_node.clamp(-max_norm, max_norm)
        grad_edge = grad_edge.clamp(-max_norm, max_norm)

        return grad_node, grad_edge

    def apply(
        self,
        node_logits: Tensor,
        edge_logits: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        x: Tensor,
        batch: Tensor,
        t_int: int,
        T: int,
        t_tensor: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """
        Apply regressor guidance to denoising logits.

        Args:
            node_logits, edge_logits:  Denoising model outputs [N,K], [E,J]
            edge_index, edge_attr, x:  Graph structure and features
            batch:                     Node-to-graph indices
            t_int:                     Current timestep (integer)
            T:                         Total number of diffusion steps
            t_tensor:                  Timestep as LongTensor [B]

        Returns:
            Guided (node_logits, edge_logits)
        """
        w = get_guidance_scale(t_int, T, self.w_max, self.schedule)

        if w < 1e-6:
            return node_logits, edge_logits

        grad_node, grad_edge = self.compute_gradient(
            node_logits, edge_logits,
            edge_index, edge_attr, x, batch, t_tensor,
        )

        guided_node = node_logits + w * grad_node
        guided_edge = edge_logits + w * grad_edge

        return guided_node, guided_edge


# ---------------------------------------------------------------------------
# Classifier-free guidance
# ---------------------------------------------------------------------------

class CFGuidance:
    """
    Classifier-free guidance for DiGress.

    Requires the base model to be a ConditionalWrapper trained with
    cfg_dropout > 0.

    At each sampling step:
      out_cond   = model(G_t, t, y=y_target)
      out_uncond = model(G_t, t, y=null)
      out_guided = out_uncond + w * (out_cond - out_uncond)
    """

    def __init__(
        self,
        conditional_model: ConditionalWrapper,
        target_y: Tensor,
        guidance_scale: float = 5.0,
        guidance_schedule: str = "linear",
    ):
        self.model = conditional_model
        self.target_y = target_y
        self.w_max = guidance_scale
        self.schedule = guidance_schedule

    def get_logits(
        self,
        batch,
        t: Tensor,
        t_int: int,
        T: int,
    ) -> tuple[Tensor, Tensor]:
        """
        Run CFG forward and return guided (node_logits, edge_logits).

        Returns raw logit tensors; posterior sampling is left to the caller.
        """
        w = get_guidance_scale(t_int, T, self.w_max, self.schedule)

        if w <= 1.0:
            # No guidance — just run unconditional (or w=1 conditional)
            out = self.model(batch, t, y=self.target_y, guidance_scale=1.0)
            return self._extract_logits(out)

        out_cond, out_uncond = self.model(
            batch, t, y=self.target_y, return_both=True
        )

        node_c, edge_c = self._extract_logits(out_cond)
        node_u, edge_u = self._extract_logits(out_uncond)

        guided_node, guided_edge = apply_cfg_guidance(
            node_c, node_u, edge_c, edge_u, guidance_scale=w
        )
        return guided_node, guided_edge

    @staticmethod
    def _extract_logits(out) -> tuple[Tensor, Tensor]:
        """Extract node/edge logits from DiGress model output."""
        if isinstance(out, dict):
            return out["node_logits"], out["edge_logits"]
        elif isinstance(out, (tuple, list)):
            return out[0], out[1]
        else:
            raise TypeError(f"Unexpected output type: {type(out)}")


# ---------------------------------------------------------------------------
# Guided sampler: wraps DiGress reverse loop with guidance
# ---------------------------------------------------------------------------

class GuidedSampler:
    """
    Orchestrates the DiGress reverse diffusion loop with guidance injection.

    This class is NOT a full DiGress reimplementation — it plugs into your
    existing DiGress sampling infrastructure by:
      1. Receiving predicted G̃_0 logits from the denoising model
      2. Applying guidance (regressor or CFG) to those logits
      3. Returning modified logits for DiGress to use in posterior sampling

    Usage with existing DiGress sampling loop:
    ```python
    sampler = GuidedSampler(guidance=regressor_guidance, T=500)

    # In your sampling loop (modify digress/diffusion/sampling.py):
    for t in reversed(range(T)):
        # Step 1: Run denoising model
        pred = model(G_t, t)
        node_logits = pred['node_logits']  # predicted G̃_0 logits
        edge_logits = pred['edge_logits']

        # Step 2: Apply guidance (one line change!)
        node_logits, edge_logits = sampler.guide(
            node_logits, edge_logits, G_t, t, T
        )

        # Step 3: Sample G_{t-1} using DiGress posterior (unchanged)
        G_t = digress_posterior_sample(node_logits, edge_logits, G_t, t)
    ```
    """

    def __init__(
        self,
        guidance,  # RegressorGuidance or CFGuidance
        T: int = 500,
    ):
        self.guidance = guidance
        self.T = T
        self.is_regressor = isinstance(guidance, RegressorGuidance)
        self.is_cfg = isinstance(guidance, CFGuidance)

    def guide(
        self,
        node_logits: Tensor,
        edge_logits: Tensor,
        batch,             # PyG Batch with current noisy graph G_t
        t_int: int,
        T: Optional[int] = None,
    ) -> tuple[Tensor, Tensor]:
        """
        Apply guidance to denoising logits.

        Drop-in replacement in the DiGress sampling loop.
        Returns (guided_node_logits, guided_edge_logits).
        """
        T = T or self.T

        if self.is_regressor:
            B = batch.batch.max().item() + 1
            t_tensor = torch.full((B,), t_int, dtype=torch.long,
                                  device=node_logits.device)
            return self.guidance.apply(
                node_logits=node_logits,
                edge_logits=edge_logits,
                edge_index=batch.edge_index,
                edge_attr=batch.edge_attr,
                x=batch.x,
                batch=batch.batch,
                t_int=t_int,
                T=T,
                t_tensor=t_tensor,
            )

        elif self.is_cfg:
            B = batch.batch.max().item() + 1
            t_tensor = torch.full((B,), t_int, dtype=torch.long,
                                  device=node_logits.device)
            return self.guidance.get_logits(batch, t_tensor, t_int, T)

        else:
            return node_logits, edge_logits

    def sample(
        self,
        digress_model,
        n_samples: int = 10,
        n_nodes: int = 20,
        device: str = "cpu",
        digress_sample_fn: Optional[Callable] = None,
    ) -> list:
        """
        Full sampling loop with guidance.

        If you have a DiGress sample function, pass it as digress_sample_fn
        and we'll wrap it. Otherwise, implement the loop using self.guide().

        Args:
            digress_model:    Conditional DiGress model
            n_samples:        Number of graphs to generate
            n_nodes:          Number of nodes per generated graph
            device:           'cpu' or 'cuda'
            digress_sample_fn: Optional — existing DiGress sampling function
                               Signature: fn(model, n_samples, n_nodes, ...) → graphs

        Returns:
            List of generated PyG Data objects
        """
        if digress_sample_fn is not None:
            # Hook into existing DiGress sampling:
            # Wrap digress_model so it applies guidance internally
            class GuidedModelWrapper(nn.Module):
                def __init__(self, model, sampler):
                    super().__init__()
                    self._model = model
                    self._sampler = sampler

                def forward(self, batch, t):
                    out = self._model(batch, t)
                    t_int = t[0].item() if t.numel() > 1 else t.item()
                    if isinstance(out, dict):
                        node_l, edge_l = self._sampler.guide(
                            out["node_logits"], out["edge_logits"],
                            batch, t_int
                        )
                        out = dict(out)
                        out["node_logits"] = node_l
                        out["edge_logits"] = edge_l
                    return out

            wrapped = GuidedModelWrapper(digress_model, self)
            return digress_sample_fn(wrapped, n_samples, n_nodes)

        else:
            # Placeholder: implement the full DiGress reverse loop here
            # when you integrate with the actual DiGress codebase.
            raise NotImplementedError(
                "Pass digress_sample_fn or implement the sampling loop "
                "using self.guide() in the DiGress reverse diffusion code. "
                "See scripts/sample_conditioned.py for an integration example."
            )


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------

def make_regressor_guidance(
    regressor_path: str,
    target_dielectric: float,  # raw (unnormalized) dielectric constant
    dataset_mean: float,        # from dataset.target_mean
    dataset_std: float,         # from dataset.target_std
    log_target: bool = True,
    guidance_scale: float = 5.0,
    guidance_schedule: str = "linear",
    temperature: float = 1.0,
    device: str = "cpu",
) -> RegressorGuidance:
    """
    Load a trained regressor from disk and set up regressor guidance.

    Args:
        regressor_path:     Path to saved regressor checkpoint
        target_dielectric:  Target ε in raw (physical) units, e.g., 2.5
        dataset_mean/std:   Normalization stats from PolymerDataset
        log_target:         Whether the dataset used log normalization
    """
    from property_predictor import build_regressor

    # Normalize target to match training scale
    import numpy as np
    y_raw = np.log(target_dielectric + 1e-8) if log_target else target_dielectric
    y_normalized = (y_raw - dataset_mean) / dataset_std

    # Load model
    ckpt = torch.load(regressor_path, map_location=device, weights_only=False)
    regressor = build_regressor(**ckpt.get("model_kwargs", {}))
    regressor.load_state_dict(ckpt["state_dict"])
    regressor = regressor.to(device)
    regressor.eval()

    return RegressorGuidance(
        regressor=regressor,
        target_y=y_normalized,
        guidance_scale=guidance_scale,
        guidance_schedule=guidance_schedule,
        temperature=temperature,
    )


if __name__ == "__main__":
    # Smoke test: verify gradient flows from logits through soft regressor
    from property_predictor import build_regressor
    from torch_geometric.data import Data, Batch

    device = "cpu"
    B = 2

    def make_batch():
        graphs = []
        for _ in range(B):
            N, E = 8, 16
            graphs.append(Data(
                x=torch.randn(N, 10),
                edge_index=torch.randint(0, N, (2, E)),
                edge_attr=torch.rand(E, 1),
                num_nodes=N,
            ))
        return Batch.from_data_list(graphs)

    regressor = build_regressor(use_time_embedding=True)
    guidance = RegressorGuidance(
        regressor=regressor,
        target_y=0.0,  # normalized target
        guidance_scale=5.0,
        guidance_schedule="linear",
    )

    batch = make_batch()
    node_logits = torch.randn(batch.num_nodes, 16)
    edge_logits = torch.randn(batch.edge_index.shape[1], 6)
    t = torch.zeros(B, dtype=torch.long)

    guided_node, guided_edge = guidance.apply(
        node_logits, edge_logits,
        batch.edge_index, batch.edge_attr, batch.x, batch.batch,
        t_int=0, T=500, t_tensor=t,
    )

    print(f"Node logits delta: {(guided_node - node_logits).abs().mean():.6f}")
    print(f"Edge logits delta: {(guided_edge - edge_logits).abs().mean():.6f}")
    print("Regressor guidance smoke test passed.")
