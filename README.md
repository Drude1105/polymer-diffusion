# Conditional Polymer Generation with DiGress
### A Research Mentor's Guide: Discrete Graph Diffusion for Dielectric-Conditioned Polymer Design

---

## Table of Contents

1. [Big Picture](#1-big-picture)
2. [How DiGress Works (What You're Modifying)](#2-how-digress-works)
3. [Pipeline Overview](#3-pipeline-overview)
4. [Step 1 — CIF Parsing & Graph Construction](#4-step-1--cif-parsing--graph-construction)
5. [Step 2 — Dataset Assembly (CIF ↔ data.csv)](#5-step-2--dataset-assembly)
6. [Step 3 — PyTorch Geometric Dataset](#6-step-3--pytorch-geometric-dataset)
7. [Step 4 — Property Predictor (Regressor)](#7-step-4--property-predictor)
8. [Step 5 — Conditioning Injection into DiGress](#8-step-5--conditioning-injection)
9. [Step 6 — Regressor Guidance vs. Classifier-Free Guidance](#9-step-6--guidance-strategies)
10. [Step 7 — Conditioned Sampling](#10-step-7--conditioned-sampling)
11. [Training Recipe](#11-training-recipe)
12. [Extension: Multi-Objective (Dielectric + Conductivity)](#12-extension-multi-objective)
13. [File Structure](#13-file-structure)
14. [Gotchas & Research Tips](#14-gotchas--research-tips)

---

## 1. Big Picture

You want to generate polymer graphs conditioned on a target property — specifically **low dielectric constant** (ε < some threshold), with future extension to conductive behavior. The core idea is:

```
Train a graph generative model p(G | y)
                                    ↑
                         dielectric constant target
```

DiGress generates graphs by learning to *reverse* a discrete noise process. At inference, you sample from `p(G | y=ε_low)` to get polymers that satisfy your condition.

There are two philosophically distinct ways to inject the condition:

| Approach | Training | Sampling | DiGress changes |
|---|---|---|---|
| **Regressor guidance** | Train DiGress unconditionally + train separate GNN regressor `p_φ(y\|G_t)` | Shift denoising logits using regressor gradient | Minimal — only sampling loop changes |
| **Classifier-free guidance (CFG)** | Train DiGress with condition `y` dropped randomly (10-20% null conditioning) | Interpolate conditional vs. unconditional logits | The denoising network must accept `y` as input |

**Recommendation**: Start with **regressor guidance** (less invasive). Upgrade to CFG once you want stronger conditioning. This guide implements both.

---

## 2. How DiGress Works

DiGress defines a **discrete diffusion process** over graphs. A graph `G = (X, E)` has:
- `X ∈ {0,...,K-1}^N` — node type matrix (atom types, one-hot)
- `E ∈ {0,...,J-1}^{N×N}` — edge type matrix (bond types + "no bond")

### Forward Process (Noising)
At each step `t`, node and edge types are independently corrupted by a **Markov transition matrix** `Q_t`:

```
q(X_t | X_{t-1}) = X_{t-1} @ Q_t
```

DiGress uses a "marginal" noise schedule that absorbs types toward a reference distribution (e.g., uniform or marginal over the training set). After `T` steps, `G_T` is pure noise.

### Reverse Process (Denoising)
The model `p_θ(G_{t-1} | G_t)` is a **graph transformer** that:
1. Takes noisy graph `G_t` and timestep `t`
2. Predicts the clean graph `G_0` (or equivalently, the noise)
3. Uses the predicted `G_0` to analytically compute the posterior `q(G_{t-1} | G_t, G_0)`

### Key entry points for conditioning:
- The graph transformer's input: concatenate `embed(y)` to node features
- The posterior computation: multiply by `p_φ(y | G_{t-1})` (regressor guidance)

---

## 3. Pipeline Overview

```
Polymer-CIF/           data.csv
   0001.cif    ←match→  row 0  (dielectric=3.78, bandgap=7.47, ...)
   0002.cif    ←match→  row 1
   ...

     ↓ (cif_parser.py)
 pymatgen Structure
     ↓ (graph_builder.py)
 PyG Data(x, edge_index, edge_attr, y, smiles)
     ↓ (polymer_dataset.py)
 PolymerDataset (train/val/test split)
     ↓
 ┌─────────────────────────────────────────────┐
 │           Two parallel training jobs        │
 │                                             │
 │  1. Train GNN Regressor                     │
 │     p_φ(ε | G)  on clean graphs             │
 │     → saved as regressor.pt                 │
 │                                             │
 │  2. Train Conditional DiGress               │
 │     p_θ(G_{t-1} | G_t, y)                  │
 │     → saved as digress_conditional.pt       │
 └─────────────────────────────────────────────┘
     ↓
 Conditioned Sampling
 sample_conditioned.py --target_dielectric 2.5
     ↓
 Generated polymer graphs (low-ε polymers)
```

---

## 4. Step 1 — CIF Parsing & Graph Construction

**File**: `src/cif_parser.py`

### What the CIF gives you

A CIF encodes a **crystal structure**: atom positions in a periodic unit cell. For polymers, this represents the repeating unit. You need to extract:

- **Atom types** → node features (atomic number, electronegativity, period, group, valence electrons)
- **Bonding topology** → edges (via distance cutoff or pymatgen's CrystalNN bonding algorithm)
- **Edge features** → bond distance, bond order (if using CrystalNN)

### Two bonding strategies

**Distance cutoff** (simple, fast):
```python
neighbors = structure.get_neighbors(site, r=3.5)  # Å cutoff
```
Pro: Deterministic. Con: Can create spurious long-range edges.

**CrystalNN** (smart, chemistry-aware):
```python
from pymatgen.analysis.local_env import CrystalNN
nn = CrystalNN()
bonded_structure = nn.get_bonded_structure(structure)
```
Pro: Uses Voronoi tessellation + electronegativity to find real bonds.
Con: Slower; can fail on exotic structures. **Use this for polymers.**

### Node feature encoding

For DiGress compatibility, node types must be **discrete** (atom type as integer index). You also compute continuous auxiliary features:

```
Discrete (required by DiGress):
  node_type = atom_index_in_vocabulary  # e.g., C=0, H=1, O=2, N=3, ...

Continuous (appended to node features):
  [electronegativity, atomic_radius, period, group, valence_electrons]
```

See `src/cif_parser.py` for the full implementation.

---

## 5. Step 2 — Dataset Assembly

**File**: `src/polymer_dataset.py`

### Matching CIF ↔ data.csv

The CIF files are named `0001.cif`, `0002.cif`, ... Your `data.csv` must have a column that maps to these indices. Common patterns:

```python
# Option A: CSV has 'cif_id' column (e.g., '0001', '0002')
df = pd.read_csv('data.csv')
cif_id = row['cif_id']  # '0001'
cif_path = f"Polymer-CIF/{cif_id}.cif"

# Option B: CSV row index matches CIF number (1-indexed)
cif_path = f"Polymer-CIF/{str(i+1).zfill(4)}.cif"

# Option C: CSV has full filename column
cif_path = f"Polymer-CIF/{row['filename']}"
```

The dataset class auto-detects which pattern applies. **You specify the target column** (e.g., `'dielectric_constant'`) and it becomes the `y` label for conditioning.

### Train/Val/Test split

```python
dataset = PolymerDataset(root='data/', target_col='dielectric_constant')
train, val, test = dataset.split(ratios=[0.8, 0.1, 0.1], seed=42)
```

---

## 6. Step 3 — PyTorch Geometric Dataset

**File**: `src/polymer_dataset.py`

Each graph is stored as a `torch_geometric.data.Data` object:

```python
Data(
  x          = FloatTensor[N, node_feat_dim],  # node features
  edge_index = LongTensor[2, E],               # edges (COO format)
  edge_attr  = FloatTensor[E, edge_feat_dim],  # edge features
  node_type  = LongTensor[N],                  # discrete atom type index
  edge_type  = LongTensor[E],                  # discrete bond type index
  y          = FloatTensor[1],                 # dielectric constant
  y_class    = LongTensor[1],                  # binned class (low/mid/high)
  cif_id     = str,                            # provenance
  num_atoms  = int,
)
```

DiGress internally uses `node_type` and `edge_type` for the discrete diffusion. The continuous features `x` and `edge_attr` are extra inputs to the transformer.

---

## 7. Step 4 — Property Predictor

**File**: `src/property_predictor.py`

This is a **GNN regressor** trained to predict dielectric constant from a graph. It serves two purposes:

1. **Standalone**: Validate that your graph representation carries enough information about ε
2. **Guidance**: At sampling time, compute `∇ log p(y | G_t)` to steer generation

### Architecture

```
Graph → GIN/MPNN message passing (3-4 layers)
      → Global mean pooling
      → MLP head → scalar ε prediction
```

Why GIN (Graph Isomorphism Network)? It's the most expressive MPNN variant for distinguishing graph structures. Since polymer topology is the key determinant of dielectric properties, you want expressive message passing.

### Training on noisy graphs (critical for guidance!)

If you use this regressor for **guidance during sampling**, it must be trained on **noisy graphs**, not just clean ones. Otherwise, the regressor has never seen the corrupted inputs it will encounter during sampling.

**Solution**: During regressor training, randomly sample a noise level `t ~ Uniform[0, T]`, corrupt the graph with DiGress's forward process at level `t`, then train the regressor to predict `y` from `G_t`. This makes `p_φ(y | G_t)` well-calibrated across all noise levels.

```python
# In training loop:
t = torch.randint(0, T, (batch_size,))
noisy_graph = digress_forward_process(graph, t)
pred_y = regressor(noisy_graph, t)  # t is also input so regressor knows noise level
loss = F.mse_loss(pred_y, true_y)
```

---

## 8. Step 5 — Conditioning Injection into DiGress

**File**: `src/conditioning.py`

### Where in DiGress to inject

DiGress's denoising network (`src/digress/models/transformer_model.py`) is a stack of graph transformer layers. The key input to each layer is:

```python
# Simplified DiGress transformer input
h_node = node_embedding(X) + timestep_embedding(t)  # [N, d]
h_edge = edge_embedding(E)                           # [N, N, d]
```

**Injection point**: Add the condition embedding after the initial embeddings, before the first transformer layer.

### Two injection strategies

**Strategy A — Feature concatenation** (simplest):
```python
c = condition_encoder(y)  # [B, d_cond]
c_expanded = c.unsqueeze(1).expand(-1, N, -1)  # [B, N, d_cond]
h_node = torch.cat([h_node, c_expanded], dim=-1)
```
Then adjust the linear projection width to match.

**Strategy B — Adaptive Layer Norm (AdaLN)** (better, used in DiT):
```python
# Instead of standard LayerNorm:
#   h = LayerNorm(h)
# Use AdaLN:
#   scale, shift = MLP(c).chunk(2, dim=-1)
#   h = LayerNorm(h) * (1 + scale) + shift
```
This lets the condition modulate the *scale and shift* of every layer's normalization, giving much stronger signal injection without changing the feature dimension. This is what modern image diffusion models (DiT, SD3) use.

### Null conditioning for CFG

For classifier-free guidance, replace `y` with a learnable null token 10-20% of the time during training:

```python
null_mask = torch.rand(batch_size) < 0.15
y_input = torch.where(null_mask, self.null_y, y)
```

At sampling, you run the network *twice* per step: once with `y` and once with the null token, then interpolate:

```python
logits_cond   = model(G_t, t, y=y_target)
logits_uncond = model(G_t, t, y=null_token)
logits_guided = logits_uncond + guidance_scale * (logits_cond - logits_uncond)
```

`guidance_scale` (often called `w`) controls the conditioning strength. `w=1` is unconditioned; `w=3-7` gives strong conditioning but may reduce diversity.

---

## 9. Step 6 — Guidance Strategies

**File**: `src/guidance.py`

### Regressor Guidance (discrete diffusion version)

In continuous diffusion, guidance uses the gradient `∇_x log p(y|x_t)`. Discrete diffusion has no continuous gradient w.r.t. `x_t` since `x_t` is a categorical variable.

**Solution**: Work in the *logit space* (before softmax). The denoising network outputs logits over node/edge types. We can compute a soft differentiable approximation:

```python
# 1. Get denoising logits from model (before softmax)
node_logits, edge_logits = denoising_model(G_t, t, y)  # [N, K], [N,N,J]

# 2. Convert to soft (differentiable) node probabilities
node_probs = torch.softmax(node_logits / temperature, dim=-1)  # [N, K]

# 3. Compute expected noisy embedding for regressor
# h_soft = node_probs @ embedding_matrix  # soft node features

# 4. Run regressor on soft graph (forward pass only — uses autograd)
with torch.enable_grad():
    node_probs_grad = node_probs.requires_grad_(True)
    pred_y = regressor_soft(node_probs_grad, edge_index, edge_attr)
    log_p_y = -F.mse_loss(pred_y, y_target)  # or log-likelihood
    grad = torch.autograd.grad(log_p_y, node_probs_grad)[0]

# 5. Add gradient signal to logits (in logit space)
guided_node_logits = node_logits + guidance_scale * grad
```

This is sometimes called **soft guidance** in discrete diffusion literature (cf. Li et al. 2022, Austin et al. 2021).

### MDLM / Analytic Guidance (alternative)

An alternative that avoids the soft approximation: at each step `t`, the denoising model gives `p̂(G_0 | G_t)`. Enumerate the modes of this distribution, evaluate the regressor on each, and weight by `p(y | G_0)`. This is exact but expensive for large graphs.

### Guidance scale scheduling

Start with `guidance_scale = 1.0` (no guidance) and increase:
- `w = 2`: gentle nudge
- `w = 5`: strong conditioning, some quality loss  
- `w = 10`: very strong, likely degenerate outputs

Linearly ramp `w` from 0 at `t=T` (full noise, no signal) to `w_max` at `t=0` (clean graph, strong signal):

```python
w_t = w_max * (1 - t / T)
```

---

## 10. Step 7 — Conditioned Sampling

**File**: `scripts/sample_conditioned.py`

The sampling loop for **regressor guidance**:

```python
G_T = sample_noise(N, K, J)  # pure noise graph

for t in reversed(range(T)):
    # 1. Denoising network predicts G_0
    pred_G0_logits = model(G_t, t)
    
    # 2. Compute regressor gradient (soft guidance)
    guided_logits = apply_regressor_guidance(
        pred_G0_logits, G_t, regressor, y_target=target_dielectric, 
        scale=w_t(t)
    )
    
    # 3. Compute posterior q(G_{t-1} | G_t, G_0) using guided prediction
    G_t_minus_1 = digress_posterior_sample(guided_logits, G_t, t)

G_0 = G_t_minus_1  # final sample
```

For **classifier-free guidance**, step 2 is replaced by running the model twice (conditional + unconditional) and interpolating logits.

---

## 11. Training Recipe

### Phase 1: Preprocess data
```bash
python scripts/preprocess.py \
  --cif_dir Polymer-CIF/ \
  --csv data.csv \
  --target_col dielectric_constant \
  --output_dir data/processed/
```

### Phase 2: Train regressor on noisy graphs
```bash
python scripts/train_regressor.py \
  --data_dir data/processed/ \
  --digress_dir DiGress/ \
  --epochs 100 \
  --lr 1e-3 \
  --noise_augment True      # critical: train on noisy graphs
```

### Phase 3: Train conditional DiGress
```bash
python scripts/train_conditional.py \
  --data_dir data/processed/ \
  --digress_config DiGress/configs/polymer.yaml \
  --conditioning adaLN       # or 'concat'
  --cfg_dropout 0.15         # for classifier-free guidance
  --epochs 500
```

### Phase 4: Sample with conditioning
```bash
python scripts/sample_conditioned.py \
  --model digress_conditional.pt \
  --regressor regressor.pt \
  --guidance_type regressor  # or 'cfg'
  --guidance_scale 5.0 \
  --target_dielectric 2.5 \
  --n_samples 100 \
  --output generated_polymers/
```

---

## 12. Extension: Multi-Objective

For **low dielectric constant + conductive behavior** (low bandgap), you extend the conditioning to a vector:

```python
y = torch.tensor([dielectric_constant, bandgap])  # shape [2]
```

**Option A — Multi-head regressor**: One regressor predicts both properties. Guidance gradient is a weighted sum:
```python
grad_total = w_diel * grad_dielectric + w_cond * grad_conductivity
```

**Option B — Pareto guidance**: Sample multiple guidance directions and keep Pareto-optimal generated structures.

**Option C — Constrained generation**: Set bandgap as a hard constraint (binary: conducting/not) and use it as a classifier, while dielectric constant is the regressor-guided continuous target.

The `data.csv` should contain both columns. The conditioning encoder takes the full vector `y ∈ R^2`.

---

## 13. File Structure

```
高分子生成/
├── README.md                     ← this file
├── configs/
│   └── polymer_config.yaml       ← hyperparameters
├── src/
│   ├── cif_parser.py             ← CIF → pymatgen Structure → graph dict
│   ├── polymer_dataset.py        ← PyG Dataset, CIF↔CSV matching, splits
│   ├── property_predictor.py     ← GNN regressor p(y|G_t)
│   ├── conditioning.py           ← DiGress conditioning wrappers (concat, AdaLN)
│   ├── guidance.py               ← Regressor guidance + CFG sampling logic
│   └── utils.py                  ← Atom vocabulary, feature normalization
└── scripts/
    ├── preprocess.py             ← Build processed dataset from CIF + CSV
    ├── train_regressor.py        ← Train the property predictor
    ├── train_conditional.py      ← Train conditional DiGress
    └── sample_conditioned.py     ← Sample with guidance
```

---

## 14. Gotchas & Research Tips

### On graph representation
- **Polymer vs. molecule**: CIF encodes a *periodic crystal*. When you convert to a molecular graph, you must decide whether to include cross-unit-cell bonds (periodic edges). For most polymer property prediction, **use only intra-unit-cell bonds** for simplicity.
- **Hydrogen atoms**: Include them for accurate bonding but remove them for a coarser model. DiGress training is expensive — fewer atoms = faster training. Start without H.
- **Edge "no bond"**: DiGress represents the absence of an edge as a special edge type. Make sure your edge type vocabulary includes a "no bond" token at index 0.

### On conditioning
- **Normalize your labels**: Map dielectric constant to roughly `[0, 1]` or `[-1, 1]` before training. Unnormalized regression targets are unstable.
- **Log-transform**: Dielectric constants are often log-normally distributed. Take `log(ε)` as your target.
- **Discretization**: For classifier guidance, bin dielectric constant into ~5 classes (very low, low, medium, high, very high). Classification is more stable than regression for guidance.

### On DiGress compatibility
- DiGress uses `hydra` for config management. When you add conditioning, extend the config schema rather than hardcoding values.
- The DiGress `Dataset` class expects specific field names. Make your `PolymerDataset` output the same field names so you can swap it in with minimal friction.
- Check `src/digress/datasets/abstract_dataset.py` in the DiGress codebase — subclass it.

### Debugging checklist
1. **Does the regressor work on clean graphs?** Run `train_regressor.py --noise_augment False` first and check R² > 0.7 before adding noise augmentation.
2. **Does unconditional DiGress generate valid graphs?** Train without conditioning first, sample 100 graphs, check valency and connectivity.
3. **Does guidance shift the distribution?** Sample 50 graphs with `w=0` (no guidance) and 50 with `w=5`. Plot the regressor's predicted ε for each group — you should see the distribution shift.
4. **Are generated graphs chemically valid?** Use RDKit to compute valence, aromaticity, and SMILES canonicalization. Invalid graphs = encoding bug in atom type or edge type vocabulary.
