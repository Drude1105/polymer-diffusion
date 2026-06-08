# Conditional Polymer Generation with DiGress

Extension of DiGress (ICLR 2023) for **conditional polymer graph generation**,
conditioned on dielectric constant (ε) — targeting low-ε, potentially conductive polymers.

## New files in this fork

```
DiGress/
├── src/
│   └── polymer/                    ← all new polymer-specific modules
│       ├── cif_parser.py           CIF → pymatgen → PyG graph
│       ├── polymer_dataset.py      PyG Dataset (CIF ↔ data.csv matching)
│       ├── property_predictor.py   GNN regressor p_φ(ε | G_t)
│       ├── conditioning.py         AdaLN / concat conditioning injection
│       ├── guidance.py             Regressor guidance + CFG sampling
│       └── utils.py                RDKit validity, ASE export, format helpers
├── scripts/
│   ├── preprocess.py               Build processed dataset from CIF + CSV
│   ├── train_regressor.py          Train GNN property predictor
│   ├── train_conditional.py        Train conditional DiGress
│   └── sample_conditioned.py       Sample with guidance
└── configs/
    └── dataset/
        └── polymer.yaml            All hyperparameters
```

Data (at repo root):
```
Polymer-CIF/    crystal structure CIF files
data.csv        property labels (dielectric constant, bandgap, ...)
```

## Quick start

```bash
# 1. Preprocess
python scripts/preprocess.py \
  --cif_dir ../../Polymer-CIF/ \
  --csv ../../data.csv \
  --target_col dielectric_constant --log_target

# 2. Train regressor (with noise augmentation for guidance)
python scripts/train_regressor.py --data_dir data/ --noise_augment --epochs 100

# 3. Train conditional DiGress
python scripts/train_conditional.py \
  --digress_dir . --conditioning adaLN --cfg_dropout 0.15 --epochs 500

# 4. Generate low-ε polymers
python scripts/sample_conditioned.py \
  --digress_ckpt checkpoints/conditional_digress_best.pt \
  --regressor_ckpt checkpoints/regressor_best.pt \
  --target_dielectric 2.5 --guidance_scale 5.0 --n_samples 100
```

## Original DiGress

See `README.md` for the original DiGress documentation.
Paper: [DiGress: Discrete Denoising Diffusion for Graph Generation](https://arxiv.org/abs/2209.14734) (Vignac et al., ICLR 2023)
