# Results directory

After running `reproduce.py`, this directory will contain:

```
results/
├── data/
│   ├── subset_dipeptides_results.json          — RMSE/MAE/ρ for ridge, ridge-GC, SA-GC
│   ├── subset_pubchem1_results.json
│   ├── subset_des370k_results.json
│   └── subset_des370k_madelung_ablation.json   — Madelung-feature ablation (Letter §5)
└── plots/
    ├── subset_dipeptides_parity.png            — parity plots per method
    ├── subset_pubchem1_parity.png
    └── subset_des370k_parity.png
```

The numerical values reported in the Letter (Table 1, Figures 2A-C
and SI Tables) are produced from these output files.
