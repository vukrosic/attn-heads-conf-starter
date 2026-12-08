# Baselines: published rules for the head count against the width

Score on this pack's test: loss above each sweep's best (validation loss) when the head count is set by the rule from the width 128 sweep. Lower is better. `python3 analysis/auto_analysis.py .` recomputes every row into `runs/rules.json`.

| # | Method or rule | Source | What it predicts | How to score it here | Score (mean loss above best) |
|---|---|---|---|---|---|
| 1 | head size 64 | Vaswani et al. 2017 (arXiv:1706.03762) | `d/64` | rule 1 in runs/spec.json | 0.013 |
| 2 | head size 128 | Touvron et al. 2023 (arXiv:2302.13971) | `d/128` | rule 2 in runs/spec.json | 0.005 |
| 3 | head size 256 | Gemma Team 2024 (arXiv:2403.08295) | `d/256` | rule 3 in runs/spec.json | 0.007 |
| 4 | one head | Michel et al. 2019 (arXiv:1905.10650) | `1` | rule 4 in runs/spec.json | 0.007 |
| 5 | many heads (head size 8) | Brown et al. 2022 (arXiv:2210.00640) | `d/8` | rule 5 in runs/spec.json | 0.062 |

In `predict`, A is the anchor sweep's best value, a_<knob> its settings, x and x0 the axis value of the sweep and of the anchor.
