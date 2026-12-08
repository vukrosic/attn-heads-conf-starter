# Under Muon, Small Models Want Few Attention Heads of Size 64-128

## Abstract

At widths 128 and 256, heads of size 64 to 128 give the lowest loss, and splitting the same width into heads of size 8 costs 0.12 loss; at widths 32 and 64 the head count changes loss by at most 0.01. We swept the head count at 4 values of the width (32 to 256) in 1 setting, 184 runs of 92k-2.1M parameters with each head count at its own best learning rate, and scored 5 published rules by the loss each one gives up against the best of every sweep. The head size 128 (Touvron et al. 2023) rule stays within 0.005 loss of the best on average; the many heads (head size 8) rule gives up 0.062. The closest work, Boya et al. (2026), measured how well the intrinsic dimension of DistilBERT token embeddings picks the head count of a small encoder on WikiText-2; we add the best head count at each width for language modelling under Muon. Limits: small scale, 92k-2.1M parameters, 100-200 steps, no GPU check.

![](figs/fig1_main.png)

**Figure 1.** At widths 128 and 256, heads of size 64 to 128 give the lowest loss, and splitting the same width into heads of size 8 costs 0.12 loss; at widths 32 and 64 the head count changes loss by at most 0.01. (a) Validation loss above each sweep's best against the head count, one curve per width (32, 64, 128, 256); stars mark the best value (parabola in log value through the lowest point and its two neighbours). (b) The best head count against the width, with the value each published rule predicts from the width 128 sweep; open circles are sweeps whose best sat at the edge of the swept range. Settings: 2 layers, 200 steps, batch 8, 64-token windows, cosine learning-rate schedule.

## 1 Introduction

The head count is set by hand in most training recipes, and when the width changes it must be swept again or moved by a rule. Published rules disagree: heads = width / 64, the transformer and GPT-2 default (Vaswani et al. 2017); heads = width / 128, the LLaMA default (Touvron et al. 2023); heads = width / 256, the Gemma 2B choice (Gemma Team 2024); a single head at every width (Michel et al. 2019); as many heads as the smallest head size allows (width / 8) (Brown et al. 2022). Most of them were derived or measured with one optimizer for every layer, while Muon now trains the hidden matrices of many models.

We ask: at a fixed width, which attention head count gives the lowest loss under Muon, and does it move with width? We find:

1. **Few, wide heads win once the model is wide enough.** At width 128 one head (size 128) is best and 16 heads of size 8 lose 0.119; at width 256 four heads of size 64 are best and 32 heads lose 0.117. At widths 32 and 64 every head count is within 0.010 of the best (Section 3.1).
2. **A fixed head size of 128 predicts the best count most closely.** Setting heads = width / 128, the LLaMA default, loses 0.005 loss on average; the GPT-2 head size of 64 loses 0.013, and the most heads the width allows (head size 8) loses 0.062 (Section 3.2).
3. **The head count starts to matter only after attention has trained.** In reused 100-step sweeps (half the tokens, no QK-norm) the head count moves loss by 0.003 at width 64 and 0.016 at width 128, against 0.010 and 0.119 at 200 steps (Section 3.3).

Who it is for: anyone who picks the head count of a small Muon model and wants to skip a head-count sweep.

## 2 Setup

**Model and optimizers.** A decoder-only transformer with RMSNorm, rotary position embeddings, QK-norm, a SwiGLU MLP, no biases and an untied output head. Muon (Nesterov momentum 0.95, 5 Newton-Schulz steps) updates the block matrices; Adam updates the embeddings, the output head and the norm gains. Text is FineWeb-Edu with a BPE vocabulary of 1,024 tokens. All sweeps in Figure 1 use 2 layers, 200 steps, batch 8, 64-token windows, cosine learning-rate schedule.

<!-- AUTO:setup -->
**Runs.** 184 runs, of which 64 are new for this paper; the rest come from earlier small-scale studies on the same model, code and data. They form 6 sweeps of the head count (each with at least 3 values and every other setting equal); 1 has its best value inside the swept range. Models have 92k-2.1M parameters (widths 32-256, 2 layers) and train on 0.05M-0.10M tokens. **Best value.** For each sweep we take the value with the lowest validation loss and refine it with a parabola in log value through its two neighbours.
<!-- /AUTO:setup -->

**Scoring a rule.** Each rule sets the head count at every width. Its score at a width is the validation loss at that value (linear in log value between swept points) minus the sweep's lowest loss; lower is better. A value outside the swept range is scored at the nearest swept value and marked ≥, a lower bound.

## 3 Results

| Rule for the head count | 32 | 64 | 128 | 256 | Mean |
|---|---|---|---|---|---|
| 1. head size 64 (Vaswani et al. 2017) | ≥0.005 | 0.000 | 0.046 | 0.000 | 0.013 |
| 2. head size 128 (Touvron et al. 2023) | ≥0.005 | ≥0.000 | 0.000 | 0.013 | 0.005 |
| 3. head size 256 (Gemma Team 2024) | ≥0.005 | ≥0.000 | ≥0.000 | 0.021 | 0.007 |
| 4. one head (Michel et al. 2019) | 0.005 | 0.000 | 0.000 | 0.021 | 0.007 |
| 5. many heads (head size 8) (Brown et al. 2022) | 0.000 | 0.010 | 0.119 | 0.117 | 0.062 |

**Table 1.** Loss above each sweep's best when the head count is set by a rule. Columns are values of the width, averaged over 1 setting. ≥ marks a rule value outside the swept range, scored at the nearest swept value, so the true loss is higher. Differences below about 0.002 are within the resolution of the swept grid.

### 3.1 Few, wide heads win at widths 128 and 256

Each point of Figure 1a is one head count at its own best learning rate (3-4 rates per point, none at the edge of its rate grid). At width 128 loss rises with every split: 4.704 with one head, 4.751 with 2, 4.777 with 4, 4.818 with 8 and 4.823 with 16. At width 256 the best is 4 heads (4.690, head size 64; the parabola puts it at 3.3 heads), with 1 head 0.021 worse and 32 heads 0.117 worse. At widths 32 and 64 the curves are flat: the spread is 0.006 and 0.010, close to the noise between neighbouring runs, so the best there (4 and 1 heads, both at the edge of the swept counts) is not resolved.

### 3.2 Which rule predicts it

The head size 128 rule (Touvron et al. 2023) loses 0.005 on average, with 2 predictions outside the swept range. The head size 256 rule (Gemma Team 2024) loses 0.007 on average, with 3 predictions outside the swept range. The one head rule (Michel et al. 2019) loses 0.007 on average. The head size 64 rule (Vaswani et al. 2017) loses 0.013 on average, with 1 prediction outside the swept range. The many heads (head size 8) rule (Brown et al. 2022) loses 0.062 on average.

![](figs/fig2_rules.png)

**Figure 2.** Many small heads lose most at widths 128 and 256. Loss above each sweep's best when the head count is set by each rule, against the width. Points at the floor (0.0004) are below the resolution of the swept grid.

### 3.3 When the head count starts to matter

In reused 100-step sweeps (half the tokens, no QK-norm) the head count moves loss by 0.003 at width 64 and 0.016 at width 128, against 0.010 and 0.119 at 200 steps. The two settings also differ in QK-norm, so this contrast is a pointer, not a controlled test; a step sweep at a fixed width is the first item in `direction/IDEAS.md`.

## 4 Related work

**Closest.** Boya et al. (2026) measured how well the intrinsic dimension of DistilBERT token embeddings picks the head count of a small encoder on WikiText-2. The gap this paper takes: the best head count at each width for language modelling under Muon, each head count at its own best learning rate.

**Rules scored here.** Vaswani et al. 2017: heads = width / 64, the transformer and GPT-2 default. Touvron et al. 2023: heads = width / 128, the LLaMA default. Gemma Team 2024: heads = width / 256, the Gemma 2B choice. Michel et al. 2019: a single head at every width. Brown et al. 2022: as many heads as the smallest head size allows (width / 8).

## 5 Limits and open questions

The width spans 32-256 and models stop at 2.1M parameters; the pattern may change outside this range. Every run is short and on a laptop CPU; a GPU check at 20M parameters is open. Open questions are in `direction/IDEAS.md`.

## References

- Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., and Bernstein, J. Muon: An optimizer for hidden layers in neural networks. 2024. https://kellerjordan.github.io/posts/muon/
- Liu, J., Su, J., Yao, X., Jiang, Z., Lai, G., Du, Y., et al. Muon is scalable for LLM training. arXiv:2502.16982, 2025.
- Penedo, G., Kydlíček, H., Lozhkov, A., Mitchell, M., Raffel, C., Von Werra, L., and Wolf, T. The FineWeb datasets: Decanting the web for the finest text data at scale. arXiv:2406.17557, 2024.
- Zhang, B. and Sennrich, R. Root mean square layer normalization. NeurIPS 2019.
- Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., and Liu, Y. RoFormer: Enhanced transformer with rotary position embedding. arXiv:2104.09864, 2021.
- Shazeer, N. GLU variants improve transformer. arXiv:2002.05202, 2020.
- Henry, A., Dachapally, P. R., Pawar, S., and Chen, Y. Query-key normalization for transformers. Findings of EMNLP 2020.
- Boya et al. Choosing the number of attention heads from intrinsic dimension: a small-scale study. arXiv:2610.19966, 2026.
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., and Polosukhin, I. Attention is all you need. NeurIPS 2017. arXiv:1706.03762.
- Touvron, H., Lavril, T., Izacard, G., et al. LLaMA: Open and efficient foundation language models. arXiv:2302.13971, 2023.
- Gemma Team. Gemma: Open models based on Gemini research and technology. arXiv:2403.08295, 2024.
- Michel, P., Levy, O., and Neubig, G. Are sixteen heads really better than one? NeurIPS 2019. arXiv:1905.10650.
- Brown, J. R., Zhao, Y., Shumailov, I., and Mullins, R. D. Wide attention is the way forward for transformers? arXiv:2210.00640, 2022.
