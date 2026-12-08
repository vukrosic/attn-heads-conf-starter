# Closest published work

Closest paper: Boya et al. 2026, arXiv 2610.19966: set the head count of a small encoder from the intrinsic dimension of DistilBERT token embeddings on WikiText-2, tested by grid search over head counts; no Muon, no width sweep. Also close: Tokui et al. 2026 (2610.32213), fewer wider heads at a fixed parameter budget for long-context retrieval; Bhojanapalli et al. 2020 (2002.07028), head size below the window length is a low-rank bottleneck.

Gap this starter takes: the loss-minimizing head count at each width (32 to 256) for language modelling under Muon, each head count at its own best learning rate, and a score of five published head-count conventions against it, at small scale (0.1M-20M parameters).
