<!-- starter-top:start -->
# Under Muon, Small Models Want Few Attention Heads of Size 64-128

**Paper starter** · LLM architecture · no GPU needed · reproduce check: 12 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1_main.png)

**Question:** At a fixed width, which attention head count gives the lowest loss under Muon, and does it move with width or window length?

**Result:** At widths 128 and 256, heads of size 64 to 128 give the lowest loss, and splitting the same width into heads of size 8 costs 0.12 loss; at widths 32 and 64 the head count changes loss by at most 0.01.

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/attn-heads-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/attn-heads-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/attn-heads-conf-starter
cd attn-heads-conf-starter
pip install -r requirements-train.txt
./reproduce.sh
```

The first run downloads one FineWeb-Edu shard (about 95 MB) once and builds the token files. If the download stops, run it again: it resumes where it stopped.

## Your first experiment

Each line can start the same day; runs take about 10 s on a laptop CPU. `for v in 1 2 4 8 16 32; do python3 testbed/train.py --batch 8 --d 256 --decay 0.2 --layers 2 --sched cos --seq 64 --steps 200 --heads $v --out runs/ideas.jsonl; done` is the base sweep (largest width of Figure 1). Sweep `--lr` over 3 values around the best at each point, as the paper does.

**Past the largest width.** Rerun the base sweep with `--d 512`. If the best value leaves the head size 128 line by more than one grid step, the rule bends.

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "Under Muon, Small Models Want Few Attention Heads of Size 64-128".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
At widths 128 and 256, attention heads of size 64-128 give the lowest loss, and splitting the same width into heads of size 8 costs 0.12 loss; at widths 32 and 64 the head count changes loss by at most 0.01. Paper: `PAPER.pdf` (source `PAPER.md`).

| Path | What it is |
|---|---|
| `testbed/` | Decoder-only transformer (RMSNorm, RoPE, QK-norm, SwiGLU, untied head), Muon on block matrices, Adam on embeddings, head and norms; `--heads` sets the head count; each run appends one JSON row. |
| `data/` | FineWeb-Edu token files, 1,024-token BPE (`testbed/prepare_data.py`). |
| `runs/index_rows.jsonl`, `runs/new.jsonl` | 120 reused and 64 new runs: head-count sweeps at widths 32-256, each head count at its own best learning rate. |
| `runs/rules.json`, `runs/summary.json` | Best head count per width and the scores of the 5 published rules. |
| `analysis/` | `auto_analysis.py` (sweeps, rule scores, figures), `run_grid.py`, `check_repro.py`. |
| `baselines/README.md` | The 5 published head-count rules and their scores. |
| `direction/` | `DIRECTION.md`, `IDEAS.md` (open questions with commands), `LITERATURE.md` (closest papers). |
| `reproduce.sh` | Reruns 12 runs of the Figure 1 sweeps (about 2 s each on a laptop CPU) and checks each loss against `grid.jsonl`. |

```bash
pip install -r requirements-train.txt
./reproduce.sh                                    # rerun and check 12 runs
python3 analysis/auto_analysis.py .
python3 paper/build_pdf.py "$PWD"                 # PAPER.md -> PAPER.pdf
```

Small scale: 92k-2.1M parameters, 100-200-step runs, one setting (2 layers, batch 8, 64-token windows), CPU only, no GPU check.

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->
