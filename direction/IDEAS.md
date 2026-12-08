# Open questions

Each line can start the same day; runs take about 10 s on a laptop CPU. `for v in 1 2 4 8 16 32; do python3 testbed/train.py --batch 8 --d 256 --decay 0.2 --layers 2 --sched cos --seq 64 --steps 200 --heads $v --out runs/ideas.jsonl; done` is the base sweep (largest width of Figure 1). Sweep `--lr` over 3 values around the best at each point, as the paper does.

1. **Past the largest width.** Rerun the base sweep with `--d 512`. If the best value leaves the head size 128 line by more than one grid step, the rule bends.
2. **Longer runs.** Double `--steps`. A best value that moves by more than one grid step means the result depends on run length.
3. **Another schedule.** Use `--sched wsd`. The same best values would make the result schedule-free.
4. **Longer windows.** Rerun the base sweep with `--seq 256`. If more heads win at longer windows, the head count depends on window length, which this paper does not test.
5. **Without QK-norm.** Rerun the width 128 and 256 sweeps with `--qk_norm 0`. The reused 100-step sweeps had no QK-norm; this separates the effect of QK-norm from the effect of run length in Section 3.3.
6. **GPU check at 20M parameters.** The 5 rules at the largest size the run bank allows; the ranking is the result to check.
