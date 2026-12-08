# The Bitter Lesson vs. Oscillating Memory: Reactive & Proactive Scale Crossover

Controlled empirical study testing whether raw SQL + FTS5 querying over immutable event logs ("The Bitter Lesson for Agent Memory") beats periodic summary compression ("Dreaming") and dense vector RAG across model scales—and whether raw SQL still fails on **unprompted proactive timing** tasks unless paired with an **Oscillating Memory Value Index** with hysteresis.

- **Research Paper:** [`paper/main.pdf`](paper/main.pdf) ([LaTeX source](paper/main.tex))
- **Interactive Blog (Vercel-ready):** [`blog/`](blog/) (set Vercel Root Directory to `blog/`)
- **Raw & Aggregated Results:** [`results/summary_table.csv`](results/summary_table.csv), [`results/summary_stats.json`](results/summary_stats.json)
- **GPU Runner:** [`modal_run.py`](modal_run.py) (ephemeral Modal A100-40GB)

---

## Headline Findings

1. **Sharp Reactive Scale Crossover (0.5B → 3B):** At small scales (`Qwen2.5-0.5B` and `1.5B`), Dense Vector RAG outperforms Raw SQL+FTS5 on reactive fact-update QA (**52.5%–87.0%** vs. **20.8%–35.3%**, $p < 10^{-19}$). At `3B`, Raw SQL+FTS5 surges to **100.0%** (and **92.8%** at `7B`), decisively beating Dreaming summary compression (**27.3%–64.3%**, $p < 10^{-21}$) and remaining invariant to stream horizon (100–500 events), whereas Dreaming degrades from **78.4% → 50.0%** at `7B`.
2. **Ambiguous-Failure Safety (`TIMEOUT_UNKNOWN`):** At `0.5B`, all architectures suffer 97%–100% double-action retry errors. By `1.5B`, immutable SQL and Dense RAG reach **100.0% ambiguous-failure safety (0.0% double-action errors)**, while Dreaming still suffers a **27.0% double-action error rate** ($p = 1.5\times 10^{-8}$) due to lossy status compression.
3. **Raw SQL Still Fails on Proactive Timing Without Oscillating Revival:** Even at `7B`, Raw SQL+FTS5 reaches only **0.545 Proactive F1** with a **23.1% nag rate** (8,181 tokens/stream). Pairing immutable SQL with an Oscillating Memory Value Index
   $$V_i(t) = w_i e^{-\lambda (t - t_i)} + a_i \cos(\omega_i (t - t_i) + \phi_i)$$
   and two-threshold hysteresis ($\theta_{\text{high}} = 1.56, \theta_{\text{low}} = 1.15$) raises `7B` Proactive F1 to **0.789** ($p = 1.5\times 10^{-34}$), cuts nagging **2.8×** to **8.1%**, reduces token cost by **50.4%** (**4,056 tokens/stream**), and achieves the **#1 Composite Score (0.906)** at every evaluated scale.

---

## Summary Results (`Qwen2.5-7B-Instruct`, 200 Streams / 56,574 Events)

| Architecture | Reactive QA | Ambig. Safety | Proactive F1 | Nag Rate ($\downarrow$) | Tokens / Stream ($\downarrow$) | Latency (ms) | Composite |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw SQL + FTS5 (Bitter Lesson) | 92.8% | **100.0%** | 0.545 | 23.1% | 8,181 | 645.1 | 0.824 |
| Dreaming (Summary Compression) | 64.3% | **100.0%** | 0.165 | **2.5%** | 12,789 | 1,051.0 | 0.603 |
| Dense Vector RAG (`bge-small`) | **99.8%** | **100.0%** | 0.419 | 64.3% | 4,066 | **263.9** | 0.805 |
| **Hybrid SQL + Oscillating Value** | 92.8% | **100.0%** | **0.789** | 8.1% | **4,056** | 307.9 | **0.906** |

Full 16-configuration table (`0.5B`, `1.5B`, `3B`, `7B`) is in [`results/summary_table.csv`](results/summary_table.csv).

---

## Key Figures

![Scale Crossover](figures/fig1_scale_crossover.png)

![Proactive Failure Breakdown & Ablations](figures/fig3_proactive_failure_breakdown.png)

![Oscillating Value Dynamics & Sweep](figures/fig4_oscillating_sweep_and_dynamics.png)

![Cost-Performance Pareto Frontier](figures/fig5_pareto_cost_vs_performance.png)

---

## Reproduction

```bash
# 1. Install local dependencies
pip install -r requirements.txt

# 2. Run the full 4-scale GPU evaluation on ephemeral Modal A100-40GB containers
modal run modal_run.py

# 3. Compute bootstrap CIs, paired McNemar tests, ablations, and regenerate all 5 figures
python3 -m src.analyze_and_plot

# 4. Build the interactive Vercel-ready blog
cd blog && npm install && npm run build

# 5. Recompile the LaTeX paper
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```
