# V9 — spontaneous event origin and simultaneous external feedback
2027-01-01. Complete paired numerical study: four stochastic event sources; 32 seeds; 3000 ticks; natural-rate and same-75-event-budget controls. All 512 full trajectories retained.
- [Report](V9-REPORT-20270101.md), [frozen protocol](PROTOCOL-V9.md), [summary CSV](v9-summary.csv), [matched-budget plot](v9-matched-budget.png), [input-removal diagnostic](v9-input-removal.png).
- Complete detailed raw result is gzip-compressed for browsing/download: `gzip -dk v9-results.json.gz` recreates the original JSON. Original full ZIP (including exact checksum manifest) is in [archives](../../archives/sca-v9-20270101.zip).
- Run `OPENBLAS_NUM_THREADS=4 python spontaneous_origin_v9.py`, then `python diagnose_selected_episodes_v9.py`, then `python summarize_v9.py`. Required NumPy; Matplotlib for charts. Exact frozen input vectors provided.
- Grouped interventions had more quiet time with equal event count, but the selected longest 207-step episode required 25 later events; removing all post-onset input left 11 steps. This is a causal simulation diagnostic, not consciousness evidence.
