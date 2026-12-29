# Pipeline scripts

These are plain Python scripts, not Jupyter notebooks (the folder kept its original name because
`run_pipeline.ps1`, the docs and the report all refer to it). Run every one from the repository root.

| Script | What it does | Needs the dataset | Needs API keys |
|---|---|---|---|
| `01_audit.py` | dataset audit: counts, length distribution, URL and symbol coverage | yes | no |
| `02_length_bias.py` | how separable the classes are by length alone | yes | no |
| `03_length_proof.py` | length-only rule versus the full text model | yes | no |
| `04_truncation_control.py` | truncate every message to 30/70/150 chars and re-measure | yes | no |
| `05_top_features.py` | strongest words per class | yes | no |
| `06_rethinking_checks.py` | stop-word, near-duplicate and label-noise checks | yes | no |
| `07_kanaan_replication.py` | replicate the published ~99% number, then explain it | yes | no |
| `08_select_seeds.py` | pick few-shot seeds for generation | yes | no |
| `09_generate_synthetic.py` | generate synthetic messages (writes `data/synthetic/`) | yes | **yes** |
| `10_filter_quality.py` | quality filter + blind judge (`--no-judge` uses cached verdicts) | yes | only without `--no-judge` |
| `11_evaluate_augmented.py` | experiments A–G, writes `results/eval_results.json` | yes | no |
| `12_figures.py` | figures from the result files into `results/figures/` | yes | no |

Steps 01–07 print to the terminal; the numbers that matter are stored in `configs/` and `results/`.
