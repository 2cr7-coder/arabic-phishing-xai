# Arabic Phishing XAI

Audit of the Kanaan Arabic phishing dataset (its ~99% accuracy comes from message length) and an LLM synthetic-data pipeline that breaks the length shortcut. Full write-up: [REPORT.md](REPORT.md), plan and change log: [PLAN.md](PLAN.md), slides: `presentation/preview.html`.

## Run it

```powershell
powershell -ExecutionPolicy Bypass -File .\run_pipeline.ps1
```

Runs everything on the data already on disk (about 15 minutes) and opens `results\figures`. It makes **no API calls**: the generated messages and the judge's verdicts are cached in `data/synthetic/`. Add `-SkipAudit` to run only the filter, evaluation and figures (steps 10-12).

| Step | Script | Output |
|---|---|---|
| Dataset audit and length bias | `notebooks/01`-`07` | printed in the terminal |
| Pick few-shot seeds from the dataset | `notebooks/08_select_seeds.py` | `data/seeds/` |
| Generate messages (gpt-oss-120b, Qwen 3.8 on Groq; **uses API quota**) | `notebooks/09_generate_synthetic.py --mode full --generators gptoss,qwen --per-class 1500` | `data/synthetic/generated_full.jsonl` |
| Quality filter + blind Gemini judge | `notebooks/10_filter_quality.py` (`--no-judge` = cached verdicts only) | `data/synthetic/clean.csv`, `results/filter_report.json` |
| Experiments A-G | `notebooks/11_evaluate_augmented.py` | `results/eval_results.json` |
| Figures | `notebooks/12_figures.py` | `results/figures/` |

Setup: `python -m venv .venv`, then `.venv\Scripts\pip install -r requirements.txt`. Tests: `.venv\Scripts\python.exe -m pytest tests -q`. API keys (only needed for 09 and the judge in 10) are read from an env file outside the repository, never committed.
