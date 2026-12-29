# Arabic Phishing XAI

An explainable detector for Arabic phishing emails, plus an audit of the benchmark it is trained on.

Public Arabic phishing datasets report ~98–99% accuracy. This project shows that most of that number
comes from a single feature: message length. In the benchmark we use, phishing messages are about
twelve times longer than legitimate ones (864 vs 70 characters on average), so one rule, "longer than
205 characters means phishing", scores **98.0%** without reading a single word. We then generate
length-controlled synthetic Arabic emails with LLMs, filter them with a blind judge, and measure what
happens to that shortcut.

- Main write-up: [`docs/synthetic_augmentation/REPORT.md`](docs/synthetic_augmentation/REPORT.md)
- Slides: [`presentation/preview.html`](presentation/preview.html)
- Every number below: [`results/eval_results.json`](results/eval_results.json)

## Results

**The length shortcut.** A one-feature length rule, fitted on the training folds only:

| Data | Best threshold | Accuracy | Majority-class baseline |
|---|---|---|---|
| Real (1,217 messages) | longer than 205 chars | **98.03%** | 80.53% |
| Synthetic (1,672 messages, length-balanced) | 66 chars or shorter | 51.73% | 50.00% |
| Real + synthetic | longer than 227 chars | 70.82% | 62.86% |

The rule collapses as soon as the two classes have the same length distribution. That is the whole
problem in one table: on this benchmark, length is almost the label.

**Does synthetic data break the shortcut?** Macro-F1 over 5 seeds x 5 repeats, testing on real
messages only (synthetic messages whose seed is in the test fold never enter training):

| Training set | Macro-F1 | Long legit caught | Short phishing caught |
|---|---|---|---|
| A, real only | 0.982 ± 0.001 | 8.2 / 11 | 9.0 / 14 |
| B, real + all synthetic (1,267 per fold) | 0.959 ± 0.002 | 11 / 11 | 7.4 / 14 |
| B, real + gpt-oss only (624) | 0.974 ± 0.001 | 11 / 11 | 8.0 / 14 |
| B, real + Qwen only (1,048) | 0.968 ± 0.002 | 11 / 11 | 7.8 / 14 |

Adding synthetic data fixes the long-legitimate failure completely (8.2/11 -> 11/11) and costs a
little accuracy on the original distribution (0.982 -> 0.959). The remaining weak spot is short
phishing: 9.0/14 -> 7.4/14.

**Truncating every message to the same length** (macro-F1, real only):

| Max length | 30 chars | 70 | 150 | full text |
|---|---|---|---|---|
| A, real only | 0.840 | 0.903 | 0.955 | 0.982 |
| B, real + synthetic | 0.832 | 0.855 | 0.932 | 0.960 |

**Generalisation to messages from a generator the model never saw** (train on real, test on the other
generator's messages; zero-shot = no synthetic in training):

| Test set | Train real only | Train real + the other generator |
|---|---|---|
| gpt-oss (866 msgs) | 0.551 (zero-shot 0.403) | 0.920 (zero-shot 0.816) |
| Qwen (1,230 msgs) | 0.511 (zero-shot 0.378) | 0.795 (zero-shot 0.633) |

**Synthetic data quality.** 2,571 messages generated, 2,482 judged by a blind Gemini judge
(agreement 0.949), 1,672 kept after label, fluency, realism and de-duplication filters, balanced
across class and length bucket (262–290 per cell). Details: [`results/filter_report.json`](results/filter_report.json).

## Repository layout

```
app.py                  Streamlit triage MVP (loads models from the committed split manifest)
configs/                split_manifest.csv + dataset audit, committed, needed by everything
data/                   local only: raw/dataset.csv, seeds/, synthetic/ (never committed)
docs/
  DATA.md               where the dataset comes from and how to verify it
  arabic_preprocessing.md
  evidence/             console output kept as evidence (invariance, robustness diff)
  synthetic_augmentation/  REPORT.md (main write-up), PLAN.md, README.md (how to run it)
  team/                 per-member contribution notes
notebooks/              01–12, the analysis pipeline as plain .py scripts (see notebooks/README.md)
presentation/           the deck: preview.html is the built file, project/ is the source
results/                committed numbers: eval_results.json, filter_report.json, figures/, tables/
src/                    the package: data, splits, baselines, eval/, explain/, preprocess/, augment/, graph/
tests/                  offline unit tests (no dataset needed)
```

## Quickstart

Python 3.10+. Windows (PowerShell):

```powershell
git clone https://github.com/2cr7-coder/arabic-phishing-xai
cd arabic-phishing-xai
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
# put the dataset at data\raw\dataset.csv (see docs/DATA.md)
.\.venv\Scripts\python.exe -m pytest tests -q
powershell -ExecutionPolicy Bypass -File .\run_pipeline.ps1
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Linux / macOS:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
# put the dataset at data/raw/dataset.csv (see docs/DATA.md)
pytest tests -q
./run_pipeline.sh
streamlit run app.py
```

Run every script from the repository root: the notebooks read `data/...` with relative paths.

## Data

The dataset is not redistributed here (see [`docs/DATA.md`](docs/DATA.md) for the source, the expected
columns and the SHA-256 to verify). `configs/split_manifest.csv` is committed and is keyed to the
exact CSV we used: `src.splits.load_benchmark()` refuses a file whose hash differs. If your copy is a
different version, rebuild the manifest with `python -m src.splits`.

## Pipeline

| Step | Script | Output |
|---|---|---|
| Dataset audit and length bias | `notebooks/01_audit.py` … `07_kanaan_replication.py` | printed, plus `configs/dataset_audit.json` |
| Pick few-shot seeds | `notebooks/08_select_seeds.py` | `data/seeds/` |
| Generate messages (uses API quota) | `notebooks/09_generate_synthetic.py --mode full --generators gptoss,qwen --per-class 1500` | `data/synthetic/generated_full.jsonl` |
| Quality filter + blind judge | `notebooks/10_filter_quality.py` (`--no-judge` = cached verdicts) | `data/synthetic/clean.csv`, `results/filter_report.json` |
| Experiments A–G | `notebooks/11_evaluate_augmented.py` | `results/eval_results.json` |
| Figures | `notebooks/12_figures.py` | `results/figures/` |
| Audit, controls, robustness, faithfulness tables | `python -m src.eval.controls`, `-m src.eval.robustness`, `-m src.explain.faithfulness` | `results/tables/*.csv` |

`run_pipeline.ps1` / `run_pipeline.sh` run the local-only steps in order and open the figures. They make
no API calls: generation and judge verdicts are cached in `data/synthetic/`. API keys are needed only
for steps 09 and the judge in 10, and are read from a file named `env` next to the repository (or the
path in `ENV_FILE`). Never committed. See [`.env.example`](.env.example) for the variable names.

## Streamlit app

`streamlit run app.py` gives three tabs: live triage with a LIME explanation and Arabic rationale, the
audit tables (from `configs/dataset_audit.json` and `results/tables/`), and the architecture and
compliance notes. It never opens or fetches a URL found in an email; links are inspected as text only.

## Tests

```bash
pytest tests -q
```

Offline only: no dataset and no API keys. They cover the Arabic normalizer, the attack generators, the
prompt/JSON-parsing layer of the augmentation pipeline, the leakage filter, the length rule, and the
integrity of the committed split manifest.

## Team

See [`docs/team/TEAM.md`](docs/team/TEAM.md). Course project, CET291 (QMS code 27SUDTP220),
supervised by Dr Eman Gawish.

## Limitations

- One source: 1,217 real messages (237 phishing) from a single public benchmark. Class balance is
  skewed, which is why every headline number is macro-F1 or a per-subset recall, never accuracy alone.
- The generalisation test sets are LLM-generated messages, not freshly scraped real emails. They are
  harder and more modern than the benchmark, but they are still synthetic. A small real cross-source
  sample is in `src/eval/cross_source.py` (12 hand-written cases); it is a sanity check, not evidence.
- LIME explains the model's decision, not the sender's intent. The Arabic rationale is a plain-language
  summary of the model's cues with an explicit uncertainty warning.
- The length rule number (98.03%) is fitted per fold; the constant in `src/config.py`
  (`LENGTH_THRESHOLD = 200`) is for reporting only.

## Optional: graph benchmark

`src/graph/` holds an optional word-sequence graph benchmark. It is not part of the MVP and nothing in
the base pipeline imports it. It needs PyTorch plus PyTorch Geometric, installed separately:

```bash
python -m pip install -r graph-requirements.txt   # after picking a torch build for your platform
python -m src.graph.evaluate                      # writes results/tables/graph_gat_results.csv
```

It needs `data/raw/dataset.csv` and the split manifest. It is not measured yet; no result in this
repository comes from it.

## License and credit

The code is MIT, see [`LICENSE`](LICENSE). The dataset belongs to its original authors, is not
redistributed here, and keeps its own terms (see [`docs/DATA.md`](docs/DATA.md)).
