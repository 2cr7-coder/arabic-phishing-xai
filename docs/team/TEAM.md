# Team and what each part owns

Course project CET291 (QMS code 27SUDTP220), supervised by Dr Eman Gawish.

Every member has a page in this folder: what they delivered, which files and commits are theirs, and
what is still open. The pages are written from the commit history and the files, not from memory, so
`git log --author=<name>` reproduces each one.

| Member | Part | Files | Status |
|---|---|---|---|
| [Ahmed Nader (lead)](ahmed-nader.md) | repository and structure, data cleaning and splits, baselines, length-bias experiments, XAI and faithfulness, Streamlit app, optional graph benchmark, review and merges | `src/config.py`, `src/data.py`, `src/splits.py`, `src/audit.py`, `src/baselines.py`, `src/eval/controls.py`, `src/eval/cross_source.py`, `src/eval/robustness.py`, `src/explain/`, `src/graph/`, `app.py`, `configs/`, `notebooks/01–07`, `tests/` | in the repository, including the three result tables in `results/tables/`; the graph benchmark is still unmeasured |
| [Hamdy Sameh](hamdy-sameh.md) | Arabic normalization (diacritics, tatweel, alef/hamza/yaa, look-alike letters, digits), orthographic attacks, invariance and robustness tests | `src/preprocess/`, `src/eval/attacks.py`, `src/eval/normalizer_invariance.py`, `src/eval/robustness.py`, `tests/conftest.py`, `tests/test_arabic_normalizer.py`, `docs/arabic_preprocessing.md`, `docs/evidence/` | in the repository; ablation on the 5-seed benchmark still open |
| [Turki Ibrahim](turki-ibrahim.md) | LLM synthetic data: taxonomy, prompts, providers, quality filter, evaluation, figures, the deck | `src/augment/`, `notebooks/08–12`, `tests/test_augment.py`, `docs/synthetic_augmentation/`, `presentation/`, `results/eval_results.json`, `results/filter_report.json`, `results/figures/`, `run_pipeline.ps1` | in the repository; human evaluation sample, structured-rationale baseline and re-scoring on the shared manifest still open |
| [Abdelrahman Ahmed](abdelrahman-ahmed.md) | the graph part, taken over from Mazen; the work is in `src/graph/` | `src/graph/` | not measured; no number from it in the repository |
| [Abdelrahman Hussein](abdelrahman-hussein.md) | URL / HTML feature extraction, text-only vs URL-only vs hybrid comparison | n/a | not merged; no module in `src/` yet |
| [Ahmed Hesham Saad Mohamed Ashour](ahmed-hesham.md) | just joined; his part is not decided yet | n/a | new member, no part assigned yet |

Two parts that were planned and are not in the repository: the URL/HTML feature comparison, and a
measured graph model. `src/graph/` exists as an optional, unmeasured benchmark and nothing in the
pipeline imports it.
