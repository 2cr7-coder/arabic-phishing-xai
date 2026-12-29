# Data

## What the code expects

```
data/raw/dataset.csv
```

Two columns are required (Arabic headers, exactly as in the original file):

| Column | Meaning | Values we rely on |
|---|---|---|
| `محتوى الإيميل` | the message body | free text |
| `نوع الإيميل` | the label | a string containing `Phish` or `Legal` |

`src/data.py` raises a clear error if either column is missing, and refuses rows whose label is neither.

## Which file

- 1,250 rows before cleaning, 1,217 after (33 exact duplicates, 0 label conflicts).
- SHA-256 of the CSV we used:

```
d5eb4c4e9b6cc1feb3b28d871f8e4a5f820d4717624f8d09b7ca3b8dd703e1e7
```

Verify it before running anything:

```powershell
certutil -hashfile data\raw\dataset.csv SHA256     # Windows
```

```bash
sha256sum data/raw/dataset.csv                      # Linux / macOS
```

`src.splits.load_benchmark()` compares this hash with `configs/split_manifest.meta.json` and raises
`ملف الداتا اتغيّر` if it differs. In that case rebuild the manifest:

```bash
python -m src.splits
```

and commit the new `configs/split_manifest.csv` and `.meta.json` together.

## Source and license

The benchmark looks like the Kaggle dataset **Arabic Phishing and Legitimate emails - Samples** by
Rian Sh. Al-yozbaky:

<https://www.kaggle.com/datasets/rianshalyozbaky/arabic-phishing-and-legitimate-emails-samples>

1,250 messages (250 phishing, 1,000 legitimate), which is the row count this project starts from
(1,250 before cleaning, 1,217 after). The paper the project replicates, Kanaan et al., *Arabic Email
Spam Detection Using Machine Learning and Deep Learning: A Comparative Study* (ICIT 2025,
<https://doi.org/10.1109/icit64950.2025.11049158>), uses that dataset. Confirm it is the same file
before publishing anything derived from it, and re-check the SHA-256 below against your own copy.

Kaggle lists the licence of that dataset as **Unknown**, so no licence is asserted for the data here.
Treat it as third-party material: ask the author before redistributing the CSV or a derived copy. The
code in this repository is MIT (see `LICENSE`); the dataset is not covered by it.
`configs/dataset_audit.json` carries the same note (`provenance_status`). The repository does not
redistribute the CSV, and `.gitignore` keeps `data/raw/` out of git.

## Not in the repository, on purpose

| Path | Why |
|---|---|
| `data/raw/dataset.csv` | third-party data, licensing |
| `data/seeds/` | derived from the dataset |
| `data/synthetic/` | generated, reproducible from step 09 with API keys |

Everything needed to read the reported numbers without the dataset is committed:
`configs/split_manifest.csv`, `configs/dataset_audit.json`, `results/eval_results.json`,
`results/filter_report.json`, `results/figures/`.

`results/tables/` is the exception: it is produced by `python -m src.eval.controls`,
`python -m src.eval.robustness` and `python -m src.explain.faithfulness`, and all three read
`data/raw/dataset.csv`. A fresh clone has that folder empty. Note that the app needs the dataset too,
to train its two models at start-up (`load_models()` reads `load_benchmark()`), so with the data in
place but those three commands not yet run, the audit tab shows the length card and no tables under
it.
