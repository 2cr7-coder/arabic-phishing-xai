# Arabic Phishing XAI 

## Optional word-sequence GAT benchmark

`src/graph/` holds an optional word-sequence graph benchmark. It is not part of
the MVP interface, and nothing in the base pipeline imports it.

It needs a PyTorch build plus PyTorch Geometric, installed separately from
`graph-requirements.txt`. PyTorch is not in `requirements.txt`. Pick the
PyTorch build for your Python version and hardware with the official selector
(https://pytorch.org/get-started/locally/), install it, then:

```bash
python -m pip install -r graph-requirements.txt
```

Run the benchmark with:

```bash
python -m src.graph.evaluate
```

It needs `data/raw/dataset.csv` and the split manifest, trains one model per
seed on that seed's fold-0 test rows, and writes the per-seed results to
`reports/graph_gat_results.csv`.
