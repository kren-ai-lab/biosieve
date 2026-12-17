<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.svg">
  <img alt="BioSieve" src="docs/logo-light.svg" width="400">
</picture>

[![PyPI](https://img.shields.io/pypi/v/biosieve?style=flat-square)](https://pypi.org/project/biosieve/)
[![PyVersions](https://img.shields.io/pypi/pyversions/biosieve?style=flat-square)](https://github.com/kren-ai-lab/biosieve)
[![Tests](https://img.shields.io/github/actions/workflow/status/kren-ai-lab/biosieve/tests.yml?style=flat-square)](https://github.com/kren-ai-lab/biosieve/actions/workflows/tests.yml)
![License](https://img.shields.io/github/license/kren-ai-lab/biosieve?style=flat-square)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.21930919-blue?style=flat-square)](https://doi.org/10.5281/zenodo.21930919)

</div>

BioSieve is a Python toolkit for preparing biological sequence datasets for machine learning.

It covers two main workflows:

- **Redundancy reduction**: remove near-duplicate sequences before training using sequence, embedding, descriptor, or
  structural similarity
- **Leakage-aware splitting**: partition datasets into train/val/test (or k-folds) with strategies that respect
  biological structure (homology clusters, sequence distance, groups, time)

## Installation

BioSieve supports Python 3.11+.

```bash
pip install biosieve
```

Install optional extras as needed:

- `minhash` for approximate Jaccard-based deduplication (`minhash_jaccard` strategy)
- `faiss` for GPU-accelerated embedding similarity search (`embedding_cosine` strategy)

```bash
pip install 'biosieve[minhash]'
pip install 'biosieve[faiss]'
```

The `mmseqs2` reducer and `homology_aware` splitter require the [MMseqs2](https://github.com/soedinglab/MMseqs2) binary
to be available in `PATH`.

> [!TIP]
> You can install MMSeqs2 easily with [pixi](https://pixi.prefix.dev/latest/): `pixi global install -c bioconda -c conda-forge mmseqs2`.

## Quick start

### Redundancy reduction

Remove near-duplicate sequences using k-mer Jaccard similarity:

```bash
biosieve reduce \
  -i dataset.csv \
  -o dataset_nr.csv \
  --strategy kmer_jaccard \
  --mapping-output mapping.csv \
  --report-output report.json
```

Pass parameters via a YAML file:

```bash
biosieve reduce \
  -i dataset.csv \
  -o dataset_nr.csv \
  --strategy kmer_jaccard \
  --config params.yaml
```

```yaml
# params.yaml
kmer_jaccard:
  threshold: 0.8
  k: 5
```

Check a params file without reading any data (exit 0 if valid, 2 if not; `--json` prints the problems as JSON):

```bash
biosieve validate-config params.yaml --strategy kmer_jaccard
```

Validate a config from Python (a mapping or a YAML/JSON path; returns a list of `ConfigIssue(path, message)`, empty when valid):

```python
from biosieve import validate_config

issues = validate_config("params.yaml", strategy="kmer_jaccard", kind="reduce")
```

Strategies that need input files take them as options: `--embeddings` (`.npy` or `.npz`) and `--embedding-ids` for `embedding_cosine`, `--edges` for `structural_distance`.
The ids file is `<stem>.ids.txt` (one id per line), a `.npz` with an `ids` array, or a CSV with an `id` column; when omitted, the `.npz`'s own ids or the sibling `<stem>.ids.txt` are used.

Override a single parameter inline without a file:

```bash
biosieve reduce -i dataset.csv -o out.csv --strategy kmer_jaccard --set kmer_jaccard.threshold=0.9
```

### Dataset splitting

Split with a leakage-aware strategy:

```bash
biosieve split \
  -i dataset_nr.csv \
  -o splits/ \
  --strategy homology_aware \
  --clusters clusters.csv \
  --config params.yaml
```

```yaml
# params.yaml
homology_aware:
  mode: precomputed
  clusters_format: csv
  member_col: id
  cluster_col: cluster_id
  test_size: 0.2
```

## Strategies

### Redundancy reduction

| Strategy               | Description                                           | Extra needed                 |
|------------------------|-------------------------------------------------------|------------------------------|
| `exact`                | Remove exact sequence duplicates                      | —                            |
| `identity_greedy`      | Greedy reduction by sequence identity                 | —                            |
| `kmer_jaccard`         | Greedy reduction by k-mer Jaccard similarity          | —                            |
| `minhash_jaccard`      | Approximate k-mer Jaccard via MinHash LSH (fast)      | `biosieve[minhash]`          |
| `embedding_cosine`     | Cosine similarity on precomputed embeddings           | `biosieve[faiss]` (optional) |
| `descriptor_euclidean` | Euclidean distance on numeric descriptor columns      | —                            |
| `structural_distance`  | Graph-based reduction on precomputed structural edges | —                            |
| `mmseqs2`              | Homology clustering via MMseqs2                       | `mmseqs` binary              |

### Splitting

| Strategy             | Description                                                        |
|----------------------|--------------------------------------------------------------------|
| `random`             | Random train/val/test split                                        |
| `stratified`         | Stratified by a categorical label column                           |
| `stratified_numeric` | Stratified by a numeric label column (binned)                      |
| `group`              | No group appears in more than one split                            |
| `time`               | Chronological split by a time column                               |
| `cluster_aware`      | Group split using a precomputed cluster column                     |
| `distance_aware`     | Test set selected as farthest points in embedding/descriptor space |
| `homology_aware`     | Group split derived from MMseqs2 clusters or precomputed clusters  |

All strategies also support k-fold variants (`random_kfold`, `stratified_kfold`, `group_kfold`,
`stratified_numeric_kfold`, `distance_aware_kfold`).

## Outputs

Each run writes these outputs:

- Reduced or split tables, CSV or Parquet (by the output extension for `reduce`, by the input format for `split`), with the id column first
- Mapping CSV (`removed_id`, `representative_id`, `cluster_id`, `score`) for reduction runs
- JSON report with the tool version, strategy name, effective parameters, and reduction/split statistics
- Provenance sidecar following the shared ecosystem CLI contract: `<output>.provenance.json` for `reduce` and `<outdir>.provenance.json` for `split`

Exit codes: 0 success, 2 invalid config or usage (also `validate-inputs` failures), 3 runtime or data failure, 4 internal error.
`homology_aware` runs MMseqs2 in a temporary directory unless `work_dir` is set; `keep_work: true` keeps it.

## Learn more

- [examples/README.md](examples/README.md) for runnable scripts and config files

## Tutorials

Follow the eight [BioSieve tutorials](tutorials/README.md) for sequence and homology redundancy reduction, representation-aware comparison, dataset splitting, and leakage diagnostics. They use a shared ABP dataset and include setup instructions for MMseqs2.

## Citation

If you use BioSieve in your research, please cite:

> Fernández Villegas, D.; Álvarez Saravia, D.; Medina-Ortiz, D.
> *BioSieve: Redundancy Reduction and Leakage-Aware Dataset Partitioning for Biological ML*.
> Version 0.2.0, 2026. Zenodo.
> https://doi.org/10.5281/zenodo.21930919

```bibtex
@software{biosieve2026,
  author    = {Fernández Villegas, Diego and Álvarez Saravia, Diego and Medina-Ortiz, David},
  title     = {{BioSieve}: Redundancy Reduction and Leakage-Aware Dataset Partitioning for Biological ML},
  year      = {2026},
  version   = {0.2.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.21930919},
  url       = {https://doi.org/10.5281/zenodo.21930919}
}
```

The DOI above always points to the latest version. To cite a specific release, use its version DOI from the [Zenodo record](https://doi.org/10.5281/zenodo.21930919).
Machine-readable metadata lives in [CITATION.cff](https://github.com/kren-ai-lab/biosieve/blob/main/CITATION.cff).

## License

**MIT**. See [LICENSE](https://github.com/kren-ai-lab/biosieve/blob/main/LICENSE).

## Acknowledgements

Built on scikit-learn, polars, NumPy, and optionally datasketch, FAISS, and MMseqs2.

Developed by **KREN AI Lab** at Universidad de Magallanes, Chile.
