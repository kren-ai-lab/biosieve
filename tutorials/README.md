# BioSieve Tutorials

A practical introduction to **data-centric dataset construction, redundancy control, and scientifically motivated train/validation/test partitioning with [BioSieve](https://github.com/kren-ai-lab/biosieve)**.

The BioSieve tutorial collection is organized around one central distinction:

> **Redundancy reduction asks who remains in the dataset. Splitting asks where the remaining observations go.**

These are related but fundamentally different operations.

Across eight notebooks, the tutorial series moves from literal sequence duplication to homology-aware reduction, representation-aware redundancy, baseline splitting, geometric extrapolation, homology-aware partitioning, and finally a multi-axis comparison of alternative evaluation regimes.

The shared antibacterial peptide (**ABP**) dataset remains fixed throughout the collection so that changes in the results can be attributed to the reduction or splitting strategy rather than to changes in the underlying biological observations.

> BioSieve does not define one universally correct dataset or one universally best split. Different strategies encode different scientific definitions of redundancy and generalization.


## Running these notebooks

Use Python 3.11–3.14. From the repository root, install the local BioSieve package and notebook dependencies:

```bash
python -m pip install -e .
python -m pip install jupyterlab ipykernel nbclient matplotlib seaborn pandas pyarrow
python -m pip install "roxy @ git+https://github.com/kren-ai-lab/roxy.git"
python -m pip install "sylphy[embeddings,reductions] @ git+https://github.com/kren-ai-lab/sylphy.git"
```

Notebooks 03–08 use Roxy and Sylphy. Sylphy's `embeddings` extra provides PyTorch and Transformers; its `reductions` extra provides UMAP, ClustPy, Numba, and llvmlite. Notebook 01 optionally uses `python -m pip install -e '.[minhash]'`. The BioSieve core requirements are NumPy, Polars, PyYAML, scikit-learn, and Typer, as declared in [pyproject.toml](../pyproject.toml). ESM2 model weights are downloaded on first use unless already cached.

Run Jupyter from the repository root or `tutorials/`. Each notebook finds the BioSieve repository by its `pyproject.toml` and package source. Outputs go to `tutorials/outputs/<notebook-name>/` and are ignored by Git. The first code cell reports the validated version (0.2.0), actual imported version, package location, and output path. Check that the imported path points to the BioSieve checkout you intend to use.

The source dataset contains 16,556 unique peptide sequences with 8,278 observations per class. The default `BIOSIEVE_TUTORIAL_SAMPLE_SIZE=320` selects 160 observations per class with a fixed seed, retaining IDs assigned from the full file. This makes repeated MMseqs2 and ESM2 comparisons practical; every notebook uses the same subset. Set `BIOSIEVE_TUTORIAL_SAMPLE_SIZE=0` for the original full configuration. The analyses, thresholds, models, and strategy order remain those of the source notebooks. The notebooks reuse ESM2 embeddings from `tutorials/outputs/shared/` only when the model, IDs, and sequences match exactly.

### MMseqs2

Notebooks 02, 04, 07, and 08 require a real `mmseqs` executable. Install [MMseqs2](https://github.com/soedinglab/MMseqs2) in Linux or WSL (for example, `pixi global install -c bioconda -c conda-forge mmseqs2`) and verify `mmseqs version`. BioSieve discovers it with `shutil.which("mmseqs")`, so the executable's directory must be in `PATH` for the notebook kernel. On Windows, run these notebooks in a WSL/Linux Python kernel with a Linux MMseqs2 executable; a WSL binary cannot be invoked directly by a native Windows Python kernel. In WSL, for example:

```bash
export PATH="/home/diegfern/.cache/saber-tutorial-validation/mmseqs/bin:$PATH"
mmseqs version
```

This path is a reusable local validation installation, if available. Otherwise install MMseqs2 in your own WSL/Linux environment.

### Dataset provenance

The required [`abp_sequences.csv`](data/demo_ABP/abp_sequences.csv) and [source metadata](data/demo_ABP/metadata.json) are copied from the centralized tutorial repository without altering their contents. The metadata attributes the ABP source to [UniDL4BioPep](https://github.com/dzjxzyd/UniDL4BioPep) and its [2023 publication](https://academic.oup.com/bib/article/24/3/bbad135/7107929). The source file has only `sequence` and `label`; notebook IDs are generated deterministically from the full file's row order.

---

## Overview

The BioSieve tutorials are divided into two major blocks.

```text
BIOLOGICAL DATASET
       │
       ├─────────────────────────────────────────────┐
       │                                             │
       ▼                                             ▼
REDUNDANCY REDUCTION                            DATA SPLITTING
Who remains?                                    Where do they go?
       │                                             │
       ├── exact duplication                         ├── random
       ├── approximate identity                      ├── stratified
       ├── k-mer similarity                          ├── k-fold
       ├── MMseqs2 homology                          ├── distance-aware
       ├── descriptor geometry                       ├── homology-aware
       └── embedding geometry                        └── cluster/group-aware
       │                                             │
       ▼                                             ▼
reduced dataset                               evaluation regime
```

The collection contains eight notebooks.

| # | Notebook | Main question | Main topics |
|---|---|---|---|
| **01** | [`01_sequence_redundancy_reduction.ipynb`](01_sequence_redundancy_reduction.ipynb) | How do different sequence-similarity definitions change which observations are retained? | Exact deduplication, approximate identity, k-mer Jaccard, optional MinHash, threshold landscapes, label retention |
| **02** | [`02_homology_redundancy_reduction.ipynb`](02_homology_redundancy_reduction.ipynb) | How do we reduce redundancy using an explicit homology definition? | MMseqs2, identity, coverage, cluster reconstruction, mixed-label clusters, threshold sensitivity |
| **03** | [`03_representation_aware_redundancy.ipynb`](03_representation_aware_redundancy.ipynb) | How does the chosen representation change what counts as redundant? | Roxy descriptors, Sylphy frequency, ESM2-T6, Euclidean distance, cosine similarity, matched reduction intensity |
| **04** | [`04_compare_redundancy_strategies.ipynb`](04_compare_redundancy_strategies.ipynb) | How can heterogeneous redundancy strategies be compared without pretending their thresholds are equivalent? | Exact, identity, k-mer, MMseqs2, Roxy, frequency, ESM2, minimax matching, consensus, strategy fingerprints |
| **05** | [`05_random_stratified_and_kfold_splitting.ipynb`](05_random_stratified_and_kfold_splitting.ipynb) | What do standard random and stratified evaluation designs actually preserve? | Random holdout, stratified holdout, random k-fold, stratified k-fold, seed sensitivity, label balance |
| **06** | [`06_distance_aware_splitting.ipynb`](06_distance_aware_splitting.ipynb) | How do we create geometrically challenging test sets? | Distance-aware splitting, global centroid, Roxy/frequency/ESM2 geometry, nearest-training audit, ranked distance-aware k-fold |
| **07** | [`07_homology_and_cluster_aware_splitting.ipynb`](07_homology_and_cluster_aware_splitting.ipynb) | How do we prevent biological groups from crossing evaluation boundaries? | HomologyAwareSplitter, ClusterAwareSplitter, GroupKFold, MMseqs2 clusters, leakage audits, threshold and seed sensitivity |
| **08** | [`08_compare_splitting_strategies.ipynb`](08_compare_splitting_strategies.ipynb) | How do alternative splitting regimes differ across allocation, class balance, geometry, and homology leakage? | Random, stratified, distance-aware, homology-aware, cluster-aware, multi-axis comparison, evaluation-regime fingerprints |

The notebooks are designed to be followed in order because later tutorials reuse concepts established earlier.

---

# Learning path

```text
REDUNDANCY
│
├── 01 Sequence redundancy
│      exact
│      identity
│      k-mer
│      MinHash
│
├── 02 Homology redundancy
│      MMseqs2
│      identity + coverage
│      cluster structure
│
├── 03 Representation-aware redundancy
│      Roxy
│      Sylphy frequency
│      ESM2
│
└── 04 Compare redundancy strategies
       matched reduction intensity
       retained-set agreement
       consensus
       strategy fingerprint

                    ↓

SPLITTING
│
├── 05 Baseline splitting
│      random
│      stratified
│      random k-fold
│      stratified k-fold
│
├── 06 Distance-aware splitting
│      representation-defined geometry
│      peripheral test sets
│      nearest-training audits
│
├── 07 Homology / cluster-aware splitting
│      MMseqs2 groups
│      group disjointness
│      leakage control
│      group k-fold
│
└── 08 Compare splitting strategies
       allocation
       class balance
       geometric separation
       homology leakage
       test membership
       strategy fingerprint
```

The collection progressively moves from:

```text
similarity definition
        ↓
dataset composition
        ↓
partition definition
        ↓
evaluation regime
```

---

# Shared tutorial dataset

All eight notebooks use the same demonstration dataset:

```text
tutorials/data/
└── demo_ABP/
    └── abp_sequences.csv
```

The examples focus on **antibacterial peptide sequences**.

The dataset is used to illustrate how alternative data-centric choices affect:

- which peptides remain;
- which peptides are removed;
- which peptides become representatives;
- which observations enter train, validation, or test;
- class composition;
- homology leakage;
- representation-space separation;
- downstream evaluation difficulty.

The core source columns are:

| Column | Role |
|---|---|
| `sequence` | peptide sequence |
| `label` | biological class used for auditing or stratification |
| `id` | stable biological identity, preserved or deterministically created |

The tutorials additionally derive sequence length and representation-specific numerical features when required.

---

# Input validation

Before reduction or splitting, the notebooks explicitly validate:

- non-empty sequences;
- canonical amino-acid symbols;
- unique observation IDs;
- complete labels when label-aware audits require them.

The canonical alphabet is:

```text
A C D E F G H I K L M N P Q R S T V W Y
```

The objective is to make dataset assumptions visible before data-centric transformations are applied.

---

# The central distinction: reduction versus splitting

BioSieve supports both operations, but they answer different scientific questions.

## Redundancy reduction

Reduction asks:

> **Which observations should remain in the dataset?**

Conceptually:

```text
original dataset
      ↓
redundancy rule
      ↓
representatives retained
+
mapping from removed observations
```

Typical reasons include:

- removing exact duplicates;
- limiting near-identical sequences;
- controlling sequence-family redundancy;
- controlling redundancy in a descriptor space;
- controlling redundancy in a learned embedding space.

Reduction changes the dataset itself.

---

## Splitting

Splitting asks:

> **Where should observations be assigned for evaluation?**

Conceptually:

```text
fixed dataset
      ↓
partitioning rule
      ↓
train
validation
test
```

or:

```text
fixed dataset
      ↓
k-fold rule
      ↓
multiple train/test realizations
```

Splitting should preserve all observations unless the scientific design explicitly says otherwise.

---

# Why this distinction matters

The following operations are not interchangeable:

```text
remove a homologous sequence
```

and:

```text
place homologous sequences in the same partition
```

The first changes:

```text
who remains
```

The second changes:

```text
where they are evaluated
```

A project may legitimately use both:

```text
redundancy control
        ↓
fixed cleaned dataset
        ↓
homology-aware split
```

but each operation should remain explicit.

---

# Part I — Redundancy reduction

The first four notebooks build progressively stronger definitions of redundancy.

```text
literal equality
    ↓
sequence similarity
    ↓
alignment-based homology
    ↓
representation-space similarity
    ↓
cross-strategy comparison
```

---

# Tutorial 01 — Sequence redundancy reduction

[`01_sequence_redundancy_reduction.ipynb`](01_sequence_redundancy_reduction.ipynb) introduces BioSieve reduction using sequence-level similarity rules that do not require a learned representation.

The notebook compares:

```text
ExactDedupReducer
IdentityGreedyReducer
KmerJaccardReducer
MinHashJaccardReducer
```

The MinHash section is optional because it requires the corresponding BioSieve extra.

---

## Exact deduplication

The first operation is literal duplicate removal.

```text
same sequence
        ↓
one representative retained
```

The notebook first inspects exact duplicates before reducing anything.

It distinguishes:

```text
same sequence + same label
```

from:

```text
same sequence + conflicting labels
```

because duplicate removal can expose label-quality issues.

Exact deduplication is qualitatively different from threshold-based similarity reduction.

There is no continuously tunable similarity threshold.

---

## Approximate identity reduction

`IdentityGreedyReducer` introduces a sequence-identity criterion.

Tutorial 01 explores an identity-threshold landscape using:

```text
0.95
0.90
0.85
0.80
```

with an explicit k-mer prefilter, sequence-length tolerance, and candidate limit.

The workflow asks:

```text
threshold becomes stricter / looser
        ↓
how many sequences remain?
which labels remain?
which sequences map to which representative?
```

A reference threshold of:

```text
0.90
```

is used for detailed inspection.

---

## Greedy representative selection

Identity-based reduction is greedy.

Conceptually:

```text
ordered observations
      ↓
retain representative
      ↓
remove sufficiently similar candidates
      ↓
continue
```

The retained representative should therefore not be interpreted as:

```text
the biologically optimal sequence
```

It is the representative selected by the deterministic reduction procedure.

---

# k-mer Jaccard redundancy

`KmerJaccardReducer` defines similarity using sets of sequence substrings.

For a peptide:

```text
ABCDE
```

with:

```text
k = 3
```

the local words are:

```text
ABC
BCD
CDE
```

Jaccard similarity compares the overlap between these sets.

Tutorial 01 explores thresholds such as:

```text
0.95
0.85
0.75
0.65
```

and then explicitly examines sensitivity to the choice of:

```text
k
```

because k-mer length changes the sequence pattern being compared.

---

# Why `k` matters for short peptides

For short peptide datasets, changing `k` can substantially alter the similarity landscape.

A small `k`:

```text
captures shorter local patterns
```

but can generate more incidental matches.

A larger `k`:

```text
requires longer exact local agreement
```

but may produce sparse overlap for short sequences.

The notebook therefore treats:

```text
threshold
```

and:

```text
k
```

as part of the redundancy definition.

---

# Optional MinHash approximation

`MinHashJaccardReducer` provides an approximate alternative to exact k-mer Jaccard similarity.

The notebook compares:

```text
exact k-mer Jaccard
```

with:

```text
MinHash approximation
```

at a shared reference configuration.

The objective is not to assume that approximate and exact methods retain identical observations.

Their agreement is measured explicitly.

---

# Cross-label mappings

A particularly important audit in Tutorial 01 asks:

```text
removed observation label
        versus
representative label
```

A cross-label mapping means that a sequence is considered redundant with a representative from another biological class.

This does not automatically imply that the reduction is invalid.

It indicates that:

```text
the selected similarity definition
crosses the current label boundary
```

and therefore deserves inspection.

---

# Cluster-size structure

Each representative can correspond to:

```text
one retained observation
+
zero or more removed observations
```

The notebook summarizes resulting representative-group sizes to distinguish:

```text
many small redundancy groups
```

from:

```text
a few dominant groups
```

Even reductions retaining the same fraction of the dataset can have very different group structures.

---

# Main lesson from Tutorial 01

Sequence redundancy is not one binary property.

It depends on:

```text
exact equality
identity threshold
k-mer definition
approximation strategy
representative policy
```

The correct configuration should be defined relative to the scientific objective.

---

# Tutorial 02 — Homology-aware redundancy reduction with MMseqs2

[`02_homology_redundancy_reduction.ipynb`](02_homology_redundancy_reduction.ipynb) moves from internal sequence heuristics to explicit external sequence clustering with **MMseqs2**.

The main BioSieve component is:

```python
MMseqs2Reducer
```

The tutorial uses MMseqs2 through BioSieve while keeping the clustering parameters and external-tool provenance visible.

---

# MMseqs2 is an external requirement

Tutorial 02 verifies that:

```bash
mmseqs version
```

is available before running the homology workflow.

MMseqs2 is not silently installed by the notebook.

The executable path and version are part of the acquisition provenance.

---

# Identity and coverage must be interpreted together

The homology definition is not simply:

```text
minimum sequence identity
```

It also depends on:

```text
coverage
coverage mode
clustering mode
```

The reference tutorial configuration uses:

```text
minimum sequence identity = 0.50
coverage = 0.80
```

with explicit MMseqs2 coverage and cluster modes.

These parameters jointly define the homology groups.

---

# Identity-threshold landscape

Tutorial 02 explores:

```text
min_seq_id = 0.90
             0.70
             0.50
             0.30
```

while keeping the reference coverage fixed.

For every threshold, the notebook audits:

- retained observations;
- number of clusters;
- cluster-size structure;
- singleton prevalence;
- label composition;
- mixed-label clusters;
- fraction of sequences inside mixed-label clusters;
- retained and removed sequence lengths.

The purpose is to show that homology control is parameter-dependent.

---

# Coverage sensitivity

Identity alone is not sufficient.

The notebook separately varies:

```text
coverage
```

while fixing the identity criterion.

This demonstrates that two MMseqs2 configurations with the same identity threshold can produce different cluster structures if their alignment-coverage requirements differ.

---

# Reconstructing complete MMseqs2 clusters

The standard reduction mapping is not interpreted naively.

Tutorial 02 reconstructs the complete membership of every MMseqs2 cluster so that the analysis can distinguish:

```text
representative
```

from:

```text
all members belonging to that cluster
```

This makes it possible to inspect cluster-level:

```text
size
label composition
label purity
singleton status
```

rather than treating the reduction mapping as the complete biological cluster table.

---

# Mixed-label homology clusters

One of the most informative audits is:

```text
homology cluster
        ↓
contains more than one biological label?
```

Mixed-label clusters reveal that the current class boundary does not necessarily align with the selected sequence-homology definition.

The notebook does not automatically remove or relabel such observations.

It makes the relationship visible.

---

# Do not compare cluster IDs across thresholds

Cluster identifiers are run-specific.

Therefore:

```text
cluster_17 at identity 0.50
```

should not be assumed to mean the same thing as:

```text
cluster_17 at identity 0.70
```

Tutorial 02 compares:

```text
retained observations
cluster statistics
membership sets
```

rather than naïvely matching cluster identifier strings across independent MMseqs2 runs.

---

# Reference-run provenance

The notebook preserves information such as:

```text
MMseqs2 version
minimum sequence identity
coverage
coverage mode
cluster mode
```

because the reduced dataset cannot be interpreted reproducibly without the clustering definition that generated it.

---

# Tutorial 03 — Representation-aware redundancy reduction

[`03_representation_aware_redundancy.ipynb`](03_representation_aware_redundancy.ipynb) introduces a fundamentally different notion of redundancy.

Instead of asking only:

```text
Are two sequences similar as strings?
```

the notebook asks:

> **Are two sequences similar in a chosen numerical representation?**

Three spaces are compared.

| Representation | Information emphasized | Distance/similarity definition |
|---|---|---|
| **Roxy descriptors** | composition, charge, complexity, hydropathy | standardized Euclidean distance |
| **Sylphy frequency** | amino-acid composition | standardized Euclidean distance |
| **ESM2-T6** | learned contextual sequence representation | cosine similarity |

---

# Roxy descriptor geometry

The Roxy representation captures several classical peptide-property dimensions.

BioSieve then applies:

```python
DescriptorEuclideanReducer
```

to the standardized descriptor matrix.

Here, redundancy means:

```text
close in the selected classical property space
```

It does not mean high sequence identity.

---

# Sylphy frequency geometry

The Sylphy frequency representation reduces each peptide to its amino-acid composition.

BioSieve again uses Euclidean geometry.

Here, redundancy means:

```text
similar global amino-acid composition
```

while residue order is not represented.

---

# ESM2-T6 geometry

Sylphy generates an ESM2-T6 embedding.

BioSieve applies:

```python
EmbeddingCosineReducer
```

Here, redundancy means:

```text
high cosine similarity in learned PLM space
```

This is a learned representation criterion.

It is not equivalent to MMseqs2 homology.

---

# Representation and metric define the redundancy question

A raw threshold from one feature space cannot be transferred directly to another.

For example:

```text
Euclidean distance = 1.0
```

cannot be compared directly with:

```text
cosine similarity = 0.90
```

Even two Euclidean spaces can differ in:

- dimensionality;
- feature scaling;
- density;
- neighborhood structure.

The notebook therefore separates:

```text
within-space threshold analysis
```

from:

```text
cross-space comparison
```

---

# Geometry-scaled threshold landscapes

Rather than imposing the same raw threshold across representations, Tutorial 03 first characterizes each numerical geometry.

Thresholds are then defined relative to each space's own distance/similarity distribution.

This allows each representation to be explored on its own scale.

---

# Matched reduction intensity

For cross-representation comparison, the notebook does not compare arbitrary thresholds.

Instead, it approximately matches:

```text
retained fraction
```

across Roxy, frequency, and ESM2 reductions.

This asks a fairer question:

> **If the three representations remove approximately the same amount of data, do they remove the same peptides?**

The answer can be no.

---

# Retained-set agreement

The notebook compares retained sequence sets using set-level agreement.

Two strategies can have:

```text
similar retained fraction
```

while selecting:

```text
different biological observations
```

This is why redundancy cannot be summarized only by dataset size.

---

# Per-peptide consensus and disagreement

Tutorial 03 also examines each peptide individually.

For example:

```text
retained by all representations
removed by all representations
removed only in Roxy
removed only in frequency
removed only in ESM2
```

These disagreement patterns reveal representation-specific definitions of similarity.

---

# One common latent reference space

UMAP and t-SNE are used only as a common visualization layer.

A single ESM2 reference geometry is fitted once and reused to overlay matched redundancy decisions.

This avoids fitting a different visualization for every reduction strategy.

The low-dimensional coordinates do not define the redundancy decisions.

They only visualize them.

---

# Important interpretation boundaries

## Representation-aware redundancy is not homology

A high ESM2 cosine similarity does not guarantee that an alignment-based identity+coverage threshold is satisfied.

A short Roxy distance does not imply sequence identity.

---

## Redundancy depends on feature construction

Changing the Roxy descriptor panel changes Euclidean geometry.

Changing the Sylphy encoder or PLM changes the learned geometry.

There is no universal representation-independent definition of numerical redundancy.

---

## Greedy reduction depends on representative order

The greedy numerical reducers use deterministic ordering for reproducibility.

The selected representative is not claimed to be the biologically optimal member of its local neighborhood.

---

## Similar reduction fractions do not imply similar datasets

Therefore Tutorial 03 tracks both:

```text
how much was removed
```

and:

```text
which observations were removed
```

---

# Tutorial 04 — Comparing redundancy-reduction strategies

[`04_compare_redundancy_strategies.ipynb`](04_compare_redundancy_strategies.ipynb) brings together the major reduction concepts from Tutorials 01–03.

The notebook compares:

```text
Exact deduplication
Approximate identity
k-mer Jaccard
MMseqs2 homology
Roxy descriptor distance
Sylphy frequency distance
ESM2 cosine similarity
```

This is deliberately not a competition for one global winner.

The strategies encode different notions of diversity.

---

# Native strategy behavior

The first comparison level respects every method's own natural parameterization.

The notebook constructs reduction landscapes for the tunable methods.

This shows:

```text
strategy
+
threshold
        ↓
native retention behavior
```

without pretending that threshold values are directly comparable.

---

# Matched reduction intensity

For a controlled cross-strategy comparison, the notebook derives a common retained-fraction target.

The target is selected through a **minimax matching rule** over the available reduction landscapes.

Each tunable strategy contributes the configuration whose retained fraction is closest to the common target.

Exact deduplication remains a separate baseline because it has no continuous threshold.

---

# Why matching retention matters

Suppose two methods produce:

```text
Strategy A → retains 95%
Strategy B → retains 45%
```

A direct comparison of:

```text
label shift
cross-label mappings
representative-group size
retained membership
```

would mix:

```text
strategy definition
```

with:

```text
reduction intensity
```

Matching retained fractions reduces that confounding.

It does not make the strategies equivalent.

---

# Comparison axes

Tutorial 04 evaluates the selected strategies across several independent dimensions.

## Retained fraction

```text
How much data remains?
```

---

## Label-composition shift

```text
How much does the retained dataset's
class composition move relative to the source?
```

---

## Cross-label mappings

```text
How often does a removed observation
map to a representative with another label?
```

---

## Representative-group size

```text
Do reductions create mostly small local groups
or large representative neighborhoods?
```

---

## Retained-set agreement

```text
Do strategies retain the same observations?
```

---

## Removed-set agreement

```text
Do strategies identify the same observations
as redundant?
```

---

## Per-peptide consensus

```text
Which peptides are consistently retained,
consistently removed,
or strategy-specific?
```

---

## Sequence-length consequences

```text
Does a strategy preferentially retain or remove
different sequence-length ranges?
```

---

# Strategy fingerprint

Tutorial 04 builds a compact multi-axis fingerprint.

The goal is not to collapse all evidence into one score.

Instead, each strategy remains described by separate quantities.

This makes it possible to compare methods without inventing an arbitrary weighted ranking.

---

# Why Tutorial 04 does not declare a winner

A smaller dataset is not automatically better.

A lower cross-label mapping fraction is not automatically better.

Higher agreement with MMseqs2 is not automatically better.

The methods answer different questions:

```text
literal duplicate removal
→ exact

fast sequence similarity heuristic
→ identity / k-mer

alignment/search homology control
→ MMseqs2

physicochemical diversity
→ Roxy distance

composition diversity
→ frequency distance

PLM-space diversity
→ ESM2 cosine
```

The scientifically appropriate strategy depends on the downstream objective.

---

# Mapping scores are not one common scale

The mapping quantities have different meanings.

| Strategy | Mapping quantity |
|---|---|
| Identity | approximate identity |
| k-mer | Jaccard similarity |
| MMseqs2 | cluster membership rather than one common pairwise mapping score |
| Roxy | Euclidean distance |
| Frequency | Euclidean distance |
| ESM2 | cosine similarity |

These values must not be pooled into one universal similarity score.

---

# Part II — Splitting

The second half of the collection shifts from:

```text
Who remains?
```

to:

```text
Where do observations go?
```

The four splitting notebooks define progressively stronger evaluation regimes.

---

# Tutorial 05 — Random, stratified, and k-fold splitting

[`05_random_stratified_and_kfold_splitting.ipynb`](05_random_stratified_and_kfold_splitting.ipynb) establishes the conventional baselines.

The notebook compares:

```text
RandomSplitter
StratifiedSplitter
RandomKFoldSplitter
StratifiedKFoldSplitter
```

These methods are important not because they solve every leakage problem, but because they provide the baseline evaluation regimes against which stronger data-centric splits can be understood.

---

# Holdout splitting versus k-fold splitting

The notebook distinguishes two evaluation designs.

## Single holdout

```text
dataset
  ↓
train
validation
test
```

One fixed realization is produced.

---

## K-fold

```text
dataset
  ↓
multiple folds
```

Each observation appears in the held-out portion according to the fold design.

K-fold is not merely:

```text
one holdout repeated several times
```

It has a specific coverage contract across folds.

---

# Random holdout

The reference configuration requests:

```text
test = 20%
validation = 10%
train ≈ 70%
```

with:

```text
seed = 13
```

Random splitting assigns rows without using the class label.

It preserves:

```text
row-level disjointness
```

but does not guarantee:

```text
class balance
geometric separation
homology separation
```

---

# Stratified holdout

Stratified splitting uses the biological label to approximately preserve class proportions across partitions.

The notebook audits:

```text
source label distribution
train distribution
validation distribution
test distribution
```

and quantifies label-balance deviation.

Stratification is therefore a constraint on:

```text
class composition
```

not:

```text
sequence independence
```

---

# Seed sensitivity

Tutorial 05 explores multiple seeds.

Two important observations are separated:

```text
class proportions can remain stable
```

while:

```text
exact observation membership changes
```

This matters because a stable class ratio does not imply a stable test set.

---

# Random k-fold

Random k-fold partitions observations into held-out folds without explicit label balancing.

The notebook checks:

```text
train/test disjointness within each fold
```

and:

```text
complete held-out coverage across all folds
```

---

# Stratified k-fold

Stratified k-fold adds label-balance constraints to the fold assignment.

The notebook measures:

- fold sizes;
- held-out label composition;
- fold-level class-distribution stability.

This provides a conventional class-balanced cross-validation baseline.

---

# Common ESM2 visualization space

Tutorial 05 creates one fixed ESM2 latent reference space.

UMAP and t-SNE are each fitted once.

Random and stratified assignments are then overlaid on the same coordinates.

This avoids misleading comparisons caused by fitting a different low-dimensional map for every split.

---

# What baseline splitting preserves

## Random

```text
random row assignment
```

does not guarantee class balance or biological independence.

## Stratified

```text
approximately stable class proportions
```

does not guarantee homology separation or geometric extrapolation.

## Random k-fold

```text
systematic fold coverage
```

does not guarantee class balance.

## Stratified k-fold

```text
systematic fold coverage
+
approximately stable class proportions
```

does not guarantee sequence-family independence.

These limitations motivate Tutorials 06 and 07.

---

# Tutorial 06 — Distance-aware splitting

[`06_distance_aware_splitting.ipynb`](06_distance_aware_splitting.ipynb) introduces a geometry-defined evaluation regime.

The central idea is:

> **A test set can be deliberately selected from the periphery of a numerical representation space.**

The same peptide dataset is represented in three different ways:

```text
Roxy descriptors
Sylphy frequency
ESM2-T6
```

Each representation defines its own geometry.

---

# The current BioSieve distance-aware algorithm

For a single split, the algorithm follows:

```text
numerical feature matrix
        ↓
optional standardization
        ↓
global centroid
        ↓
distance of every observation to centroid
        ↓
sort from farthest to nearest
        ↓
farthest n_test observations → test
        ↓
validation from remaining observations
        ↓
everything else → train
```

This distinction is essential.

The splitter selects test observations by:

```text
distance from the global centroid
```

It does **not** directly optimize:

```text
distance from test to nearest training observation
```

Nearest-training distance is therefore analyzed afterward as a separate audit.

---

# Supported geometry in the tutorials

Two distance definitions are used:

```text
Euclidean
cosine
```

For descriptor spaces, numerical columns can be standardized before Euclidean distance is calculated.

For cosine geometry, BioSieve normalizes vectors before calculating cosine distance.

---

# Roxy distance-aware split

The Roxy feature space defines:

```text
physicochemical / descriptor periphery
```

A peptide selected as peripheral here is unusual relative to the chosen descriptor panel.

It need not be unusual in sequence identity or PLM space.

---

# Frequency distance-aware split

The Sylphy frequency representation defines:

```text
amino-acid composition periphery
```

This isolates peptides that are compositionally unusual under the selected geometry.

---

# ESM2 distance-aware split

The ESM2-T6 embedding defines:

```text
learned PLM-space periphery
```

This creates a representation-aware extrapolation regime.

It is not automatically equivalent to homology separation.

---

# Reconstruct the exact centroid criterion

Tutorial 06 independently reconstructs the distance-to-centroid ranking.

The objective is to verify that:

```text
the selected test set
actually occupies the intended geometric tail
```

This makes the splitting mechanism auditable rather than treating it as a black box.

---

# Nearest-training distance is a stronger post-hoc audit

After the split is defined, the notebook asks:

```text
For each test observation,
how close is the nearest training observation?
```

This quantity is measured independently in:

```text
Roxy space
frequency space
ESM2 space
```

The distinction is:

```text
construction criterion
→ distance from global centroid
```

versus:

```text
post-hoc evaluation
→ distance to nearest training observation
```

The two should not be conflated.

---

# Distance-aware does not mean label-aware

The splitter does not use the biological class label when selecting geometrically peripheral test observations.

Therefore:

```text
geometric extrapolation
can change
class proportions
```

The notebook audits this explicitly.

A class shift is not automatically an implementation failure.

It reflects a different optimization target.

---

# Representation-specific test membership

A peptide can be:

```text
peripheral in Roxy
```

but:

```text
central in ESM2
```

or the reverse.

Tutorial 06 therefore compares:

- test-set overlap;
- per-observation consensus;
- representation-specific test observations.

There is no representation-independent notion of geometric OOD.

---

# Seed sensitivity

The notebook also checks whether distance-aware membership remains stable across seeds.

The most peripheral test assignment may be deterministic under the current geometry, while validation selection or tie resolution can still depend on the random configuration.

The exact implementation is audited rather than assumed.

---

# Validation selection

Tutorial 06 distinguishes two validation policies for the observations remaining after the test set is selected:

```text
random
```

and:

```text
farthest_next
```

This demonstrates that:

```text
test-set geometry
```

and:

```text
validation-set geometry
```

can be controlled separately.

---

# Distance-aware k-fold

The notebook also demonstrates:

```python
DistanceAwareKFoldSplitter
```

The resulting design is a ranked-fold geometry rather than a conventional IID k-fold assignment.

Folds correspond to different regions of the distance ranking.

The notebook audits:

- held-out coverage;
- fold sizes;
- geometric difficulty;
- label composition across folds.

---

# Important distance-aware boundaries

## Peripheral does not automatically mean isolated

Global-centroid distance and nearest-training distance are different properties.

---

## Distance-aware is representation-aware

“Far away” has no meaning until:

```text
representation
+
metric
+
scaling
```

are specified.

---

## Distance-aware is not stratified

Class balance is an independent axis.

---

## Distance-aware is not homology-aware

Geometric distance does not guarantee absence of homologous training observations.

---

## Representation coupling must be explicit

A workflow such as:

```text
ESM2
 ↓
ESM2 distance-aware split
 ↓
ESM2 downstream predictor
```

defines the evaluation geometry using the same representation family later used by the model.

That may be scientifically appropriate.

It must simply be reported explicitly.

---

# Tutorial 07 — Homology-aware and cluster-aware splitting

[`07_homology_and_cluster_aware_splitting.ipynb`](07_homology_and_cluster_aware_splitting.ipynb) changes the assignment unit from:

```text
observation
```

to:

```text
biological group
```

The guiding principle is:

> **If observations belong to the same scientifically defined group, that group should not cross evaluation boundaries.**

---

# Why group-aware splitting matters

Consider:

```text
cluster A
├── peptide 1
├── peptide 2
├── peptide 3
└── peptide 4
```

A conventional random split could place:

```text
train: peptide 1, peptide 2
test:  peptide 3
val:   peptide 4
```

The row IDs are disjoint.

The biological group is not.

A group-aware split instead enforces:

```text
cluster A
→ exactly one partition
```

---

# Three related group-aware routes

BioSieve exposes several ways to implement the same broad group-disjoint principle.

## Homology-aware mode

`HomologyAwareSplitter` can generate sequence-homology groups directly.

```text
sequence
   ↓
MMseqs2
   ↓
homology cluster
   ↓
group-disjoint split
```

The tutorial also notes support for precomputed homology assignments.

---

## Cluster-aware mode

`ClusterAwareSplitter` accepts:

```text
cluster column inside the dataset
```

or:

```text
external ID → cluster mapping
```

The splitter does not define what the clusters mean.

It only enforces them.

---

## General group-aware mode

The broader group-aware principle can be used with any scientifically meaningful grouping variable.

Examples can include:

```text
homology family
organism
subject
experimental batch
protein family
```

The grouping variable must make sense for the evaluation question.

---

# Reference homology definition

Tutorial 07 uses a reference MMseqs2 configuration with:

```text
minimum sequence identity = 0.50
coverage = 0.80
```

plus explicit coverage mode and work directory.

The MMseqs2 cluster table is preserved and reused.

---

# Leakage contract

For a strict homology-aware single split, the following must be zero:

```text
leak_clusters_train_test
leak_clusters_train_val
leak_clusters_val_test
```

This is the core guarantee.

The cluster is indivisible.

---

# Recover and reuse the MMseqs2 cluster map

The direct homology-aware split generates the MMseqs2 grouping.

The notebook then recovers:

```text
ID → homology_cluster
```

and attaches that mapping back to the source dataset.

The same groups are passed to:

```python
ClusterAwareSplitter
```

This allows the tutorial to verify that:

```text
HomologyAwareSplitter
```

and:

```text
ClusterAwareSplitter
```

produce the same evaluation regime when they use:

```text
the same clusters
+
the same split parameters
```

---

# External cluster maps

Tutorial 07 also demonstrates that cluster-aware splitting can use a reusable mapping file.

This is important because group definitions may come from:

- MMseqs2;
- another clustering algorithm;
- curated protein families;
- experimental batches;
- another scientific workflow.

BioSieve does not require every group definition to be created internally.

---

# Audit baseline homology leakage

Random and stratified splits are audited using the same MMseqs2 cluster map.

The notebook asks:

```text
How many clusters cross train/test?
```

and:

```text
What fraction of test observations
belong to a cluster already represented in train?
```

This provides a biological leakage audit for conventional baselines.

---

# Group constraints change realized split sizes

Requested sample fractions become approximate when entire clusters must remain together.

For example:

```text
requested test = 20%
```

does not guarantee:

```text
exactly 20% of observations in test
```

because a large cluster cannot be split merely to satisfy the requested row count.

This is a property of group-aware evaluation, not a bug.

---

# Label balance remains separate

A homology cluster can contain a skewed label composition.

Therefore:

```text
zero cluster leakage
```

does not imply:

```text
perfect label balance
```

Tutorial 07 audits both independently.

---

# Homology-threshold sensitivity

The notebook repeats the homology-aware split across different MMseqs2 identity thresholds.

Changing:

```text
minimum sequence identity
```

changes:

```text
the cluster map
```

which changes:

```text
the assignment units
```

which can change:

```text
the test set
```

Homology-aware evaluation is therefore threshold-dependent.

---

# Seed sensitivity with fixed groups

Even when the cluster map is fixed, whole-group assignment can vary with the random seed.

The notebook compares exact test memberships across multiple seeds while preserving the group-disjoint constraint.

This separates:

```text
group definition
```

from:

```text
group assignment realization
```

---

# Group-disjoint k-fold

Tutorial 07 demonstrates:

```python
GroupKFoldSplitter
```

using the homology clusters.

For every fold:

```text
training clusters
∩
test clusters
=
empty set
```

The notebook also explains why fold sample counts may be uneven.

Whole groups are assignment units.

---

# Zero cluster leakage is a defined guarantee, not absolute dissimilarity

Two observations in different MMseqs2 clusters may still share sequence similarity below the selected clustering threshold.

Therefore:

```text
zero cluster leakage
```

means:

```text
no defined cluster crosses the split
```

not:

```text
all train-test similarity is zero
```

The guarantee is always relative to the cluster definition.

---

# Tutorial 08 — Comparing splitting strategies

[`08_compare_splitting_strategies.ipynb`](08_compare_splitting_strategies.ipynb) closes the BioSieve block by comparing the major evaluation regimes in one controlled framework.

The strategies include:

```text
Random
Stratified
Distance-aware Roxy
Distance-aware frequency
Distance-aware ESM2
Homology-aware
Cluster-aware
```

The notebook first verifies that cluster-aware and homology-aware splitting become equivalent when they use the same MMseqs2 groups and the same assignment parameters.

They are therefore not double-counted as independent regimes in the flagship comparisons.

---

# Evaluation regimes being compared

| Strategy | Primary constraint | What it does not guarantee |
|---|---|---|
| **Random** | random row assignment | label balance, geometric separation, homology separation |
| **Stratified** | label proportions | geometric separation, homology separation |
| **Distance-aware Roxy** | peripheral descriptor geometry | homology separation, label balance |
| **Distance-aware frequency** | peripheral composition geometry | homology separation, label balance |
| **Distance-aware ESM2** | peripheral PLM geometry | homology separation, label balance |
| **Homology-aware** | MMseqs2 cluster disjointness | label balance, large geometric distance |
| **Cluster-aware** | supplied group disjointness | scientific value depends on supplied groups |

The comparison is deliberately multi-axis.

---

# Axis 1 — Realized sample allocation

The notebook compares:

```text
requested train / validation / test fractions
```

against:

```text
realized fractions
```

This is especially important for group-aware splitting, where indivisible groups can move the final sample counts.

---

# Axis 2 — Label-balance preservation

Each split is compared with the source class distribution.

This quantifies:

```text
how closely does each partition preserve
the original label composition?
```

Stratified splitting is expected to perform strongly on this axis because this is the constraint it explicitly optimizes.

Other methods may intentionally trade class-balance fidelity for another objective.

---

# Axis 3 — Nearest-training geometric separation

Every strategy is audited in three independent spaces:

```text
Roxy descriptors
Sylphy frequency
ESM2-T6
```

For each test observation:

```text
distance to nearest training observation
```

is calculated.

The notebook summarizes these distributions using quantities such as:

```text
P10
median
P90
```

within each audit space.

---

# Relative geometric separation

Raw distances cannot be pooled across feature spaces.

Therefore Tutorial 08 also expresses geometric separation relative to the Random baseline inside each space.

Conceptually:

```text
strategy separation
──────────────────
random separation
```

This creates a dimensionless within-space comparison without claiming that Roxy Euclidean distance and ESM2 cosine distance are the same physical quantity.

---

# Axis 4 — Homology leakage

Every split is evaluated against the same reference MMseqs2 cluster map.

The notebook measures:

```text
clusters crossing train/test
```

and:

```text
fraction of test observations
whose homology cluster appears in train
```

This allows conventional and geometry-aware splits to be assessed against a common biological-independence criterion.

---

# Test-set membership agreement

Different splitting strategies can have similar sizes while selecting completely different peptides.

Tutorial 08 therefore calculates test-set agreement.

It also builds a per-observation consensus table showing how often each peptide is selected for test across the demonstrated regimes.

---

# Sequence-length consequences

The selected test populations are also compared by sequence length.

This helps reveal whether an evaluation regime disproportionately targets:

```text
short peptides
long peptides
```

or leaves length distribution approximately unchanged.

Length is treated as a diagnostic, not as an automatic optimization objective.

---

# Common UMAP and t-SNE spaces

As in earlier notebooks, one fixed ESM2 reference space is used for visualization.

UMAP and t-SNE are fitted once.

The different split assignments are then overlaid on the same coordinates.

This keeps the visual frame constant across strategies.

---

# Final strategy fingerprint

Tutorial 08 combines the audit axes into a multi-column strategy fingerprint.

The fingerprint retains separate quantities for:

```text
allocation
label balance
geometric separation
homology leakage
test membership
```

No global composite score is created.

This is intentional.

The strategies solve different scientific problems.

---

# Interpreting the evaluation regimes

| Strategy | Strongest evaluation question |
|---|---|
| **Random** | performance under approximately IID row sampling |
| **Stratified** | IID-like sampling while preserving class balance |
| **Distance-aware Roxy** | extrapolation in classical physicochemical descriptor space |
| **Distance-aware frequency** | extrapolation in amino-acid composition space |
| **Distance-aware ESM2** | extrapolation in learned PLM geometry |
| **Homology-aware** | generalization to homology clusters absent from training |
| **Cluster-aware** | generalization to any scientifically defined precomputed groups |

A study can legitimately require more than one regime.

For example:

```text
Stratified
→ conventional baseline

Homology-aware
→ sequence-family generalization

Distance-aware ESM2
→ learned-representation extrapolation
```

These questions are complementary.

---

# Why no splitting strategy is automatically “best”

A strategy can perform strongly on one audit axis while intentionally sacrificing another.

## Stratified

Can preserve class proportions very well while allowing homologous train/test relationships.

---

## Homology-aware

Can enforce zero defined cluster leakage while producing less exact class balance or sample fractions.

---

## Distance-aware ESM2

Can select geometrically peripheral observations while still allowing MMseqs2-defined homology overlap.

---

These are not contradictions.

They reflect different definitions of:

```text
generalization
```

The correct splitting regime depends on the scientific claim that the downstream model is expected to support.

---

# Final splitting framework

The final conceptual framework produced by Tutorial 08 is:

```text
                              SPLITTING
                                 │
          ┌──────────────────────┼──────────────────────┐
          │                      │                      │
      IID-LIKE               GEOMETRY               GROUPS
          │                      │                      │
    random/stratified      distance-aware       homology/cluster
          │                      │                      │
          ▼                      ▼                      ▼
   class-balance         extrapolation in         biological
      baseline           chosen feature space      independence
```

The key question is not:

> **Which splitter is best?**

It is:

> **Which type of generalization does the scientific study need to measure?**

---

# Representation generation inside the BioSieve tutorials

Several notebooks intentionally use other KrenAI libraries to construct the geometry that BioSieve operates on.

## Roxy

Roxy provides classical physicochemical descriptor spaces.

These are used in:

```text
03 Representation-aware redundancy
04 Compare redundancy strategies
06 Distance-aware splitting
08 Compare splitting strategies
```

The exact descriptor panel defines the Euclidean geometry.

---

## Sylphy frequency

Sylphy provides a compact amino-acid-frequency representation.

This is used as a composition-based geometry.

It is intentionally different from a Roxy multi-property descriptor matrix.

---

## Sylphy ESM2-T6

Sylphy also provides the learned:

```text
facebook/esm2_t6_8M_UR50D
```

embedding used throughout the representation-aware tutorials.

ESM2 serves two roles:

```text
numerical geometry for BioSieve
```

and:

```text
common latent visualization space
```

These roles are kept conceptually separate.

---

# Visualization policy

The tutorial series uses a common visualization principle:

> **Fit the reference geometry once, then overlay alternative BioSieve decisions on the same coordinates.**

When UMAP or t-SNE is used comparatively:

```text
one ESM2 representation
        ↓
one UMAP fit
one t-SNE fit
        ↓
same coordinates reused
        ↓
different reductions / splits overlaid
```

This avoids comparing strategies using projection maps that changed at the same time as the data-centric decision.

---

# Low-dimensional plots are audits, not optimization criteria

UMAP and t-SNE are not used to define:

```text
redundancy
homology
split quality
best strategy
```

They are visual aids.

The actual data-centric decisions are defined by:

- sequence similarity;
- homology clusters;
- descriptor geometry;
- embedding geometry;
- class stratification;
- group membership.

---

# Core BioSieve reduction interfaces demonstrated

The reduction block uses public BioSieve components including:

```python
ExactDedupReducer
IdentityGreedyReducer
KmerJaccardReducer
MinHashJaccardReducer
MMseqs2Reducer
DescriptorEuclideanReducer
EmbeddingCosineReducer
```

They correspond to distinct redundancy definitions.

| Reducer | Redundancy definition |
|---|---|
| `ExactDedupReducer` | exact sequence equality |
| `IdentityGreedyReducer` | approximate sequence identity |
| `KmerJaccardReducer` | exact k-mer-set similarity |
| `MinHashJaccardReducer` | approximate k-mer-set similarity |
| `MMseqs2Reducer` | alignment/search-based clustering |
| `DescriptorEuclideanReducer` | Euclidean closeness in a numerical descriptor space |
| `EmbeddingCosineReducer` | cosine closeness in an embedding space |

The tutorials do not collapse these definitions into one notion of similarity.

---

# Core BioSieve splitting interfaces demonstrated

The splitting block uses:

```python
RandomSplitter
StratifiedSplitter
RandomKFoldSplitter
StratifiedKFoldSplitter
DistanceAwareSplitter
DistanceAwareKFoldSplitter
HomologyAwareSplitter
ClusterAwareSplitter
GroupKFoldSplitter
```

Each defines a different partition contract.

| Splitter | Main assignment principle |
|---|---|
| `RandomSplitter` | random row assignment |
| `StratifiedSplitter` | row assignment preserving label proportions |
| `RandomKFoldSplitter` | random fold assignment |
| `StratifiedKFoldSplitter` | fold assignment preserving label proportions |
| `DistanceAwareSplitter` | geometric ranking relative to global centroid |
| `DistanceAwareKFoldSplitter` | distance-ranked fold design |
| `HomologyAwareSplitter` | group-disjoint splitting from homology clusters |
| `ClusterAwareSplitter` | group-disjoint splitting from supplied clusters |
| `GroupKFoldSplitter` | group-disjoint cross-validation |

The appropriate interface follows from the evaluation question.

---

# The `Columns` contract

The tutorials use BioSieve's:

```python
Columns
```

object to make the semantic role of source columns explicit.

Conceptually:

```text
ID column
sequence column
label column
```

are declared before BioSieve receives the dataset.

This avoids scattering hard-coded column assumptions across reduction and splitting logic.

---

# Reduction result mappings should be preserved

A reduced dataset alone does not explain:

```text
why an observation disappeared
```

The mapping generated by BioSieve provides the connection between:

```text
removed observation
```

and:

```text
retained representative / group
```

For production analyses, the tutorials recommend preserving:

```text
reduced dataset
mapping
parameters
representation definition
software version
```

together.

---

# Exact split memberships should be preserved

Likewise, a statement such as:

```text
homology-aware 80/10/10 split
```

is not enough to reproduce an evaluation.

The exact IDs should be preserved.

For a real benchmark, store:

```text
train IDs
validation IDs
test IDs
splitter parameters
seed
group map if applicable
representation definition if applicable
metric
scaling policy
software versions
```

The partition is a scientific object.

---

# Homology leakage and geometric proximity are different

The tutorials repeatedly distinguish:

```text
homology relationship
```

from:

```text
numerical proximity
```

A test observation can:

```text
belong to a homology cluster absent from train
```

while still being close to a training observation in ESM2 space.

Conversely, it can:

```text
be geometrically far from train
```

while sharing a homology cluster under the chosen MMseqs2 definition.

Both properties may matter.

Neither implies the other.

---

# Label balance is another independent axis

Class distribution is also separate from both:

```text
geometry
```

and:

```text
homology
```

Therefore a rigorous data-centric audit can contain three independent questions:

```text
1. Are class proportions preserved?
2. Are test observations geometrically separated?
3. Are biological groups disjoint?
```

A single splitter need not optimize all three.

---

# No arbitrary composite split score

The collection deliberately avoids formulas such as:

```text
0.4 × class balance
+
0.3 × homology separation
+
0.3 × geometric distance
```

because these quantities:

- measure different scientific properties;
- use different scales;
- encode different evaluation goals.

The evidence remains separate.

This is why Tutorial 08 produces a:

```text
strategy fingerprint
```

rather than a:

```text
strategy score
```

---

# Thresholds are method-specific

Another recurring principle is:

> **Threshold values are meaningful only inside the method and geometry that define them.**

Examples:

```text
90% approximate identity
```

cannot be numerically equated with:

```text
0.75 k-mer Jaccard
```

or:

```text
50% MMseqs2 identity + 80% coverage
```

or:

```text
ESM2 cosine similarity
```

or:

```text
Roxy Euclidean distance
```

Cross-strategy comparison therefore uses derived operating points such as matched retained fractions rather than raw threshold equality.

---

# Greedy reduction is order-dependent by design

Several reduction strategies are greedy.

A deterministic ordering makes the result reproducible, but:

```text
representative selected by algorithm
```

does not mean:

```text
biologically optimal representative
```

This distinction should remain explicit when reduced datasets are interpreted.

---

# Cluster-aware splitting is definition-agnostic

`ClusterAwareSplitter` does not determine whether the supplied groups are scientifically meaningful.

It only enforces:

```text
one cluster
→ one partition
```

A poor grouping definition can therefore produce:

```text
perfect technical enforcement
+
poor scientific evaluation design
```

The cluster definition is part of the scientific method.

---

# Homology-aware splitting is threshold-dependent

The statement:

```text
zero homology leakage
```

is incomplete unless the homology definition is also reported.

For the MMseqs2 route this includes:

```text
minimum sequence identity
coverage
coverage mode
cluster mode / clustering procedure
MMseqs2 version
```

The leakage guarantee applies relative to that defined cluster map.

---

# Distance-aware splitting is representation-dependent

Similarly, the statement:

```text
out-of-distribution test set
```

is incomplete unless the geometry is reported.

At minimum:

```text
representation
metric
feature scaling
splitter parameters
```

must be specified.

A peptide can be peripheral in one representation and central in another.

---

# External software requirements

Several notebooks require external or optional components.

## MMseqs2

Required for the MMseqs2-based workflows in:

```text
02_homology_redundancy_reduction.ipynb
04_compare_redundancy_strategies.ipynb
07_homology_and_cluster_aware_splitting.ipynb
08_compare_splitting_strategies.ipynb
```

The executable must be available as:

```bash
mmseqs
```

on the system `PATH`.

The notebooks verify this explicitly.

---

## MinHash support

The MinHash section in Tutorial 01 is optional.

If the BioSieve MinHash extra is not installed, the tutorial skips that section rather than failing the entire sequence-reduction workflow.

---

## Protein language models

Tutorials that use ESM2 require the dependencies needed by Sylphy to load the pretrained model.

The compact ESM2-T6 checkpoint is used so the demonstrations remain feasible on modest hardware.

A GPU is optional.

---

# Software used across the collection

Depending on the notebook, the tutorials use combinations of:

- **BioSieve**
- **Roxy**
- **Sylphy**
- **Polars**
- **NumPy**
- **Seaborn**
- **Matplotlib**
- **PyTorch**
- **MMseqs2**

Use the installation commands near the start of this README. No installation cells are required inside the notebooks.

---

# Generated outputs

Several of the later notebooks persist analytical artifacts under:

```text
tutorials/outputs/
```

Examples include:

```text
03_representation_aware_redundancy/
04_compare_redundancy_strategies/
06_distance_aware_splitting/
07_homology_and_cluster_aware_splitting/
08_compare_splitting_strategies/
```

Depending on the notebook, preserved artifacts can include:

- representation matrices;
- ESM2 embeddings;
- threshold plans;
- reduction landscapes;
- BioSieve mappings;
- MMseqs2 cluster maps;
- split memberships;
- geometry audits;
- leakage audits;
- test-set agreement matrices;
- consensus tables;
- low-dimensional reference coordinates;
- final strategy fingerprints.

Generated outputs are evidence and reproducibility artifacts.

They are not source code.

---

# Important objects produced by the redundancy block

Across Tutorials 01–04, useful outputs include:

```text
ReductionResult objects
representative mappings
cluster-size tables
threshold landscapes
label-composition audits
mixed-label cluster summaries
matched reduction configurations
retained-set agreement
removed-set agreement
per-peptide consensus
representation-space coordinates
strategy fingerprints
```

For reproducibility, the most important combination is:

```text
retained IDs
+
mapping
+
effective parameters
+
representation definition
```

---

# Important objects produced by the splitting block

Across Tutorials 05–08, useful outputs include:

```text
SplitResult objects
train / validation / test IDs
k-fold assignments
label-balance audits
global-centroid distances
nearest-training distances
homology cluster maps
cluster leakage tables
test-set agreement
per-peptide test consensus
strategy fingerprints
```

For reproducibility, preserve:

```text
exact IDs
+
splitter parameters
+
seed
+
group definition or representation geometry
```

---

# Reproducibility principles

The eight notebooks share a consistent methodological philosophy.

## Stable biological identity

IDs remain the link between:

```text
raw peptide
representation
reduction mapping
cluster membership
split assignment
audit result
```

---

## Parameters remain explicit

Thresholds, coverage, metrics, scaling, seeds, representation definitions, and clustering parameters are never treated as irrelevant implementation details.

---

## Labels are used only when the strategy requires them

Examples:

```text
StratifiedSplitter
→ label-aware by design
```

while:

```text
DistanceAwareSplitter
→ geometry-aware, not label-aware
```

and:

```text
HomologyAwareSplitter
→ group-aware, not inherently label-balanced
```

Labels can still be used afterward to audit consequences.

---

## One common reference space for visual comparison

Comparative UMAP and t-SNE figures reuse fixed coordinates rather than refitting the projection for every strategy.

---

## External clustering is preserved

When MMseqs2 defines the biological groups, the cluster map and tool configuration should be preserved.

---

## Audit construction criteria separately from downstream consequences

For example:

```text
distance-aware construction
→ centroid distance
```

versus:

```text
distance-aware consequence
→ nearest-training distance
```

These are related but not interchangeable.

---

## No hidden optimization objective

The tutorials never define a universal:

```text
best redundancy strategy
```

or:

```text
best splitter
```

using an arbitrary score.

Each method is evaluated relative to the scientific question it encodes.

---

# Common methodological boundaries

Several boundaries recur across the collection.

## Sequence identity is not homology in every operational sense

Approximate identity reducers and MMseqs2 clustering use different algorithms and contracts.

Their outputs should not be equated merely because both refer to sequence similarity.

---

## Homology is not embedding similarity

PLM similarity is a learned representation relationship.

MMseqs2 grouping is an explicit sequence clustering relationship.

The two can agree or disagree.

---

## Property similarity is not residue identity

Roxy descriptor proximity can identify peptides with similar physicochemical summaries despite different residue order.

---

## Composition similarity is not full sequence similarity

Frequency representations deliberately remove residue position.

---

## Row-level disjointness is necessary but insufficient

A random train/test split can contain no repeated row IDs while still placing close homologs in both partitions.

---

## Group disjointness does not guarantee class balance

Whole-group constraints can shift realized label proportions.

---

## Geometric extrapolation does not guarantee biological independence

A geometrically peripheral peptide can still belong to a homology cluster present in training.

---

# Relationship to Roxy

Roxy supplies interpretable numerical descriptor spaces.

BioSieve can use those spaces to define:

```text
descriptor-space redundancy
```

or:

```text
descriptor-space extrapolation
```

Conceptually:

```text
sequence
  ↓
Roxy
  ↓
descriptor matrix
  ↓
BioSieve
  ├── DescriptorEuclideanReducer
  └── DistanceAwareSplitter
```

The descriptor panel is therefore part of the BioSieve geometry.

---

# Relationship to Sylphy

Sylphy provides both classical sequence encodings and learned PLM embeddings.

BioSieve uses them in several tutorials.

```text
sequence
  ↓
Sylphy frequency
  ↓
BioSieve Euclidean geometry
```

and:

```text
sequence
  ↓
Sylphy ESM2
  ↓
BioSieve cosine geometry
```

Sylphy defines the representation.

BioSieve defines the data-centric action performed in that representation.

---

# Relationship to Ruddy

Ruddy and BioSieve operate on related information but answer different questions.

```text
Ruddy
→ What structure exists in this numerical space?
```

```text
BioSieve
→ Which observations remain or where should they be assigned?
```

For example:

```text
ESM2 representation
       ├── Ruddy → analyze geometry
       └── BioSieve → define geometry-aware evaluation
```

Exploratory structure should not be confused with partition policy.

---

# Relationship to Saber

BioSieve partitions can be carried directly into supervised machine-learning evaluation.

Conceptually:

```text
dataset
   ↓
BioSieve
   ↓
fixed partition definition
   ↓
Saber
   ↓
validation / tuning / benchmark
```

This is especially important when the evaluation question is:

```text
homology-aware generalization
```

or:

```text
representation-space extrapolation
```

The splitter defines the evaluation regime.

Saber evaluates models under that fixed regime.

---

# A scientifically controlled downstream workflow

One possible complete workflow is:

```text
raw sequences
      ↓
optional redundancy reduction
      ↓
frozen analysis dataset
      ↓
representation generation
      ↓
BioSieve split
      ↓
TRAIN
│
├── fit preprocessing
├── feature selection if applicable
└── model training

VALIDATION / TEST
│
└── receive only frozen transformations
```

Any label-aware feature engineering must remain inside the training data.

BioSieve's role is to define the dataset and/or partition before those downstream fitting decisions are evaluated.

---

# Suggested learning sequence

The most direct progression through the BioSieve collection is:

```text
01
Sequence redundancy reduction
        ↓
02
MMseqs2 homology reduction
        ↓
03
Representation-aware redundancy
        ↓
04
Compare reduction strategies
        ↓
05
Random / stratified baselines
        ↓
06
Distance-aware splitting
        ↓
07
Homology / cluster-aware splitting
        ↓
08
Compare evaluation regimes
```

Skipping directly to Tutorial 08 is possible, but the earlier notebooks explain the assumptions behind every axis used in the final comparison.

---

# Alternative paths

Users interested primarily in reduction can follow:

```text
01 → 02 → 03 → 04
```

Users interested primarily in splitting can follow:

```text
05 → 06 → 07 → 08
```

For homology-focused evaluation:

```text
02 → 07 → 08
```

For representation-aware evaluation:

```text
03 → 06 → 08
```

---

# What the BioSieve tutorials establish

Taken together, the eight notebooks demonstrate how to:

- inspect exact duplicate structure before reducing a dataset;
- compare exact and approximate sequence redundancy;
- quantify identity-threshold sensitivity;
- quantify k-mer-threshold and k-length sensitivity;
- use MMseqs2 for explicit homology-aware reduction;
- interpret identity and coverage jointly;
- reconstruct complete homology-cluster membership;
- audit mixed-label homology clusters;
- define redundancy in classical descriptor space;
- define redundancy in amino-acid-frequency space;
- define redundancy in PLM embedding space;
- compare heterogeneous reductions at approximately matched intensity;
- preserve reduction mappings and representative provenance;
- create random and stratified holdout splits;
- create random and stratified k-fold partitions;
- quantify seed sensitivity;
- construct distance-aware test sets;
- distinguish centroid distance from nearest-training distance;
- define homology-aware group-disjoint partitions;
- reuse external cluster maps;
- audit homology leakage in conventional splits;
- build group-disjoint k-folds;
- compare evaluation regimes across allocation, label balance, geometry, and homology;
- preserve exact partition memberships for reproducibility.

---

# What the BioSieve tutorials do not establish

The collection does **not** claim:

- that one redundancy threshold is universally correct;
- that one homology threshold is universally correct;
- that MMseqs2 defines the only meaningful notion of homology;
- that embedding similarity is equivalent to sequence homology;
- that Roxy distance is a biological ground truth;
- that the most aggressive reduction is the best reduction;
- that the split with the largest geometric separation is automatically the best split;
- that perfect class balance is always the most important objective;
- that zero defined cluster leakage implies zero train/test similarity;
- that a distance-aware test set is automatically homology-safe;
- that one splitter should replace all other evaluation regimes;
- that UMAP or t-SNE separation constitutes predictive evidence;
- that data-centric evaluation removes the need for external validation.

Those claims require a separate scientific argument or downstream benchmark.

---

# Practical decision framework

A useful way to choose among the demonstrated methods is to begin with the scientific question.

## If the concern is literal duplication

Use:

```text
ExactDedupReducer
```

---

## If the concern is approximate sequence identity

Use:

```text
IdentityGreedyReducer
```

or another explicitly defined sequence-similarity method.

---

## If the concern is sequence-family redundancy

Use:

```text
MMseqs2Reducer
```

with explicit identity and coverage criteria.

---

## If the concern is physicochemical redundancy

Use:

```text
Roxy
+
DescriptorEuclideanReducer
```

with a declared descriptor panel and scaling policy.

---

## If the concern is learned-representation redundancy

Use:

```text
Sylphy PLM embedding
+
EmbeddingCosineReducer
```

with a declared model and pooling configuration.

---

## If the evaluation should preserve class proportions

Use:

```text
StratifiedSplitter
```

or:

```text
StratifiedKFoldSplitter
```

as the conventional baseline.

---

## If the evaluation should test representation-space extrapolation

Use:

```text
DistanceAwareSplitter
```

with an explicit representation and metric.

---

## If biological groups must never cross partitions

Use:

```text
HomologyAwareSplitter
```

or:

```text
ClusterAwareSplitter
```

depending on whether the grouping should be generated internally or supplied externally.

---

# Repository layout

Within this BioSieve repository, the tutorial collection is:

```text
tutorials/
├── README.md
├── 01_sequence_redundancy_reduction.ipynb
├── 02_homology_redundancy_reduction.ipynb
├── 03_representation_aware_redundancy.ipynb
├── 04_compare_redundancy_strategies.ipynb
├── 05_random_stratified_and_kfold_splitting.ipynb
├── 06_distance_aware_splitting.ipynb
├── 07_homology_and_cluster_aware_splitting.ipynb
└── 08_compare_splitting_strategies.ipynb
```

The shared demonstration dataset lives at:

```text
tutorials/data/
└── demo_ABP/
    └── abp_sequences.csv
```

Generated analytical artifacts live under:

```text
tutorials/outputs/
```

when a notebook persists outputs.

---

# Tutorial series summary

The entire collection can be summarized with two questions.

```text
REDUCTION
Who remains?
```

and:

```text
SPLITTING
Where do they go?
```

The reduction block asks:

```text
What does redundant mean?
```

and shows that the answer can be based on:

```text
exact equality
sequence identity
k-mer similarity
homology
classical descriptors
PLM embeddings
```

The splitting block asks:

```text
What kind of generalization do we want to measure?
```

and shows that the answer can prioritize:

```text
IID-like sampling
class balance
representation-space extrapolation
biological group independence
```

The final methodological rule is:

> **A data-centric choice is scientifically meaningful only when its similarity definition, grouping rule, representation, threshold, metric, and evaluation objective are explicit.**

---

# BioSieve

For the BioSieve source code, installation instructions, API documentation, command-line reference, and complete library documentation, see the official BioSieve project:

**https://github.com/kren-ai-lab/biosieve**

The [root README](../README.md) and package source provide the BioSieve reference documentation.
