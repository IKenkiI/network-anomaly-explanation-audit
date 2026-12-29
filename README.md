# Topic 15 — Offline network-classifier explanation audit

This package evaluates supervised random forests on archived flow tables. It contains no trained model, endpoint identifiers, packet payloads, example traffic or live testing workflow.

## Input files

Keep these five files in a private directory. The dataset sources and terms are documented in [DATA_SOURCES.md](DATA_SOURCES.md). The precise hashes and pinned download URLs are in `input_manifest.json`. Run `python -B download_inputs.py /path/to/datasets` to download or verify all five files. Original data remain under their providers' terms.

- `CICIDS2017_improved.zip`
- `UNSW-NB15_1.csv`, `UNSW-NB15_2.csv`, `UNSW-NB15_3.csv`, `UNSW-NB15_4.csv`

## Reproduce

Use Python 3.12 and run the commands from the repository directory. Supply your data folder and an empty private working directory.

```sh
python -m pip install -r requirements.txt
python -B run_all.py --data /path/to/datasets --private-work /path/to/private-cache --output ./results
```

Allow several minutes and about 3 GB of free storage on an Apple-silicon or equivalent workstation. The original run used an Apple M1 Pro with 16 GB memory. For the 80-case pilot, append `--pilot`. To reuse the already generated private cohorts, append `--reuse-cohorts`. The UTC run timestamp varies on reruns. CPU and library differences can affect floating-point details.

The main run writes the aggregate results and the grouped permutation audit. It also generates the manuscript files below.

| Manuscript item | Output |
| --- | --- |
| Table 6 mean scores | [`scores.csv`](results/scores.csv) |
| Table 7 paired external differences | [`table7.csv`](results/table7.csv) |
| Figure 1 per-seed external scores | [`transfer_scores.png`](results/transfer_scores.png) |
| Figure 2 accuracy intervals and faithfulness curves | [`comparison.png`](results/comparison.png) |

The reporting command regenerates these four files from the archived aggregate results without training.

```sh
python -B visuals.py --results-dir results --output-dir /path/to/report-output
```

Table 7 pairs the two arms by training seed and expresses the differences and intervals in percentage points. Its t-tests and signed-rank tests use the paired differences. Cliff's delta compares the two score distributions across all pairs. The CSV reports raw p-values. The primary Holm-adjusted p-values for H2 and the H3 follow-up are in [`results.json`](results/results.json).

The Dockerfile provides an alternative. From the repository root, run:

```sh
docker build -t offline-xai-audit .
docker run --rm -v /path/to/datasets:/inputs:ro -v /path/to/private-cache:/work -v /path/to/results:/output offline-xai-audit --data /inputs --private-work /work --output /output
```

The original inputs and regenerated cohorts stay in private directories.

## Scope

[Protocol](protocol.md) records the studies and decision rules. The external test is a fixed benchmark sample. Time-block resampling measures variation within that sample. The H3 follow-up compares global TreeSHAP and LimeBase rankings under tree-path masking on the Friday data previously used for the surrogate score-agreement analysis. Manual review of 20 pilot and 100 main observations (50 per held-out cohort, 10 per pilot subset) confirmed agreement with the automated checks. Expert ratings have yet to be collected. See [EXPERT_REVIEW.md](EXPERT_REVIEW.md) for the rating protocol and agreement calculation.

The local review sheets were designed for recording decisions in the private working directory.

See [LICENSE-CODE.txt](LICENSE-CODE.txt) for original scripts, [DATA_SOURCES.md](DATA_SOURCES.md) for the original data and [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for replay details.

## Supplementary rank comparison

The follow-up audit compares TreeSHAP with grouped permutation importance for 12 model fits on the same 128 held-out source rows. The procedure reports median Spearman and top-five Jaccard agreement. See `results/ranking_audit.json` and `results/ranking_audit_by_seed.csv`. This is a retrospective diagnostic. The original experiment is documented in `protocol.md`.
