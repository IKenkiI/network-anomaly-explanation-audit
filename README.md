# Topic 15 — Offline network-classifier explanation audit

This package evaluates supervised random forests on archived flow tables. It contains no trained model, endpoint identifiers, packet payloads, example traffic or live testing workflow.

## Input files

Keep these five files in a private directory. The dataset sources and terms are documented in [DATA_SOURCES.md](DATA_SOURCES.md). The precise hashes and pinned download URLs are in `input_manifest.json`. Run `python -B download_inputs.py /path/to/datasets` to download or verify all five files. Original data remain under their providers' terms.

- `CICIDS2017_improved.zip`
- `UNSW-NB15_1.csv`, `UNSW-NB15_2.csv`, `UNSW-NB15_3.csv`, `UNSW-NB15_4.csv`

## Reproduce

Use Python 3.12 and install the versions in `requirements.txt`. Then run this command from the repository directory, supplying your data folder and an empty private working directory.

```sh
python -B run_all.py --data /path/to/datasets --private-work /path/to/private-cache --output ./results
```

Allow several minutes and about 3 GB of free storage on an Apple-silicon or equivalent workstation. The original run used an Apple M1 Pro with 16 GB memory. For the 80-case pilot, append `--pilot`. To reuse the already generated private cohorts, append `--reuse-cohorts`. The main command writes the main results, a table, a figure and the supplementary rank comparison. The UTC run timestamp varies on reruns. CPU and library differences can affect floating-point details.

The Dockerfile provides an alternative. From the repository root, run:

```sh
docker build -t offline-xai-audit .
docker run --rm -v /path/to/datasets:/inputs:ro -v /path/to/private-cache:/work -v /path/to/results:/output offline-xai-audit --data /inputs --private-work /work --output /output
```

The original inputs and regenerated cohorts stay in private directories.

## Scope

[Protocol](protocol.md) records the studies and decision rules. The title-page topic number follows the heading inside the assignment document. The external test is a fixed benchmark sample; resampling gives an uncertainty check over time blocks and does not measure variation across deployed networks. The explanation comparison uses the LIME regression component on observed neighbors. The H3 insertion and deletion curves progressively reveal or mask logical feature groups in the frozen forest. A separate surrogate analysis reports score recovery. The author reported agreement with the automated checks for the planned manual review of 20 pilot and 100 main observations. Expert ratings have yet to be collected. See [EXPERT_REVIEW.md](EXPERT_REVIEW.md) for the rating protocol and agreement calculation.

The `review_form.csv` selects 50 positions from each held-out cohort for independent manual assessment. Positions are one-based in the regenerated private cohort files. Leave these records in their private working directory. The pilot review uses the first ten positions in each pilot subset in `pilot_review_form.csv`. Both sheets are blank templates for recording individual decisions. The confirmation above is a summary of the author’s review.

The tables, plots and source notes can be inspected without rerunning model training. See [LICENSE-CODE.txt](LICENSE-CODE.txt) for original scripts and [DATA_SOURCES.md](DATA_SOURCES.md) for the original data.

## Supplementary rank comparison and literature checks

The follow-up audit compares TreeSHAP with grouped permutation importance for 12 model fits on the same 128 held-out source rows. The procedure reports median Spearman and top-five Jaccard agreement. See `results/ranking_audit.json` and `results/ranking_audit_by_seed.csv`. This is a retrospective diagnostic. The original experiment is documented in `protocol.md`.

The current article includes 43 references. `citation_map.csv` maps article numbers to the original source IDs. `full_text_checks.json` records the targeted methods and results review. Three sources were removed after a full-text access check. For source IDs 4 and 40, see the evidence limits noted in that file. `crossref_checks.csv` records registry queries and title, author and year checks. The two H3 methodology additions use official publications without a listed DOI.
