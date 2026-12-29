# Reproduction check

On 4 December 2026 the primary command was repeated from the five raw input files in a separate working directory. Input hashes, cohort sizes, H1, per-seed classifier scores and the H2 analysis matched exactly. The original surrogate score-agreement areas changed by less than 0.000002, the Holm-adjusted p-value changed by less than 0.0005, and the surrogate bootstrap interval included zero in both runs. The Dockerfile was supplied as a portable recipe. The replay used the pinned local Python environment.

On 8 December 2026, the supplementary rank comparison was repeated using the separate working directory from the independent preparation of the five input files. Both new ranking files matched byte for byte.

On 9 December 2026, all five benchmark files were retrieved again and verified against the original SHA-256 hashes and byte counts. The main command rebuilt the cohorts in a fresh directory and reproduced the original cohort counts, H1, H2 and per-seed classifier scores exactly. Both grouped-permutation outputs also matched the previous versions byte for byte. The pilot was rerun from the newly prepared cohorts. The H3 insertion/deletion output is now included in both runs. Its full and empty feature endpoints matched the forest and the training-path root prior within 3e-15 on the main holdout. Both runs used CPython 3.12.3 on Apple silicon with the pinned dependencies. The Docker recipe was included for portability.

## Manuscript figures and Table 7

On 29 December 2026, the reporting command was run in a clean Python 3.12.3 environment with the pinned requirements. It regenerated both figures and the paired transfer table from the archived `results.json`. The plotted images were embedded in the manuscript and the 56 numeric entries in Table 7 were checked against `table7.csv` at the displayed precision.

The main command was also run from the five input files verified against the manifest, with fresh cohort and output directories. It reproduced both PNGs and `table7.csv` byte for byte. Cohort sizes, per-seed classifier scores, the grouped permutation outputs, and the H3 insertion and deletion AUCs matched the archived results.
