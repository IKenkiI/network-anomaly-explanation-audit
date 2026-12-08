# Reproduction check

On 4 December 2026 the primary command was repeated from the five raw input files in a separate working directory. Input hashes, cohort sizes, H1, per-seed classifier scores and the H2 analysis matched exactly. The H3 areas changed by less than 0.000002. The Holm-adjusted p-value changed by less than 0.0005. The source bootstrap interval included zero in both runs. The archived results and manuscript use the second run. The Dockerfile was supplied as a portable recipe. The actual replay used the pinned local Python environment.

On 8 December 2026, the supplementary rank comparison was repeated using the separate working directory from the independent preparation of the five input files. Both new ranking files matched byte for byte.
