# Independent review of explanations

This protocol is ready for data collection. The study has no expert ratings yet.

Recruit at least two independent reviewers with intrusion-detection or security-monitoring experience. Record their relevant experience in years, with no names or contact details in the shared data. Use the same fixed set of archived, held-out cases and both explanations per case. Draw cases before viewing reviewer scores and keep both prediction classes represented. Assign a stable case ID. Replace method names with randomly ordered explanation IDs using one common mapping for all reviewers. Keep the mapping for analysis after collecting ratings.

For each case prepare the same compact context for both explanations: the model's predicted class, the behavioral field descriptions and the explanation expressed in those field categories. Remove raw addresses, ports, timestamps, model parameters and case identifiers from the data provider. Keep full-class outcomes and raw case material in private storage. Show neither the other reviewer's responses nor the automated AUC to reviewers.

Collect separate binary ratings using `expert_ratings_template.csv`. Use `1` for yes, `0` for no and a blank cell for abstention.

- `clear`: Can the reviewer state which behaviors the explanation emphasizes?
- `supported`: Is the explanation consistent with the behavior summarized on the case card?
- `useful`: Would the explanation help the reviewer decide what evidence to inspect next?

Use a different pseudonymous `reviewer_id` for each independent reviewer. One row is one reviewer rating one explanation for one case. Use the same `case_id` and `explanation_id` in each reviewer's file. Keep written comments in a separate private file.

Merge the completed CSV rows under one header. Compute nominal Krippendorff's alpha separately for each rating with `python expert_agreement.py path/to/ratings.csv`. Report the number of overlapping rated explanations, the number of reviewers, and α for each criterion. If a criterion has fewer than two overlapping items or no variation, α is undefined. Report only aggregate agreement and acceptability summaries. A rating of perceived usefulness does not measure calibrated reliance in a real analyst decision.

The coefficient follows [Krippendorff’s reliability calculation](https://www.asc.upenn.edu/sites/default/files/2021-03/Computing%20Krippendorff%27s%20Alpha-Reliability.pdf).
