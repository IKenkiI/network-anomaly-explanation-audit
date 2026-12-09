"""Report nominal Krippendorff alpha from independent paired ratings."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

CRITERIA = ('clear', 'supported', 'useful')
KEY_FIELDS = ('case_id', 'explanation_id', 'reviewer_id')


def agreement(rows, criterion):
    by_explanation = defaultdict(list)
    for row in rows:
        if row[criterion]:
            key = row['case_id'], row['explanation_id']
            by_explanation[key].append((row['reviewer_id'], int(row[criterion])))
    matched = [ratings for ratings in by_explanation.values() if len(ratings) >= 2]
    marginal = Counter(label for ratings in matched for _, label in ratings)
    n = marginal.total()
    reviewers = {reviewer for ratings in matched for reviewer, _ in ratings}
    observed = sum(
        2 * sum(value == 0 for _, value in ratings) * sum(value == 1 for _, value in ratings)
        / (len(ratings) - 1) for ratings in matched
    )
    expected = 2 * marginal[0] * marginal[1] / (n - 1) if n > 1 else 0.0
    alpha = 1 - observed / expected if len(matched) >= 2 and expected else None
    return {'items': len(matched), 'reviewers': len(reviewers), 'ratings': n,
            'yes_fraction': marginal[1] / n if n else None, 'alpha': alpha}


def read_ratings(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        if not set(KEY_FIELDS + CRITERIA).issubset(reader.fieldnames or []):
            raise ValueError('Use the fields in expert_ratings_template.csv')
        rows, seen = [], set()
        for line, entry in enumerate(reader, 2):
            row = {field: (entry[field] or '').strip() for field in KEY_FIELDS + CRITERIA}
            key = tuple(row[field] for field in KEY_FIELDS)
            if not all(key) or key in seen:
                raise ValueError(f'Missing or duplicate rating identity at line {line}')
            if any(row[field] not in {'', '0', '1'} for field in CRITERIA):
                raise ValueError(f'Ratings must be 0, 1, or blank at line {line}')
            seen.add(key)
            rows.append(row)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ratings', type=Path)
    args = parser.parse_args()
    rows = read_ratings(args.ratings)
    if not rows:
        parser.error('The CSV has no expert ratings')
    print(json.dumps({field: agreement(rows, field) for field in CRITERIA}, indent=2))
