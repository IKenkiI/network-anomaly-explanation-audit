"""Aggregate offline evaluation with no operational detector outputs."""

from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd
import shap
from lime.lime_base import LimeBase
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from data_prep import COMMON, ID_FIELDS, RICH, SEED
from insertion_audit import evaluate_curves

SEEDS = tuple(range(15050, 15062))
TREES = 40
THREADS = 4


def encode(frame, fields):
    cats = [f for f in fields if f in ID_FIELDS + ['protocol']]
    nums = [f for f in fields if f not in cats]
    transformer = ColumnTransformer([
        ('numeric', FunctionTransformer(np.log1p), nums),
        ('categorical', OneHotEncoder(handle_unknown='ignore', max_categories=24,
                                       sparse_output=False, dtype=np.float32), cats),
    ])
    transformer.fit(frame)
    transform = lambda rows: np.asarray(transformer.transform(rows), dtype=np.float32)
    mapping = {f: [i] for i, f in enumerate(nums)}
    offset = len(nums)
    cat = transformer.named_transformers_['categorical']
    for field, levels, infrequent in zip(cats, cat.categories_, cat.infrequent_categories_, strict=True):
        width = len(levels) if infrequent is None else len(levels) - len(infrequent) + 1
        mapping[field] = list(range(offset, offset + width))
        offset += width
    assert offset == transform(frame.iloc[:1]).shape[1]
    return transform, mapping, dict(zip(cats, cat.categories_, strict=True))


def forest(train, labels, seed):
    model = RandomForestClassifier(n_estimators=TREES, max_depth=11, min_samples_leaf=10,
                                   max_features=1.0, class_weight='balanced_subsample',
                                   n_jobs=THREADS, random_state=seed)
    return model.fit(train, labels)


def metrics(labels, scores):
    return dict(accuracy=float(accuracy_score(labels, scores >= .5)),
                balanced_accuracy=float(balanced_accuracy_score(labels, scores >= .5)),
                average_precision=float(average_precision_score(labels, scores)),
                roc_auc=float(roc_auc_score(labels, scores)))


def shap_groups(model, inputs, groups):
    explainer = shap.TreeExplainer(model, feature_perturbation='tree_path_dependent')
    explanation = explainer(inputs)
    contributions = explanation.values[:, :, 1]
    base = explanation.base_values[:, 1]
    error = np.max(np.abs(base + contributions.sum(axis=1) - model.predict_proba(inputs)[:, 1]))
    return {key: np.sum(contributions[:, columns], axis=1) for key, columns in groups.items()}, float(error)


def aggregate(contributions):
    return {group: float(np.mean(np.abs(values))) for group, values in contributions.items()}


def rank(importance):
    return sorted(importance, key=lambda key: (-importance[key], key))


def stability(importances):
    groups = sorted(importances[0])
    ranks = [rank(values) for values in importances]
    vectors = [stats.rankdata([-values[key] for key in groups]) for values in importances]
    rho = [float(stats.spearmanr(a, b).statistic) for a, b in combinations(vectors, 2)
           if np.ptp(a) and np.ptp(b)]
    top = [set(r[:5]) for r in ranks]
    overlap = [len(a & b) / len(a | b) for a, b in combinations(top, 2)]
    metadata_counts = [sum(k in ID_FIELDS for k in r[:5]) for r in ranks]
    categories = {
        'source_address': 'Address metadata', 'destination_address': 'Address metadata',
        'source_port': 'Port metadata', 'destination_port': 'Port metadata',
        'duration': 'Timing', 'interarrival': 'Timing', 'packet_count': 'Packet volume',
        'protocol': 'Transport protocol', 'payload_fwd': 'Payload totals', 'payload_bwd': 'Payload totals',
        'length_variation': 'Packet size variation', 'flag_syn': 'Flag summaries', 'flag_ack': 'Flag summaries',
    }
    top_categories = Counter(categories[field] for order in top for field in order)
    return dict(runs=len(ranks), two_or_more=int(sum(n >= 2 for n in metadata_counts)),
                median_spearman=float(np.median(rho)) if rho else None,
                median_top5_jaccard=float(np.median(overlap)) if overlap else None,
                metadata_count_each=metadata_counts, top5_slots_by_category=dict(sorted(top_categories.items())))


def paired_blocks(deltas, blocks, seed):
    groups = pd.DataFrame({'block': blocks, 'delta': deltas}).groupby('block')['delta'].agg(['sum', 'size'])
    totals, counts = groups['sum'].to_numpy(), groups['size'].to_numpy()
    rng = np.random.default_rng(seed)
    n = len(groups)
    draws = rng.integers(n, size=(2000, n))
    samples = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    signs = rng.choice([-1, 1], size=(20000, n))
    p = (1 + np.sum(np.abs(signs @ totals) >= abs(totals.sum()) - 1e-12)) / (len(signs) + 1)
    return {'blocks': n, 'ci95': np.quantile(samples, [.025, .975]).tolist(), 'p_signflip': float(p)}


def paired_training(deltas):
    values = np.array(deltas)
    significance = stats.ttest_1samp(values, 0.0)
    margin = stats.t.ppf(.975, len(values)-1) * stats.sem(values)
    lo, hi = (values.mean() - margin, values.mean() + margin)
    sd = values.std(ddof=1)
    gains, losses = int((values > 0).sum()), int((values < 0).sum())
    sign_p = stats.binomtest(gains, gains + losses).pvalue if gains + losses else 1.0
    return {'mean': float(values.mean()), 'ci95': [float(lo), float(hi)],
            't': float(significance.statistic) if sd else None,
            'p': float(significance.pvalue) if sd else (0.0 if values.mean() else 1.0),
            'dz': float(values.mean()/sd) if sd else None,
            'shapiro_p': float(stats.shapiro(values).pvalue) if sd else 1.0,
            'sign_test_sensitivity': {'gains': gains, 'losses': losses, 'p': float(sign_p)}}


def lime_observed(pool, scores, anchors, anchor_scores, groups):
    scaler = StandardScaler().fit(pool)
    observed, centers = scaler.transform(pool), scaler.transform(anchors)
    nearest = NearestNeighbors(n_neighbors=min(160, len(pool)), n_jobs=THREADS).fit(observed)
    distances, indices = nearest.kneighbors(centers, return_distance=True)
    contributions = {key: [] for key in groups}
    goodness = []
    baseline = np.mean(observed, axis=0)
    for center, score, distance, neighbors in zip(centers, anchor_scores, distances, indices, strict=True):
        bandwidth = max(float(np.median(distance)), .05)
        local = LimeBase(lambda d: np.exp(-np.square(d / bandwidth)), random_state=SEED)
        x = np.concatenate([center[None, :], observed[neighbors]], axis=0)
        y = np.concatenate([[score], scores[neighbors]])[:, None]
        _, weights, fit, _ = local.explain_instance_with_data(
            x, y, np.r_[0.0, distance], label=0, num_features=x.shape[1], feature_selection='none')
        coefs = np.zeros(x.shape[1])
        for index, value in weights:
            coefs[index] = value
        for group, columns in groups.items():
            contributions[group].append(float(np.sum(coefs[columns] * (center[columns] - baseline[columns]))))
        goodness.append(fit)
    return contributions, float(np.mean(goodness))


def faithfulness(train, calibration, holdout, small=False):
    """Check explanation rankings by retraining on unchanged archived rows."""
    transform, groups, _ = encode(train, RICH)
    x = transform(train)
    teacher = forest(x, train['label'], SEEDS[0])
    teacher_train = teacher.predict_proba(x)[:, 1]
    centers = transform(calibration)
    centers_score = teacher.predict_proba(centers)[:, 1]
    shap_scores, reconstruction_error = shap_groups(teacher, centers, groups)
    pool = np.random.default_rng(SEED + 6).choice(len(x), min(len(x), 6000), replace=False)
    lime_scores, local_r2 = lime_observed(x[pool], teacher_train[pool], centers, centers_score, groups)
    orders = {'shap': rank(aggregate(shap_scores)), 'lime': rank(aggregate(lime_scores))}
    test = transform(holdout)
    true_score = teacher.predict_proba(test)[:, 1]
    scores = {(): np.clip(1 - np.abs(true_score - teacher_train.mean()), 0, 1)}
    curves = {}
    for label, order in orders.items():
        arms = [scores[()]]
        for size in range(1, len(order) + 1):
            selected = tuple(sorted(order[:size]))
            if selected not in scores:
                columns = sorted(i for feature in selected for i in groups[feature])
                regressor = RandomForestRegressor(n_estimators=12 if small else 30, max_depth=10,
                                                  min_samples_leaf=10, max_features=1.0, n_jobs=THREADS,
                                                  random_state=SEEDS[0])
                regressor.fit(x[:, columns], teacher_train)
                scores[selected] = 1 - abs(regressor.predict(test[:, columns]) - true_score)
            arms.append(scores[selected])
        curves[label] = np.stack(arms, axis=1)
    auc = {label: np.trapezoid(curve, dx=1 / len(groups), axis=1) for label, curve in curves.items()}
    delta = auc['shap'] - auc['lime']
    insertion_deletion = evaluate_curves(teacher, test, groups, orders,
                                        holdout['block'].to_numpy(), SEED + 15, paired_blocks)
    return {'n': len(holdout), 'anchors': len(calibration),
            'insertion_deletion': insertion_deletion,
            'shap_auc': float(auc['shap'].mean()), 'lime_auc': float(auc['lime'].mean()),
            'delta': float(delta.mean()), 'blocks': paired_blocks(delta, holdout['block'].to_numpy(), SEED + 7),
            'curves': {label: curve.mean(axis=0).tolist() for label, curve in curves.items()},
            'max_shap_additivity_error': reconstruction_error, 'lime_neighbourhood_fit_r2': local_r2,
            'rank_correlation': float(stats.spearmanr(
                stats.rankdata([-aggregate(shap_scores)[g] for g in groups]),
                stats.rankdata([-aggregate(lime_scores)[g] for g in groups])).statistic)}
