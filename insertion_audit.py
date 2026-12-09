"""Aggregate insertion/deletion audit for a fixed offline evaluation forest."""

import numpy as np
from numba import njit


@njit
def _path_values(inputs, visible, left, right, feature, threshold, mass, positive):
    """Use observed branches for visible columns and integrate out the others."""
    result = np.empty(len(inputs), dtype=np.float64)
    nodes = np.empty(len(left), dtype=np.int64)
    weights = np.empty(len(left), dtype=np.float64)
    for row in range(len(inputs)):
        nodes[0], weights[0] = 0, 1.0
        size = 1
        value = 0.0
        while size:
            size -= 1
            node, weight = nodes[size], weights[size]
            if left[node] < 0:
                value += weight * positive[node]
            elif visible[feature[node]]:
                column = feature[node]
                child = left[node] if inputs[row, column] <= threshold[node] else right[node]
                nodes[size], weights[size] = child, weight
                size += 1
            else:
                l_child, r_child = left[node], right[node]
                fraction_left = mass[l_child] / (mass[l_child] + mass[r_child])
                nodes[size], weights[size] = l_child, weight * fraction_left
                nodes[size + 1], weights[size + 1] = r_child, weight * (1 - fraction_left)
                size += 2
        result[row] = value
    return result


def evaluate_curves(model, inputs, groups, orders, blocks, seed, paired_blocks):
    """Score globally ranked logical groups without creating altered flow rows."""
    inputs = np.ascontiguousarray(inputs, dtype=np.float32)
    trees = [tree.tree_ for tree in model.estimators_]
    tree_arrays = []
    for tree in trees:
        values = tree.value[:, 0, :]
        positive = values[:, 1] / values.sum(axis=1)
        tree_arrays.append((tree.children_left, tree.children_right, tree.feature,
                            tree.threshold, tree.weighted_n_node_samples, positive))
    full = model.predict_proba(inputs)
    use_positive = full.argmax(axis=1) == 1
    all_groups = frozenset(groups)
    score_cache = {}

    def evaluate_subset(subset):
        if subset not in score_cache:
            visible = np.zeros(inputs.shape[1], dtype=np.bool_)
            for group in subset:
                visible[groups[group]] = True
            result = np.zeros(len(inputs))
            for tree_args in tree_arrays:
                result += _path_values(inputs, visible, *tree_args)
            score_cache[subset] = result / len(trees)
        return score_cache[subset]

    full_error = float(np.max(np.abs(evaluate_subset(all_groups) - full[:, 1])))
    empty = evaluate_subset(frozenset())
    expected_empty = np.mean([tree_args[-1][0] for tree_args in tree_arrays])
    empty_error = float(np.max(np.abs(empty - expected_empty)))
    if max(full_error, empty_error) > 1e-10:
        raise ValueError('Insertion audit endpoint validation failed')

    curves = {'insertion': {}, 'deletion': {}}
    areas = {'insertion': {}, 'deletion': {}}
    for method, order in orders.items():
        if len(order) != len(all_groups) or set(order) != all_groups:
            raise ValueError('Each ranking must contain every feature group exactly once')
        prefixes = [frozenset(order[:k]) for k in range(len(order) + 1)]
        for direction, subsets in (
            ('insertion', prefixes),
            ('deletion', [all_groups - subset for subset in prefixes]),
        ):
            values = np.stack([evaluate_subset(subset) for subset in subsets], axis=1)
            confidence = np.where(use_positive[:, None], values, 1 - values)
            curves[direction][method] = confidence.mean(axis=0).tolist()
            areas[direction][method] = np.trapezoid(confidence, dx=1 / len(groups), axis=1)

    results = {}
    for i, direction in enumerate(curves):
        auc = areas[direction]
        delta = auc['shap'] - auc['lime']
        results[direction] = {
            'mean_auc': {name: float(values.mean()) for name, values in auc.items()},
            'shap_minus_lime': float(delta.mean()),
            'paired_blocks': paired_blocks(delta, blocks, seed + i),
            'mean_curves': curves[direction],
        }
    return {'n': len(inputs), 'groups': len(groups), 'max_full_error': full_error,
            'max_empty_error': empty_error, **results}
