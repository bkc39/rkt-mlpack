"""scikit-learn's side of decision-tree-twin-test.rkt."""

from fractions import Fraction

import numpy
from sklearn.datasets import load_digits
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from twin import answer

MODELS = {"classify": DecisionTreeClassifier, "regress": DecisionTreeRegressor}


def single(values):
    """scikit-learn rounds X to float32, so the twins are given such values."""
    return numpy.asarray(values, dtype=numpy.float32).astype(float)


def made_up(name, task):
    rng = numpy.random.default_rng(0)
    if name == "alternating":
        x = numpy.arange(500.0).reshape(-1, 1)
        return x, numpy.arange(500) % 2, x + 0.5
    if name == "line":
        x = single(rng.normal(size=(300, 1)))
        noise = rng.normal(size=300)
        if task == "classify":
            y = (numpy.sin(3 * x[:, 0]) + 0.5 * noise > 0).astype(int) + (x[:, 0] > 1)
        else:
            y = numpy.sin(3 * x[:, 0]) + 0.3 * noise
        return x, y, single(rng.normal(size=(100, 1)))
    x = single(rng.normal(size=(600, 6)))
    direction = rng.normal(size=6)
    noise = rng.normal(size=600)
    if task == "classify":
        y = (x @ direction + 0.5 * noise > 0).astype(int)
    else:
        y = x @ direction + noise
    return x, y, single(rng.normal(size=(100, 6)))


def digits():
    """Every third row is held out."""
    loaded = load_digits()
    held = numpy.arange(len(loaded.data)) % 3 == 0
    return (
        loaded.data[~held],
        loaded.target[~held],
        loaded.data[held],
        loaded.target[held],
    )


def split(request):
    """X, y, weights or None, and the rows to predict."""
    name, task = request["data"], request["task"]
    if name == "digits":
        x, y, z, _ = digits()
    else:
        x, y, z = made_up(name, task)
    weights = None
    if request.get("weights") == "grid":
        rng = numpy.random.default_rng(1)
        weights = rng.integers(32, 129, size=len(x)) / 64
        weights[rng.random(len(x)) < 0.1] = 0
    return x, y, weights, z


def rows_and_labels(request):
    x, y, weights, z = split(request)
    return {
        "X": x.tolist(),
        "y": y.tolist(),
        "weights": None if weights is None else weights.tolist(),
        "queries": z.tolist(),
    }


def child_impurities(criterion, ys, ws, classes):
    """For each place after the first row, the sum over the two sides of
    weight times impurity: exact for gini, whose weights are 1/64 units."""
    n = len(ys)
    if criterion == "gini":
        units = [round(float(w) * 64) for w in ws]
        total = [sum(u for u, y in zip(units, ys) if y == c) for c in classes]
        left = [0] * len(classes)
        out = []
        for p in range(1, n):
            left[classes.index(ys[p - 1])] += units[p - 1]
            sides = [left, [t - l for t, l in zip(total, left)]]
            out.append(
                sum(
                    Fraction(sum(s)) - Fraction(sum(c * c for c in s), sum(s))
                    for s in sides
                )
            )
        return out
    out = []
    for p in range(1, n):
        value = 0.0
        for y, w in ((ys[:p], ws[:p]), (ys[p:], ws[p:])):
            total = w.sum()
            if criterion == "entropy":
                shares = numpy.array([w[y == c].sum() for c in classes]) / total
                shares = shares[shares > 0]
                value -= total * (shares * numpy.log2(shares)).sum()
            else:
                mean = (w * y).sum() / total
                value += (w * (y - mean) ** 2).sum()
        out.append(value)
    return out


def has_margin(criterion, x, y, w, rows, min_leaf, classes):
    """Whether the best split of these rows beats every other by more than
    1e-9 of itself."""
    candidates = []
    for column in range(x.shape[1]):
        order = numpy.argsort(x[rows, column], kind="stable")
        xs, ys, ws = x[rows, column][order], y[rows][order], w[rows][order]
        impurities = child_impurities(criterion, ys, ws, classes)
        for p in range(min_leaf, len(rows) - min_leaf + 1):
            if xs[p - 1] != xs[p]:
                candidates.append(impurities[p - 1])
    if len(candidates) < 2:
        return True
    best, second = sorted(candidates)[:2]
    return float(second - best) > 1e-9 * max(abs(float(best)), 1e-300)


def tree(request):
    x, y, weights, z = split(request)
    criterion = request["criterion"]
    model = MODELS[request["task"]](
        criterion=criterion,
        max_depth=request["max_depth"],
        min_samples_leaf=request["min_samples_leaf"],
        random_state=0,
    ).fit(x, y, sample_weight=weights)
    t = model.tree_
    w = numpy.ones(len(x)) if weights is None else weights
    kept = w > 0
    classes = sorted(set(y.tolist())) if request["task"] == "classify" else None
    path = model.decision_path(x).toarray().astype(bool)
    margin = request["data"] == "digits" or all(
        has_margin(
            criterion,
            x[kept],
            y[kept],
            w[kept],
            numpy.nonzero(path[kept][:, node])[0],
            request["min_samples_leaf"],
            classes,
        )
        for node in range(t.node_count)
        if t.children_left[node] != -1
    )
    found = {
        "feature": t.feature.tolist(),
        "threshold": t.threshold.tolist(),
        "children_left": t.children_left.tolist(),
        "children_right": t.children_right.tolist(),
        "n_node_samples": t.n_node_samples.tolist(),
        "weighted_n_node_samples": t.weighted_n_node_samples.tolist(),
        "impurity": t.impurity.tolist(),
        "feature_importances": model.feature_importances_.tolist(),
        "value": t.value.reshape(t.node_count, -1).tolist(),
        "predict": model.predict(z).tolist(),
        "train_predict": model.predict(x).tolist(),
        "margin": margin,
    }
    if request["task"] == "classify":
        found["predict_proba"] = model.predict_proba(z).tolist()
    if request["data"] == "digits":
        held = digits()[3]
        found["heldout_labels"] = held.tolist()
        found["heldout_accuracy"] = min(
            DecisionTreeClassifier(random_state=seed).fit(x, y).score(z, held)
            for seed in range(5)
        )
    return found


def params(request):
    return MODELS[request["model"]]().get_params()


def resolved(request):
    rows, cols = request["rows"], request["cols"]
    x = numpy.random.default_rng(0).normal(size=(rows, cols))
    model = DecisionTreeClassifier(max_features=request["max_features"], max_depth=1)
    model.fit(x, numpy.arange(rows) % 2)
    # The fewer rows beside the one of its class, the better the split, so the
    # left side holds as few as min_samples_leaf allows.
    line = numpy.arange(rows)
    leaf = DecisionTreeClassifier(
        min_samples_leaf=request["min_samples_leaf"], max_depth=1
    ).fit(line.reshape(-1, 1), line == 0)
    return {
        "max_features_": int(model.max_features_),
        "min_samples_leaf": int(leaf.tree_.n_node_samples[1]),
    }


if __name__ == "__main__":
    answer(rows_and_labels, tree, params, resolved)
