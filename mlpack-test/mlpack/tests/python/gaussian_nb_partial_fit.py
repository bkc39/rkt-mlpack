"""scikit-learn's side of gaussian-nb-partial-fit-twin-test.rkt."""

import numpy
from kneighbors import rows_and_labels
from sklearn.naive_bayes import GaussianNB
from twin import answer


def arranged(request):
    """The rows, labels, weights and queries, in the order the request names."""
    loaded = rows_and_labels({"data": request["data"]})
    x, y = numpy.array(loaded["X"]), numpy.array(loaded["y"])
    random = numpy.random.RandomState(0)
    if request["order"] == "shuffled":
        moved = random.permutation(len(x))
        x, y = x[moved], y[moved]
    weights = numpy.round(random.uniform(0.1, 3, len(x)), 3)
    return x, y, weights if request["weighted"] else None, loaded["queries"]


def ends(request, rows):
    """Where 2, 4 or about rows / 10 batches end."""
    cuts = {
        2: [rows // 2],
        4: [rows // 4, rows // 4 + 1, rows // 2],
        "tens": [10 * i for i in range(3, rows // 10)],
    }
    return [*cuts[request["batches"]], rows]


def batches(request):
    x, y, weights, queries = arranged(request)
    return {
        "X": x.tolist(),
        "y": y.tolist(),
        "weights": None if weights is None else weights.tolist(),
        "queries": queries,
        "ends": ends(request, len(x)),
    }


def state(model):
    seen = model.class_count_ > 0
    return {
        "classes": model.classes_[seen].tolist(),
        "class-count": model.class_count_[seen].tolist(),
        "class-prior": model.class_prior_[seen].tolist(),
        "theta": model.theta_[seen].tolist(),
        "var": model.var_[seen].tolist(),
        "epsilon": float(model.epsilon_),
    }


def whole(request):
    x, y, weights, _ = arranged(request)
    model = GaussianNB(var_smoothing=request["var-smoothing"])
    return model.fit(x, y, sample_weight=weights)


def fitted(request):
    """One fit of all rows."""
    model = whole(request)
    x, _, _, queries = arranged(request)
    return state(model) | {
        "probabilities": model.predict_proba(queries).tolist(),
        "labels": model.predict(x).tolist(),
    }


def continued(request):
    """The state of partial_fit after each batch."""
    x, y, weights, _ = arranged(request)
    model = GaussianNB(var_smoothing=request["var-smoothing"])
    states, start = [], 0
    for end in ends(request, len(x)):
        batch = slice(start, end)
        model.partial_fit(
            x[batch],
            y[batch],
            classes=numpy.unique(y),
            sample_weight=None if weights is None else weights[batch],
        )
        states.append(state(model))
        start = end
    return states


if __name__ == "__main__":
    answer(batches, fitted, continued)
