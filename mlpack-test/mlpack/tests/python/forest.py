"""scikit-learn's side of forest-twin-test.rkt."""

import numpy
from sklearn.datasets import load_digits, make_classification, make_friedman1
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from twin import answer

MODELS = {
    "random-forest-classifier": RandomForestClassifier,
    "extra-trees-classifier": ExtraTreesClassifier,
    "random-forest-regressor": RandomForestRegressor,
    "extra-trees-regressor": ExtraTreesRegressor,
}


def split(name):
    """Rows to fit, their labels, rows to score and theirs."""
    if name == "digits":
        loaded = load_digits()
        held = numpy.arange(len(loaded.data)) % 3 == 0
        x, y = loaded.data, loaded.target
        return x[~held], y[~held], x[held], y[held]
    if name == "classes4000":
        x, y = make_classification(
            4000, 20, n_informative=10, n_classes=3, random_state=0
        )
    else:
        x, y = make_friedman1(4000, noise=1.0, random_state=0)
    return x[:3000], y[:3000], x[3000:], y[3000:]


def rows_and_labels(request):
    x, y, z, truth = split(request["data"])
    return {
        "X": x.tolist(),
        "y": y.tolist(),
        "queries": z.tolist(),
        "truth": truth.tolist(),
    }


def scores(request):
    """Accuracy, or R² for a regressor, over random_state 0 to seeds - 1, and the
    mean importances of the same fits."""
    x, y, z, truth = split(request["data"])
    model = MODELS[request["model"]]
    models = [
        model(n_estimators=100, random_state=seed, n_jobs=1).fit(x, y)
        for seed in range(request["seeds"])
    ]
    per_seed = [m.score(z, truth) for m in models]
    return {
        "per_seed": per_seed,
        "mean": float(numpy.mean(per_seed)),
        "least": min(per_seed),
        "importances": numpy.mean(
            [m.feature_importances_ for m in models], axis=0
        ).tolist(),
    }


def params(request):
    return MODELS[request["model"]]().get_params()


def resolved(request):
    rows = request["rows"]
    x = numpy.random.default_rng(0).normal(size=(rows, 2))
    model = RandomForestClassifier(
        1, max_samples=request["max_samples"], random_state=0
    ).fit(x, numpy.arange(rows) % 2)
    return {
        "n_samples_bootstrap": model.estimators_[0].tree_.weighted_n_node_samples[0]
    }


if __name__ == "__main__":
    answer(rows_and_labels, scores, params, resolved)
