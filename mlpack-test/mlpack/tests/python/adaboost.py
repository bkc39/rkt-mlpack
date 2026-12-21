"""scikit-learn's side of adaboost-twin-test.rkt."""

import numpy
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from twin import answer


def single(values):
    """scikit-learn rounds X to float32, so the twins are given such values."""
    return numpy.asarray(values, dtype=numpy.float32).astype(float)


def split(name):
    """Rows to fit, their labels, rows to predict and theirs."""
    if name == "six":
        x = numpy.arange(6.0).reshape(-1, 1)
        y = numpy.array([0, 0, 0, 1, 1, 0])
        return x, y, x, y
    if name == "cancer":
        x, y = load_breast_cancer(return_X_y=True)
    else:
        x, y = make_classification(2000, 10, n_informative=5, random_state=0)
    x = single(x)
    held = numpy.arange(len(x)) % 4 == 0
    return x[~held], y[~held], x[held], y[held]


def rows_and_labels(request):
    x, y, z, truth = split(request["data"])
    return {
        "X": x.tolist(),
        "y": y.tolist(),
        "queries": z.tolist(),
        "truth": truth.tolist(),
    }


def boost(request):
    x, y, z, _ = split(request["data"])
    tree = DecisionTreeClassifier(
        max_depth=request["max_depth"], criterion=request["criterion"]
    )
    model = AdaBoostClassifier(
        tree, n_estimators=request["n_estimators"], random_state=0
    ).fit(x, y)
    kept = len(model.estimators_)
    return {
        "weights": model.estimator_weights_[:kept].tolist(),
        "padding": model.estimator_weights_[kept:].tolist(),
        "predict_proba": model.predict_proba(z).tolist(),
        "predict": model.predict(z).tolist(),
    }


def params(_request):
    model = AdaBoostClassifier().fit([[0.0], [1.0], [2.0]], [0, 1, 0])
    tree = model.estimator_.get_params()
    return {
        "n_estimators": model.n_estimators,
        "criterion": tree["criterion"],
        "max_depth": tree["max_depth"],
        "min_samples_leaf": tree["min_samples_leaf"],
    }


if __name__ == "__main__":
    answer(rows_and_labels, boost, params)
