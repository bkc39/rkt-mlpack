"""scikit-learn's side of kneighbors-twin-test.rkt."""

import numpy
from sklearn.datasets import load_digits, load_iris, load_wine
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from twin import answer

LOADERS = {"digits": load_digits, "iris": load_iris, "wine": load_wine}


def split(request):
    """Every third row is a query. The rest are fitted."""
    loaded = LOADERS[request["data"]]()
    queries = numpy.arange(len(loaded.data)) % 3 == 0
    return loaded.data[~queries], loaded.target[~queries], loaded.data[queries]


def rows_and_labels(request):
    x, y, queries = split(request)
    return {"X": x.tolist(), "y": y.tolist(), "queries": queries.tolist()}


def options(request):
    return {
        "n_neighbors": request["n-neighbors"],
        "weights": request["weights"],
        "metric": request["metric"],
    }


def decided(model, queries):
    """Whether the last neighbour is nearer than the first that is left out."""
    count = model.n_neighbors
    distances, _ = model.kneighbors(queries, n_neighbors=count + 1)
    return (distances[:, count] > distances[:, count - 1] + 1e-9).tolist()


def classify(request):
    x, y, queries = split(request)
    model = KNeighborsClassifier(**options(request)).fit(x, y)
    return {
        "shares": model.predict_proba(queries).tolist(),
        "labels": model.predict(queries).tolist(),
        "decided": decided(model, queries),
    }


def regress(request):
    x, _, queries = split(request)
    model = KNeighborsRegressor(**options(request)).fit(x, x[:, :2])
    return {
        "predictions": model.predict(queries).tolist(),
        "decided": decided(model, queries),
    }


def params(request):
    model = {"classifier": KNeighborsClassifier, "regressor": KNeighborsRegressor}
    return model[request["model"]]().get_params()


if __name__ == "__main__":
    answer(rows_and_labels, classify, regress, params)
