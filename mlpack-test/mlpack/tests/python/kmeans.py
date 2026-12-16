"""scikit-learn's side of kmeans-twin-test.rkt: one answer per request."""

import json
import sys

import numpy
from sklearn import __version__
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits, load_iris, load_wine, make_blobs

SMALL = {"repeats": [0, 0, 0, 5], "line": [0, 1, 1.25, 3, 50]}


def data(name):
    if name in SMALL:
        return numpy.array(SMALL[name], dtype=float).reshape(-1, 1)
    if name == "blobs":
        return make_blobs(n_samples=3000, n_features=10, centers=12, random_state=0)[0]
    return {"digits": load_digits, "iris": load_iris, "wine": load_wine}[name]().data


def rows(request):
    return {"rows": data(request["data"]).tolist()}


def fit(request):
    x = data(request["data"])
    init = numpy.array(request["init"])
    model = KMeans(n_clusters=len(init), init=init, n_init=1, tol=request["tol"]).fit(x)
    return {
        "centroids": model.cluster_centers_.tolist(),
        "labels": model.labels_.tolist(),
        "inertia": model.inertia_,
        "n-iter": model.n_iter_,
        "predict": model.predict(x[::-1]).tolist(),
        "transform": model.transform(x[:20]).tolist(),
        "score": model.score(x),
    }


def inertias(request):
    x = data(request["data"])
    return {
        "inertias": [
            KMeans(
                n_clusters=request["n-clusters"],
                init=request["init"],
                n_init=1,
                random_state=seed,
            )
            .fit(x)
            .inertia_
            for seed in range(request["seeds"])
        ]
    }


def params(_request):
    return KMeans().get_params()


def version(_request):
    return {"version": __version__}


ANSWERS = {f.__name__: f for f in (rows, fit, inertias, params, version)}

if __name__ == "__main__":
    requests = json.load(sys.stdin)
    json.dump([ANSWERS[request["ask"]](request) for request in requests], sys.stdout)
