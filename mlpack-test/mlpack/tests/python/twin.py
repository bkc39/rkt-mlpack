"""Data sets, and the loop that gives one answer per request."""

import json
import sys

import numpy
from sklearn import __version__
from sklearn.datasets import load_digits, load_iris, load_wine, make_blobs, make_moons

SMALL = {"repeats": [0, 0, 0, 5], "line": [0, 1, 1.25, 3, 50]}


def data(name):
    if name in SMALL:
        return numpy.array(SMALL[name], dtype=float).reshape(-1, 1)
    if name == "blobs":
        return make_blobs(n_samples=3000, n_features=10, centers=12, random_state=0)[0]
    if name == "wide":
        return load_digits().data[:40]
    if name == "moons":
        return make_moons(n_samples=1000, noise=0.08, random_state=0)[0]
    return {"digits": load_digits, "iris": load_iris, "wine": load_wine}[name]().data


def rows(request):
    return {"rows": data(request["data"]).tolist()}


def version(_request):
    return {"version": __version__}


def answer(*functions):
    answers = {f.__name__: f for f in (rows, version, *functions)}
    requests = json.load(sys.stdin)
    json.dump([answers[request["ask"]](request) for request in requests], sys.stdout)
