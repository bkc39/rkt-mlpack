"""scikit-learn's side of dbscan-twin-test.rkt."""

import numpy
from sklearn.cluster import DBSCAN
from twin import answer, data


def fit(request):
    x = data(request["data"])
    # From 0 to 3, and different for neighbouring rows.
    weight = 7 * numpy.arange(len(x)) ** 2 % 4 if request["weighted"] else None
    model = DBSCAN(eps=request["eps"], min_samples=request["min-samples"])
    model.fit(x, sample_weight=weight)
    return {
        "sample-weight": weight.tolist() if request["weighted"] else None,
        "labels": model.labels_.tolist(),
        "core": model.core_sample_indices_.tolist(),
    }


def params(_request):
    return DBSCAN().get_params()


if __name__ == "__main__":
    answer(fit, params)
