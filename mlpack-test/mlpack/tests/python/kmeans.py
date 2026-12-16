"""scikit-learn's side of kmeans-twin-test.rkt."""

import numpy
from sklearn.cluster import KMeans
from twin import answer, data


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


if __name__ == "__main__":
    answer(fit, inertias, params)
