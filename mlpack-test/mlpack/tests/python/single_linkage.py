"""scikit-learn's side of single-linkage-twin-test.rkt."""

from sklearn.cluster import AgglomerativeClustering
from twin import answer, data


def fit(request):
    asked = {
        key: None if value is False else value
        for key, value in request["params"].items()
    }
    model = AgglomerativeClustering(
        linkage="single",
        n_clusters=asked["n-clusters"],
        distance_threshold=asked["distance-threshold"],
        compute_distances=True,
    ).fit(data(request["data"]))
    return {
        "labels": model.labels_.tolist(),
        "children": model.children_.tolist(),
        "distances": model.distances_.tolist(),
    }


def params(_request):
    return AgglomerativeClustering().get_params()


if __name__ == "__main__":
    answer(fit, params)
