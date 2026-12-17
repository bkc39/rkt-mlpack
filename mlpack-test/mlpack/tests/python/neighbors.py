"""scikit-learn's side of nearest-neighbors-twin-test.rkt."""

from sklearn.neighbors import NearestNeighbors
from twin import answer, data


def kneighbors(request):
    x = data(request["data"])
    model = NearestNeighbors(
        n_neighbors=request["n-neighbors"], metric=request["metric"]
    ).fit(x)
    queries = x[::-3] + 0.25 if request["queries"] else None
    distances, indices = model.kneighbors(queries)
    return {
        "queries": queries.tolist() if request["queries"] else None,
        "distances": distances.tolist(),
        "indices": indices.tolist(),
    }


def params(_request):
    return NearestNeighbors().get_params()


if __name__ == "__main__":
    answer(kneighbors, params)
