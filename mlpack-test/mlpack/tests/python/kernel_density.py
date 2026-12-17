"""scikit-learn's side of kernel-density-twin-test.rkt."""

import numpy
from sklearn.neighbors import KernelDensity, NearestNeighbors
from twin import answer, data


def densities(model, x, queries):
    """The densities' logarithms, and None for 0, of which it leaves about 1e-15."""
    logs = model.score_samples(queries).tolist()
    if model.kernel in ("gaussian", "exponential"):
        return logs
    nearest = NearestNeighbors(n_neighbors=1).fit(x).kneighbors(queries)[0][:, 0]
    return [
        log if distance < model.bandwidth_ else None
        for log, distance in zip(logs, nearest, strict=True)
    ]


def score(request):
    x = data(request["data"])
    model = KernelDensity(bandwidth=request["bandwidth"], kernel=request["kernel"]).fit(
        x
    )
    queries = numpy.vstack([x[::-3] + 0.25, x[:2] + 1000.0])
    return {
        "queries": queries.tolist(),
        "densities": densities(model, x, queries),
        "bandwidth": float(model.bandwidth_),
    }


def params(_request):
    model = KernelDensity().get_params()
    return {name: model[name] for name in ("bandwidth", "kernel", "rtol")}


if __name__ == "__main__":
    answer(score, params)
