"""scikit-learn's side of mean-shift-twin-test.rkt."""

from sklearn.cluster import MeanShift, estimate_bandwidth
from twin import answer, data


def fit(request):
    x = data(request["data"])
    asked = request["params"]
    model = MeanShift(
        bandwidth=asked["bandwidth"] or None,
        seeds=x[: request["n-seeds"]] if request["n-seeds"] else None,
        bin_seeding=asked["bin-seeding"],
        min_bin_freq=asked["min-bin-freq"],
        cluster_all=asked["cluster-all"],
        max_iter=asked["max-iter"],
    ).fit(x)
    return {
        "centroids": model.cluster_centers_.tolist(),
        "labels": model.labels_.tolist(),
        "n-iter": int(model.n_iter_),
        "predict": model.predict(x[::-1]).tolist(),
    }


def bandwidth(request):
    return {
        "bandwidth": estimate_bandwidth(
            data(request["data"]), quantile=request["quantile"]
        )
    }


def params(_request):
    return MeanShift().get_params()


if __name__ == "__main__":
    answer(fit, bandwidth, params)
