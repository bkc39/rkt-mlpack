"""scikit-learn's side of gaussian-mixture-twin-test.rkt."""

import warnings

import numpy
import twin
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture
from sklearn.mixture._gaussian_mixture import _estimate_gaussian_parameters

warnings.simplefilter("ignore", ConvergenceWarning)


def samples(name):
    if name == "overlapping":
        return make_blobs(3000, 10, centers=12, cluster_std=4, random_state=0)[0]
    return twin.data(name)


def rows(request):
    return {"rows": samples(request["data"]).tolist()}


def symmetric(matrices):
    return (matrices + matrices.transpose(0, 2, 1)) / 2


def started(request):
    """The model that scikit-learn's own k-means start gives. scikit-learn leaves its
    covariances asymmetric in their last bits, which a gaussian-mixture-result refuses."""
    x = samples(request["data"])
    k, kind = request["n-components"], request["covariance-type"]
    labels = KMeans(k, n_init=1, random_state=0).fit(x).labels_
    counts, means, covariances = _estimate_gaussian_parameters(
        x, numpy.eye(k)[labels], 1e-6, kind
    )
    if kind == "full":
        covariances = symmetric(covariances)
    return {
        "weights": (counts / len(x)).tolist(),
        "means": means.tolist(),
        "covariances": covariances.tolist(),
    }


def precisions(covariances, kind):
    if kind == "diag":
        return 1 / covariances
    return symmetric(numpy.linalg.inv(covariances))


def parameters(model, x):
    return {
        "weights": model.weights_.tolist(),
        "means": model.means_.tolist(),
        "covariances": model.covariances_.tolist(),
        "converged": bool(model.converged_),
        "n-iter": model.n_iter_,
        "score": model.score(x),
    }


def fitted(request):
    """One fit from the given start for each pair of tol and max_iter."""
    x = samples(request["data"])
    start, kind = request["start"], request["covariance-type"]
    answers = []
    for tol, max_iter in request["limits"]:
        model = GaussianMixture(
            len(start["weights"]),
            covariance_type=kind,
            tol=tol,
            max_iter=max_iter,
            weights_init=start["weights"],
            means_init=start["means"],
            precisions_init=precisions(numpy.array(start["covariances"]), kind),
        ).fit(x)
        answers.append(
            {
                **parameters(model, x),
                "probabilities": model.predict_proba(x).tolist(),
                "log-densities": model.score_samples(x).tolist(),
                "labels": model.predict(x).tolist(),
            }
        )
    return answers


def fitted_alone(request):
    """A fit from scikit-learn's own start, its components in order of their means."""
    x = samples(request["data"])
    k, kind = request["n-components"], request["covariance-type"]
    model = GaussianMixture(k, covariance_type=kind, random_state=0).fit(x)
    order = numpy.argsort(model.means_[:, 0])
    for name in ("weights_", "means_", "covariances_"):
        setattr(model, name, getattr(model, name)[order])
    return parameters(model, x)


def params(_request):
    return GaussianMixture().get_params()


if __name__ == "__main__":
    twin.answer(rows, started, fitted, fitted_alone, params)
