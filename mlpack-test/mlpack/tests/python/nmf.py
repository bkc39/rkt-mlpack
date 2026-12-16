"""scikit-learn's side of nmf-twin-test.rkt."""

import warnings

import numpy
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning
from twin import answer, data

# Many requests stop at a number of iterations.
warnings.simplefilter("ignore", ConvergenceWarning)


# scikit-learn updates the scores first and mlpack the components, so this
# factorizes the transpose, which swaps them.
def fit(request):
    x = data(request["data"])
    model = NMF(
        n_components=len(request["components"]),
        init="custom",
        solver="mu",
        beta_loss=request["beta-loss"],
        tol=request["tol"],
        max_iter=request["max-iter"],
    )
    components = model.fit_transform(
        numpy.asfortranarray(x.T),
        W=numpy.array(request["components"], order="C").T.copy(),
        H=numpy.array(request["scores"]).T.copy(),
    )
    return {
        "components": components.T.tolist(),
        "scores": model.components_.T.tolist(),
        "reconstruction-err": float(model.reconstruction_err_),
        "n-iter": model.n_iter_,
    }


def error(request):
    model = NMF(n_components=10, init="random", solver="mu", random_state=0)
    return float(model.fit(data(request["data"])).reconstruction_err_)


def params(_request):
    return NMF().get_params()


if __name__ == "__main__":
    answer(fit, error, params)
