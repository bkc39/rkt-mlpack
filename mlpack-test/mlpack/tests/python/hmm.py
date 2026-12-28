"""hmmlearn's side of hmm-twin-test.rkt and gmm-hmm-twin-test.rkt."""

import logging

import numpy
import twin
from hmmlearn.hmm import GMMHMM, CategoricalHMM, GaussianHMM
from sklearn.cluster import KMeans

# It warns there when rounding lowers a likelihood.
logging.getLogger("hmmlearn").setLevel(logging.CRITICAL)


def chain(rng, states, count, stay):
    transitions = numpy.full((states, states), (1 - stay) / (states - 1))
    numpy.fill_diagonal(transitions, stay)
    path = [int(rng.integers(states))]
    for _ in range(count - 1):
        path.append(int(rng.choice(states, p=transitions[path[-1]])))
    return numpy.array(path)


def drawn_rows(states, cols, count):
    rng = numpy.random.default_rng(states)
    path = chain(rng, states, count, 0.9)
    means = rng.normal(0, 2, (states, cols))
    factors = rng.normal(0, 0.5, (states, cols, cols)) + numpy.eye(cols)
    noise = rng.normal(size=(count, cols))
    return numpy.einsum("nij,nj->ni", factors[path], noise) + means[path]


def drawn_symbols(states, symbols, count):
    rng = numpy.random.default_rng(states)
    path = chain(rng, states, count, 0.8)
    shares = rng.dirichlet(numpy.full(symbols, 0.5), states)
    drawn = [int(rng.choice(symbols, p=shares[state])) for state in path]
    return numpy.array(drawn).reshape(-1, 1)


SAMPLES = {
    "short-sequences": lambda: drawn_rows(3, 4, 900),
    "five-states": lambda: drawn_rows(5, 2, 3000),
    "four-symbols": lambda: drawn_symbols(2, 4, 200),
    "six-symbols": lambda: drawn_symbols(3, 6, 3000),
    "thirty-symbols": lambda: drawn_symbols(6, 30, 5000),
}


def samples(name):
    return SAMPLES[name]() if name in SAMPLES else twin.data(name)


def rows(request):
    return {"rows": samples(request["data"]).tolist()}


def symmetric(matrices):
    """hmmlearn's differ in their last bits, which a result of ours refuses."""
    return (matrices + matrices.swapaxes(-1, -2)) / 2


def clusters(x, count):
    labels = KMeans(count, n_init=1, random_state=0).fit(x).labels_
    return [x[labels == cluster] for cluster in range(count)]


def emissions_of_groups(groups, kind, added):
    if kind == "diag":
        covariances = numpy.array([group.var(0) + added for group in groups])
    else:
        ridge = added * numpy.eye(groups[0].shape[1])
        covariances = symmetric(
            numpy.array([numpy.cov(group.T, bias=True) + ridge for group in groups])
        )
    return {
        "means": [group.mean(0).tolist() for group in groups],
        "covariances": covariances.tolist(),
    }


def mixtures_from_clusters(x, states, count, kind):
    """With less on the variances, hmmlearn refuses some fits of three components."""
    made = {"weights": [], "means": [], "covariances": []}
    for rows in clusters(x, states):
        groups = clusters(rows, count)
        made["weights"].append([len(group) / len(rows) for group in groups])
        for key, value in emissions_of_groups(groups, kind, 0.1).items():
            made[key].append(value)
    return made


def started(request):
    states, kind = request["n-components"], request["kind"]
    rng = numpy.random.default_rng(0)

    def shares(columns, count=None):
        return rng.dirichlet(numpy.ones(columns), count) / 2 + 0.5 / columns

    start = {
        "startprob": shares(states).tolist(),
        "transmat": shares(states, states).tolist(),
    }
    if kind == "categorical":
        emissions = {"emissionprob": shares(request["n-features"], states).tolist()}
    elif "n-mix" in request:
        x = samples(request["data"])
        emissions = mixtures_from_clusters(x, states, request["n-mix"], kind)
    else:
        groups = clusters(samples(request["data"]), states)
        emissions = emissions_of_groups(groups, kind, 1e-3)
    return start | emissions


class GivenMixtures(GMMHMM):
    """hmmlearn clusters the rows ten times over even when its start is given."""

    def _init(self, X, lengths=None):
        pass


def model_of(request, start, tol, steps):
    kind, states = request["kind"], request["n-components"]
    # At 0 it still stops where rounding lowers the likelihood.
    tol = tol or -numpy.inf
    common = {"n_iter": steps, "tol": tol, "init_params": ""}
    if kind == "categorical":
        model = CategoricalHMM(states, n_features=request["n-features"], **common)
        model.emissionprob_ = numpy.array(start["emissionprob"])
    elif "n-mix" in request:
        model = GivenMixtures(states, request["n-mix"], covariance_type=kind, **common)
        model.weights_ = numpy.array(start["weights"])
        model.means_ = numpy.array(start["means"])
        model.covars_ = numpy.array(start["covariances"])
        model.n_features = model.means_.shape[-1]
    else:
        model = GaussianHMM(
            states,
            covariance_type=kind,
            covars_prior=0,
            covars_weight=1 if kind == "diag" else 0,
            **common,
        )
        model.means_ = numpy.array(start["means"])
        # The setter of covars_ reads it.
        model.n_features = model.means_.shape[1]
        model.covars_ = numpy.array(start["covariances"])
    model.startprob_ = numpy.array(start["startprob"])
    model.transmat_ = numpy.array(start["transmat"])
    return model


def parameters(model, kind):
    common = {
        "startprob": model.startprob_.tolist(),
        "transmat": model.transmat_.tolist(),
    }
    if kind == "categorical":
        return common | {"emissionprob": model.emissionprob_.tolist()}
    covariances = model.covars_
    if kind == "diag":
        covariances = numpy.array([numpy.diag(matrix) for matrix in covariances])
    else:
        covariances = symmetric(covariances)
    return common | {
        "means": model.means_.tolist(),
        "covariances": covariances.tolist(),
    }


def stopped_by_tol(model):
    """hmmlearn's own converged_ is true at the limit too."""
    history = list(model.monitor_.history)
    return len(history) > 1 and history[-1] - history[-2] < model.tol


def fitted(request):
    """One fit from the given start for each pair of tol and n_iter."""
    x, lengths = samples(request["data"]), request["lengths"]
    answers = []
    for tol, steps in request["limits"]:
        model = model_of(request, request["start"], tol, steps).fit(x, lengths)
        answers.append(
            parameters(model, request["kind"])
            | {"n-iter": model.monitor_.iter, "converged": bool(stopped_by_tol(model))}
        )
    return answers


def stepped(request):
    """The model after each number of steps, from the given start."""
    x, lengths = samples(request["data"]), request["lengths"]
    model, answers = request["start"], []
    for step in range(1, max(request["steps"]) + 1):
        fit = model_of(request, model, 0, 1).fit(x, lengths)
        # hmmlearn's covariances are about the means that the step began with.
        move = fit.means_ - numpy.array(model["means"])
        if request["kind"] == "full":
            covariances = symmetric(fit.covars_ - move[..., None] * move[..., None, :])
        else:
            covariances = fit.covars_ - move**2
        model = {
            "startprob": fit.startprob_.tolist(),
            "transmat": fit.transmat_.tolist(),
            "weights": fit.weights_.tolist(),
            "means": fit.means_.tolist(),
            "covariances": covariances.tolist(),
        }
        if step in request["steps"]:
            answers.append(model)
    return answers


def assessed(request):
    x, lengths = samples(request["data"]), request["lengths"]
    model = model_of(request, request["model"], 0, 1)
    score, probabilities = model.score_samples(x, lengths)
    best, path = model.decode(x, lengths)
    return {
        "score": float(score),
        "probabilities": probabilities.tolist(),
        "log-probability": float(best),
        "path": path.tolist(),
    }


def params(request):
    models = {"categorical": CategoricalHMM, "mixture": GMMHMM}
    model = models.get(request["kind"], GaussianHMM)()
    return {
        "n_components": model.n_components,
        "tol": model.tol,
        "n_iter": model.n_iter,
        "covariance_type": getattr(model, "covariance_type", None),
        "n_mix": getattr(model, "n_mix", None),
    }


if __name__ == "__main__":
    twin.answer(rows, started, fitted, stepped, assessed, params)
