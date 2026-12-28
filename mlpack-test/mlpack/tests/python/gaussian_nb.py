"""scikit-learn's side of gaussian-nb-twin-test.rkt."""

from kneighbors import rows_and_labels, split
from sklearn.naive_bayes import GaussianNB
from twin import answer


def model(request):
    return GaussianNB(priors=request["priors"], var_smoothing=request["var-smoothing"])


def classify(request):
    x, y, queries = split(request)
    fitted = model(request).fit(x, y)
    return {
        "theta": fitted.theta_.tolist(),
        "var": fitted.var_.tolist(),
        "epsilon": fitted.epsilon_,
        "class-count": fitted.class_count_.tolist(),
        "class-prior": fitted.class_prior_.tolist(),
        "probabilities": fitted.predict_proba(queries).tolist(),
        "labels": fitted.predict(queries).tolist(),
    }


def distant(request):
    fitted = GaussianNB().fit([[0], [2], [0], [2]], [0, 0, 1, 1])
    return fitted.predict_proba(request["rows"]).tolist()


def params(_request):
    return GaussianNB().get_params()


if __name__ == "__main__":
    answer(rows_and_labels, classify, distant, params)
