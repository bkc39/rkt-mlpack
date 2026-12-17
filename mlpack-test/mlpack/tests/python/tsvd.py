"""scikit-learn's side of tsvd-twin-test.rkt."""

from sklearn.decomposition import TruncatedSVD
from twin import answer, data


# ARPACK's answer is exact, so any solver that converges gives it.
def fit(request):
    x = data(request["data"])
    model = TruncatedSVD(
        n_components=request["n-components"], algorithm="arpack", random_state=0
    )
    scores = model.fit_transform(x)
    return {
        "components": model.components_.tolist(),
        "explained-variance": model.explained_variance_.tolist(),
        "explained-variance-ratio": model.explained_variance_ratio_.tolist(),
        "singular-values": model.singular_values_.tolist(),
        "scores": scores.tolist(),
        "restored": model.inverse_transform(scores).tolist(),
    }


def params(_request):
    return TruncatedSVD().get_params()


if __name__ == "__main__":
    answer(fit, params)
