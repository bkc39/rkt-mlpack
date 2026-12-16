"""scikit-learn's side of pca-twin-test.rkt."""

from sklearn.decomposition import PCA
from twin import answer, data


def fit(request):
    x = data(request["data"])
    model = PCA(n_components=request["n-components"], svd_solver="full").fit(x)
    projected = model.transform(x)
    return {
        "components": model.components_.tolist(),
        "explained-variance": model.explained_variance_.tolist(),
        "explained-variance-ratio": model.explained_variance_ratio_.tolist(),
        "singular-values": model.singular_values_.tolist(),
        "mean": model.mean_.tolist(),
        "noise-variance": float(model.noise_variance_),
        "projected": projected.tolist(),
        "restored": model.inverse_transform(projected).tolist(),
    }


def params(_request):
    return PCA().get_params()


if __name__ == "__main__":
    answer(fit, params)
