"""scikit-learn's side of kernels-twin-test.rkt."""

from sklearn.decomposition import KernelPCA
from sklearn.kernel_approximation import Nystroem
from twin import answer, data

KERNEL = ("kernel", "gamma", "degree", "coef0")


def kernel_pca(request):
    model = KernelPCA(
        n_components=2, eigen_solver="dense", **{key: request[key] for key in KERNEL}
    )
    scores = model.fit_transform(data(request["data"]))
    return {
        "eigenvalues": model.eigenvalues_.tolist(),
        "eigenvectors": model.eigenvectors_.tolist(),
        "scores": scores.tolist(),
    }


def nystroem(request):
    model = Nystroem(
        n_components=5, random_state=0, **{key: request[key] for key in KERNEL}
    )
    features = model.fit_transform(data(request["data"]))
    return {"components": model.components_.tolist(), "features": features.tolist()}


def params(request):
    return {"kernel-pca": KernelPCA, "nystroem": Nystroem}[request["of"]]().get_params()


if __name__ == "__main__":
    answer(kernel_pca, nystroem, params)
