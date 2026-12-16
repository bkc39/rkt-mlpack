"""scikit-learn's side of scalers-twin-test.rkt."""

from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, StandardScaler
from twin import answer, data

SCALERS = {
    "standard": (StandardScaler, ("mean_", "scale_")),
    "min-max": (MinMaxScaler, ("data_min_", "data_max_", "scale_", "min_")),
    "max-abs": (MaxAbsScaler, ("scale_",)),
}


# Fits the even rows and scales them all.
def scale(request):
    scaler, attributes = SCALERS[request["scaler"]]
    options = {
        key.replace("-", "_"): tuple(value) if isinstance(value, list) else value
        for key, value in request["options"].items()
    }
    x = data(request["data"])
    model = scaler(**options).fit(x[::2])
    scaled = model.transform(x)
    fitted = [getattr(model, name) for name in attributes]
    return {
        "fitted": [value if value is None else value.tolist() for value in fitted],
        "scaled": scaled.tolist(),
        "restored": model.inverse_transform(scaled).tolist(),
    }


def params(request):
    return SCALERS[request["scaler"]][0]().get_params()


if __name__ == "__main__":
    answer(scale, params)
