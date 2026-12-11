"""Motor claim frequency (freMTPL2): Poisson GLM vs gradient boosting vs neural net.

The neural net is trained with five seeds, to show how much results depend on
initialisation. Identical risk profiles are kept in the same split.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_poisson_deviance
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
NUM = ["VehPower", "VehAge", "DrivAge", "BonusMalus", "LogDensity"]
CAT = ["Area", "VehBrand", "VehGas", "Region"]
SEEDS = range(5)


def load():
    df = pd.read_csv(ROOT / "data" / "freMTPL2freq.csv")
    # Usual cleaning for this data set: implausible counts and exposures are capped.
    df["ClaimNb"] = df.ClaimNb.clip(upper=4)
    df["Exposure"] = df.Exposure.clip(upper=1)
    df["LogDensity"] = np.log(df.Density)
    return df


def split(df):
    """60/20/20 train/validation/test, grouped by risk profile."""
    groups = pd.util.hash_pandas_object(df[NUM + CAT], index=False).to_numpy()
    rest, test = next(GroupShuffleSplit(1, test_size=0.2, random_state=42).split(df, groups=groups))
    tr, va = next(GroupShuffleSplit(1, test_size=0.25, random_state=43).split(rest, groups=groups[rest]))
    return df.iloc[rest[tr]], df.iloc[rest[va]], df.iloc[test]


def deviance(df, rate):
    """Exposure-weighted mean Poisson deviance of predicted annual frequency."""
    return mean_poisson_deviance(df.ClaimNb / df.Exposure, rate, sample_weight=df.Exposure)


def fit_glm(train):
    prep = ColumnTransformer([
        ("bins", KBinsDiscretizer(10, quantile_method="averaged_inverted_cdf"),
         ["VehAge", "DrivAge"]),
        ("num", StandardScaler(), ["VehPower", "BonusMalus", "LogDensity"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ])
    model = make_pipeline(prep, PoissonRegressor(alpha=1e-6, solver="newton-cholesky", max_iter=300))
    model.fit(train, train.ClaimNb / train.Exposure, poissonregressor__sample_weight=train.Exposure)
    return model


def fit_gbm(train, valid):
    enc = OrdinalEncoder().fit(train[CAT])

    def matrix(d):
        return np.column_stack([d[NUM], enc.transform(d[CAT])])

    categorical = [False] * len(NUM) + [True] * len(CAT)
    x, y, w = matrix(train), train.ClaimNb / train.Exposure, train.Exposure
    best = None
    for leaves in (15, 31):
        for iterations in (100, 200, 400):
            m = HistGradientBoostingRegressor(
                loss="poisson", learning_rate=0.05, max_leaf_nodes=leaves, max_iter=iterations,
                min_samples_leaf=500, categorical_features=categorical,
                early_stopping=False, random_state=0,
            ).fit(x, y, sample_weight=w)
            score = deviance(valid, m.predict(matrix(valid)))
            if best is None or score < best[0]:
                best = (score, m)
    return lambda d: best[1].predict(matrix(d))


class NeuralNet:
    """Embeddings for categorical factors; log-exposure enters as an offset."""

    def __init__(self, train):
        self.scaler = StandardScaler().fit(train[NUM])
        self.encoder = OrdinalEncoder().fit(train[CAT])
        self.base = np.log(train.ClaimNb.sum() / train.Exposure.sum())

    def inputs(self, d):
        codes = self.encoder.transform(d[CAT]).astype("int32")
        return (
            [self.scaler.transform(d[NUM]).astype("float32")]
            + [codes[:, i : i + 1] for i in range(len(CAT))]
            + [np.log(d.Exposure.to_numpy()).astype("float32")[:, None]]
        )

    def build(self):
        layers = tf.keras.layers
        num = layers.Input((len(NUM),))
        cats = [layers.Input((1,), dtype="int32") for _ in CAT]
        offset = layers.Input((1,))
        embedded = [
            layers.Flatten()(layers.Embedding(len(levels), 2)(c))
            for c, levels in zip(cats, self.encoder.categories_)
        ]
        h = layers.Concatenate()([num] + embedded)
        for units in (32, 16, 8):
            h = layers.Dense(units, activation="tanh")(h)
        eta = layers.Dense(
            1, kernel_initializer="zeros",
            bias_initializer=tf.keras.initializers.Constant(self.base),
        )(h)
        count = layers.Activation("exponential")(layers.Add()([eta, offset]))
        model = tf.keras.Model([num] + cats + [offset], count)
        model.compile(optimizer=tf.keras.optimizers.Adam(0.003), loss="poisson")
        return model

    def fit_predict(self, train, valid, test, seed):
        tf.keras.utils.set_random_seed(seed)
        model = self.build()
        model.fit(
            tuple(self.inputs(train)), train.ClaimNb.to_numpy("float32"),
            validation_data=(tuple(self.inputs(valid)), valid.ClaimNb.to_numpy("float32")),
            batch_size=2048, epochs=100, verbose=0,
            callbacks=[tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)],
        )
        count = model.predict(tuple(self.inputs(test)), batch_size=8192, verbose=0).ravel()
        return count / test.Exposure.to_numpy()


def main():
    OUT.mkdir(exist_ok=True)
    train, valid, test = split(load())
    print(len(train), len(valid), len(test))

    base_rate = train.ClaimNb.sum() / train.Exposure.sum()
    preds = {"Intercept only": np.full(len(test), base_rate)}
    preds["Poisson GLM"] = fit_glm(train).predict(test)
    preds["Gradient boosting"] = fit_gbm(train, valid)(test)

    net = NeuralNet(train)
    runs = []
    for seed in SEEDS:
        runs.append(net.fit_predict(train, valid, test, seed))
        print("seed", seed, deviance(test, runs[-1]), flush=True)
    preds["Neural net (5-seed average)"] = np.mean(runs, axis=0)

    null = deviance(test, preds["Intercept only"])
    table = pd.DataFrame([
        {
            "model": name,
            "test_poisson_deviance": deviance(test, p),
            "deviance_explained_pct": 100 * (1 - deviance(test, p) / null),
            "predicted_over_observed_claims": (p * test.Exposure).sum() / test.ClaimNb.sum(),
        }
        for name, p in preds.items()
    ])
    table.to_csv(OUT / "model_comparison.csv", index=False)
    pd.DataFrame({"seed": list(SEEDS), "test_poisson_deviance": [deviance(test, r) for r in runs]}) \
        .to_csv(OUT / "neural_net_by_seed.csv", index=False)
    print(table.to_string(index=False))

    # Calibration: observed vs predicted frequency by exposure-weighted decile.
    plt.figure(figsize=(6, 5))
    for name in list(preds)[1:]:
        order = np.argsort(preds[name])
        share = test.Exposure.to_numpy()[order].cumsum() / test.Exposure.sum()
        decile = np.minimum((share * 10).astype(int), 9)
        g = pd.DataFrame({
            "d": decile,
            "pred": (preds[name] * test.Exposure.to_numpy())[order],
            "obs": test.ClaimNb.to_numpy()[order],
            "e": test.Exposure.to_numpy()[order],
        }).groupby("d").sum()
        plt.plot(g.pred / g.e, g.obs / g.e, marker="o", label=name)
    lim = plt.xlim()
    plt.plot(lim, lim, color="grey", ls="--")
    plt.xlabel("Predicted annual claim frequency")
    plt.ylabel("Observed annual claim frequency")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "calibration.png", dpi=150)


if __name__ == "__main__":
    main()
