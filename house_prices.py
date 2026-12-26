"""Kaggle House Prices: cross-validated models + blend -> submission.csv
Run it in the folder that holds train.csv and test.csv:  python house_prices.py
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector as select
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

SEED = 42


def load(path):
    # Keep the text "None" as a category; only "NA" and blanks are missing
    return pd.read_csv(path, keep_default_na=False, na_values=["NA", ""])


def engineer(df):
    df = df.drop(columns="Id").copy()
    # In these columns NA means "the house does not have this"
    absent = ["Alley", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1",
              "BsmtFinType2", "FireplaceQu", "GarageType", "GarageFinish",
              "GarageQual", "GarageCond", "PoolQC", "Fence", "MiscFeature"]
    df[absent] = df[absent].fillna("None")
    zero = ["MasVnrArea", "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF",
            "BsmtFullBath", "BsmtHalfBath", "GarageCars", "GarageArea"]
    df[zero] = df[zero].fillna(0)
    df["GarageYrBlt"] = df["GarageYrBlt"].fillna(df["YearBuilt"])

    # Ordered quality grades become numbers
    grades = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
    for c in ["ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC",
              "KitchenQual", "FireplaceQu", "GarageQual", "GarageCond", "PoolQC"]:
        df[c] = df[c].map(grades)  # any gap left is imputed later

    df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
    df["TotalBath"] = (df["FullBath"] + df["BsmtFullBath"]
                       + 0.5 * (df["HalfBath"] + df["BsmtHalfBath"]))
    df["Age"] = df["YrSold"] - df["YearBuilt"]
    df["SinceRemodel"] = df["YrSold"] - df["YearRemodAdd"]
    df["MSSubClass"] = df["MSSubClass"].astype(str)  # a code, not a quantity
    df["MoSold"] = df["MoSold"].astype(str)

    # Reduce skew in size features
    for c in ["LotArea", "LotFrontage", "GrLivArea", "1stFlrSF", "TotalSF"]:
        df[c] = np.log1p(df[c])
    return df


def build(model):
    # Fitted inside each fold, so validation data never leaks into preprocessing
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), RobustScaler()),
         select(dtype_include=np.number)),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore", min_frequency=3)),
         select(dtype_exclude=np.number)),
    ])
    return make_pipeline(prep, model)


MODELS = {
    "ridge": Ridge(alpha=10),
    "lasso": Lasso(alpha=0.0005, max_iter=50000),
    "elasticnet": ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=50000),
    "boosting": GradientBoostingRegressor(
        n_estimators=2500, learning_rate=0.015, max_depth=3, subsample=0.7,
        max_features="sqrt", min_samples_leaf=5, loss="huber", random_state=SEED),
}


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    train, test = load("train.csv"), load("test.csv")
    y = np.log1p(train["SalePrice"]).to_numpy()
    X = engineer(train.drop(columns="SalePrice"))
    X_test = engineer(test)

    # Two known odd sales: very large houses sold very cheaply
    outlier = ((train["GrLivArea"] > 4000) & (train["SalePrice"] < 300000)).to_numpy()

    folds = list(KFold(10, shuffle=True, random_state=SEED).split(X))
    oof, preds = {}, {}
    for name, model in MODELS.items():
        oof[name] = np.zeros(len(X))
        for tr, va in folds:
            tr = tr[~outlier[tr]]  # drop from training only; still scored
            fit = build(model).fit(X.iloc[tr], y[tr])
            oof[name][va] = fit.predict(X.iloc[va])
        final = build(model).fit(X[~outlier], y[~outlier])
        preds[name] = final.predict(X_test)
        print(f"{name:11s} CV RMSE (all rows) {rmse(y, oof[name]):.5f}   "
              f"without 2 outliers {rmse(y[~outlier], oof[name][~outlier]):.5f}")

    blend_oof = np.mean(list(oof.values()), axis=0)  # equal weights
    print(f"{'blend':11s} CV RMSE (all rows) {rmse(y, blend_oof):.5f}   "
          f"without 2 outliers {rmse(y[~outlier], blend_oof[~outlier]):.5f}")

    price = np.expm1(np.mean(list(preds.values()), axis=0))
    pd.DataFrame({"Id": test["Id"], "SalePrice": price}).to_csv("submission.csv", index=False)
    print(pd.Series(price).describe().round(0))


if __name__ == "__main__":
    main()
