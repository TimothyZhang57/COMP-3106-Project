import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, VotingRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

# Paths start from the project folder, so the code works whichever folder it is run from
PROJECT_ROOT = Path(__file__).resolve().parent.parent
training_data = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
test_data = pd.read_csv(PROJECT_ROOT / "data" / "test.csv")
factors = training_data.drop(columns = ["Id", "SalePrice", "Utilities"])

# algorithem/validation.py writes the tuned hyperparameters here
PARAMS_PATH = PROJECT_ROOT / "results" / "model_params.json"
# Used until validation has been run once
DEFAULT_PARAMS = {
    "ridge_alpha": 10.0,
    "lasso_alpha": 0.0005,
    "gbr_n_estimators": 500,
    "gbr_learning_rate": 0.05,
    "gbr_max_depth": 3,
}

def clean_data():
    # Log-transform the target. Every training house is kept here so validation can still score
    # the outliers; they are only left out of the rows a model is trained on
    y = np.log1p(training_data["SalePrice"])

    test_ids = test_data["Id"]
    # combine the training and the test
    df = pd.concat([training_data.drop(columns=["Id", "SalePrice"]), test_data.drop(columns="Id")], ignore_index=True)

    # replace NA values that means None
    none_cols = ["PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu",
             "GarageType", "GarageFinish", "GarageQual", "GarageCond",
             "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1",
             "BsmtFinType2", "MasVnrType"]
    df[none_cols] = df[none_cols].fillna("None")

    # replace NA values that means 0
    zero_cols = ["GarageYrBlt", "GarageArea", "GarageCars", "BsmtFinSF1", "BsmtFinSF2",
             "BsmtUnfSF", "TotalBsmtSF", "BsmtFullBath", "BsmtHalfBath", "MasVnrArea"]  
    df[zero_cols] = df[zero_cols].fillna(0)

    # make categories that are numbers into string to not confuse model
    for c in ["MSSubClass", "MoSold", "YrSold"]:
        df[c] = df[c].astype(str)

    # impute missing data with estimated data to make the table full
    df["LotFrontage"] = df.groupby("Neighborhood")["LotFrontage"].transform(
        lambda s: s.fillna(s.median()))
    
    mode_cols = ["MSZoning", "Electrical", "KitchenQual", "Exterior1st",
             "Exterior2nd", "SaleType"]
    for c in mode_cols:
        df[c] = df[c].fillna(df[c].mode()[0])

    # Description says to assume typical 
    df["Functional"] = df["Functional"].fillna("Typ")  

    # Majority of values are the same so not very useful     
    df = df.drop(columns="Utilities") 

    #map the quality columns into ordered numbers
    qual_map = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}
    qual_cols = ["ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC",
             "KitchenQual", "FireplaceQu", "GarageQual", "GarageCond", "PoolQC"]
    for c in qual_cols:
        df[c] = df[c].map(qual_map)

    train = df.index[:len(y)]
    test = df.index[len(y):]
    return df, y, train, test, test_ids

clean_df, y, train_idx, test_idx, test_ids = clean_data()

def find_outliers():
    # These houses are huge but sold cheaply (partial sales), which skews the model
    is_outlier = (training_data.GrLivArea > 4000) & (training_data.SalePrice < 300000)
    return training_data.index[is_outlier]

outlier_idx = find_outliers()

def load_model_params():
    params = dict(DEFAULT_PARAMS)
    if PARAMS_PATH.exists():
        params.update(json.loads(PARAMS_PATH.read_text()))
    return params

model_params = load_model_params()

def model_data(selected, params=None):
    if params is None:
        params = model_params
    num = [c for c in selected if pd.api.types.is_numeric_dtype(clean_df[c])]
    cat = [c for c in selected if c not in num]
    # Linear models: scale numbers + use one hot encoder on categories to convert into binary vectors with columns for categories
    linear_prep = ColumnTransformer([
        ("num", RobustScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])

    # Tree model: use one hot encoder on categories to convert into binary vectors with columns for categories
    tree_prep = ColumnTransformer([
        ("num", "passthrough", num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ])
   
    # Lasso model is linear model for shrinking the less important features to 0
    # Ridge model is linear model for shrinking all the weights to 0 while keeping variables to spread the weights
    # Gradient boosting creates small decision trees that are used to fix errors and are summed up to create the final result    
    ridge = Pipeline([("prep", linear_prep), ("model", Ridge(alpha=params["ridge_alpha"]))])
    # Small alphas need more iterations to converge
    lasso = Pipeline([("prep", linear_prep), ("model", Lasso(alpha=params["lasso_alpha"], max_iter=50000))])
    gbr = Pipeline([("prep", tree_prep), ("model", GradientBoostingRegressor(
        n_estimators=params["gbr_n_estimators"], learning_rate=params["gbr_learning_rate"],
        max_depth=params["gbr_max_depth"], random_state=42))])

    # Averages the result from the three regressors
    blend = VotingRegressor([("ridge", ridge), ("lasso", lasso), ("gbr", gbr)])
    return {"Ridge": ridge, "Lasso": lasso, "Gradient Boosting": gbr, "Blend": blend}

def train(selected):
    # Final model for the Kaggle predictions: every training house except the outliers.
    # Its error is measured separately in algorithem/validation.py
    rows = train_idx.difference(outlier_idx)
    model = model_data(selected)["Blend"]
    model.fit(clean_df.loc[rows, selected], y.loc[rows])
    return model

def predict(model, selected):
    X_test = clean_df.loc[test_idx, selected]
    test_prices = np.expm1(model.predict(X_test))

    results = pd.DataFrame({"Id": test_ids.values, "PredictedPrice": test_prices.round(0)})
    results.to_csv(PROJECT_ROOT / "predicted_prices.csv", index=False)
    return results
