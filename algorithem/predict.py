import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
training_data = pd.read_csv("data/train.csv")
test_data = pd.read_csv("data/test.csv")
factors = training_data.drop(columns = ["Id", "SalePrice"])

SEED = 42

# Lasso model is linear model for shrinking the less important features to 0
# Ridge model is linear model for shrinking all the weights to 0 while keeping variables to spread the weights
# Gradient boosting creates small decision trees that are used to fix errors and are summed up to create the final result     
MODELS = {
    "lasso": Lasso(alpha=0.0005, max_iter=50000),
    "ridge": Ridge(alpha=10),
    "gbr": GradientBoostingRegressor(
        n_estimators=2000, learning_rate=0.03, max_depth=4, max_features="sqrt",
        min_samples_leaf=15, min_samples_split=10, subsample=0.8,
        loss="huber", random_state=SEED),
}
WEIGHTS = {"lasso": 0.25, "ridge": 0.25, "gbr": 0.50}

def clean_data():
    # These houses skewer the data and should be removed  
    train = training_data.drop(training_data[(training_data.GrLivArea > 4000) & (training_data.SalePrice < 300000)].index)
    test_ids = test_data["Id"]
    # combine the training and the test
    df = pd.concat([training_data.drop(columns="Id"), test_data.drop(columns="Id")], ignore_index=True)
    # replace NA values that means 
    none_cols = ["PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu",
             "GarageType", "GarageFinish", "GarageQual", "GarageCond",
             "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1",
             "BsmtFinType2", "MasVnrType"]
    df[none_cols] = df[none_cols].fillna("None")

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

    #correct skew
    num_cols = df.select_dtypes(include="number").columns
    skewed = df[num_cols].apply(skew).loc[lambda s: s.abs() > 0.75].index
    df[skewed] = np.log1p(df[skewed].clip(lower=0))

    #Turn categories into numbers
    df = pd.get_dummies(df, drop_first=True)

    train = df.iloc[:len(y)]
    test = df.iloc[len(y):]
    
def gui():
    import tkinter as tk
    from tkinter import scrolledtext, ttk
    options = factors.columns.tolist()
    root = tk.Tk()
    root.title("House Price Predictor")
    root.geometry("1000x1000")
    var = tk.StringVar(value="")
    vars = []
    ttk.Label(root, text="House Price Predictor",font=("Arial", 14)).grid(row=0, column=0, columnspan=5)
    ttk.Label(root, text="Use the dropdown boxes to select up to 15 factors you want to use in your prediction",font=("Arial", 14)).grid(row=1, column=0, columnspan=5, pady=(0, 10))
    for i in range(15):
        var = tk.StringVar(value="")
        vars.append(var)

    for i in range(5):
        combo = ttk.Combobox(
        root,
        textvariable=vars[i],
        values=options,
        state="readonly",
        width=20,
    ).grid(row=2, column=i, padx=10, pady=5, sticky="w")
    
    for i in range(5):
        combo = ttk.Combobox(
        root,
        textvariable=vars[5+i],
        values=options,
        state="readonly",
        width=20,
    ).grid(row=3, column=i, padx=10, pady=5, sticky="w")
        
    for i in range(5):
        combo = ttk.Combobox(
        root,
        textvariable=vars[10+i],
        values=options,
        state="readonly",
        width=20,
    ).grid(row=4, column=i, padx=10, pady=5, sticky="w")

    ttk.Label(root, text = "Output:",font=("Arial", 14)).grid(row=6, column=0, columnspan=5, pady=(0, 10))
    result_var = tk.StringVar(value = "")
    result_label = ttk.Label(
        root,
        textvariable=result_var,
        font=("Arial", 14),
        relief="solid",
        padding=50,
        width=50,
        anchor="center",
    )
    result_label.grid(row=7, column=0, columnspan=5)

    def show_all():
        filtered = [var.get() for var in vars if var.get() != ""]
        result_var.set(filtered)
        vars.clear()

    ttk.Button(root, text="Submit", command=show_all).grid(
        row=5, column=0, columnspan=5, pady=10
    )
        
    root.mainloop()

def main():
    clean_data()
    #gui()

if __name__ == "__main__":
    main()
