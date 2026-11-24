import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, VotingRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
training_data = pd.read_csv("data/train.csv")
test_data = pd.read_csv("data/test.csv")
factors = training_data.drop(columns = ["Id", "SalePrice", "Utilities"])

# Make the columns into user friendly options
def to_string(factor):
    match factor: 
        case "MSSubClass": 
            return "Dwelling Type"
        case "MSZoning":
            return "Zoning Classification"
        case "LotFrontage":
            return "Lot Frontage"
        case "LotArea":
            return "Lot Area"
        case "Street":
            return "Street Type"
        case "Alley":
            return "Alley Type"
        case "LotShape":
            return "Lot Shape"
        case "Utilities":
            return "Utilities"
        case "LotConfig":
            return "Lot configuration"
        case "LandSlope":
            return "Land Slope"
        case "Neighborhood":
            return "Neighborhood"
        case "Condition1":
            return "Proximity to various conditions"
        case "Condition2": 
            return "Proximity to other various conditions"
        case "BldgType":
            return "House Type"
        case "HouseStyle":
            return "House Style"
        case "OverallQual":
            return "Overall Quality"
        case "OverallCond":
            return "Overall Condition"
        case "YearBuilt":
            return "Year Built"
        case "YearRemodAdd":
            return "Year Remodeled"
        case "RoofStyle":
            return "Roof Style"
        case "RoofMatl":
            return "Roof Material"
        case "Exterior1st":
            return "Exterior Covering Material"
        case "Exterior2nd":
            return "Other Exterior Covering Material"
        case "MasVnrType":
            return "Masonry Veneer Type"
        case "MasVnrArea":
            return "Masonry Veneer Area"
        case "ExterQual":
            return "Exterior Quality"
        case "ExterCond":
            return "Exterior Condition"
        case "Foundation":
            return "Foundation Type"
        case "BsmtQual":
            return "Basement Quality"
        case "BsmtCond":
            return "Basement Condition"
        case "BsmtExposure":
            return "Basement Exposure"
        case "BsmtFinType1":
            return "Rating of Basement Finished Area"
        case "SaleCondition":
            return "Sale Condition"
        case "SaleType":
            return "Sale Type"
        case "YrSold":
            return "Year Sold"
        case "MoSold":
            return "Month Sold"
        case "MiscVal":
            return "Value of Miscellaneous Feature"
        case "MiscFeature":
            return "Miscellaneous Feature"
        case "Fence":
            return "Fence Quality"
        case "PoolQC":
            return "Pool Quality"
        case "PoolArea":
            return "Pool Area"
        case "ScreenPorch":
            return "Screen Porch Area"
        case "3SsnPorch":
            return "Three Season Porch Area"
        case "EnclosedPorch":
            return "Enclosed Porch Area"
        case "OpenPorchSF":
            return "Open Porch Area"
        case "WoodDeckSF":
            return "Wood Deck Area"
        case "PavedDrive":
            return "Paved Driveway"
        case "GarageCond":
            return "Garage Condition"
        case "GarageQual":
            return "Garage Quality"
        case "GarageArea":
            return "Garage Area"
        case "GarageCars":
            return "Car Capacity of Garage"
        case "GarageFinish":
            return "Garage Finish"
        case  "GarageYrBlt":
            return "Year Garage Built"
        case "GarageType":
            return "Garage Location"
        case "FireplaceQu":
            return "Fireplace Quality"
        case "Fireplaces":
            return "Number of Fireplaces"
        case "Functional":
            return "Home Functionality "
        case "TotRmsAbvGrd":
            return "Total Rooms Above Grade"
        case "KitchenQual":
            return "Kitchen Quality"
        case "Kitchen":
            return "Number of Kitchens Above Grade"
        case "Bedroom":
            return "Number of Bedrooms Above Grade"
        case "HalfBath":
            return "Number of Half Bathrooms Above Grade"
        case "FullBath":
            return "Number of Full Bathrooms Above Grade"
        case "BsmtHalfBath":
            return "Number of Basement Half Bathrooms"
        case "BsmtFullBath":
            return "Number of Basement Full Bathrooms"
        case "GrLivArea":
            return "Above Grade Living Area"
        case "LowQualFinSF":
            return "Low Quality Finished Square Feet"
        case "2ndFlrSF":
            return "Second Floor Square Feet"
        case "1stFlrSF":
            return "First Floor Square Feet"
        case "Electrical":
            return "Electrical System"
        case "CentralAir":
            return "Central Air Conditioning"
        case "HeatingQC":
            return "Heating Quality and Condition"
        case "Heating":
            return "Type of Heating"
        case "TotalBsmtSF":
            return "Total Basement Area"
        case "BsmtUnfSF":
            return "Unfinished Basement Area"
        case "BsmtFinSF2":
            return "Finished Area of Second Basement Area"
        case "BsmtFinType2":
            return "Rating of SEcond Basement Area"
        case "BsmtFinSF1":
            return "Finished Area of First Basement Area"

def clean_data():
    # These houses skewer the data and should be removed  
    train = training_data.drop(training_data[(training_data.GrLivArea > 4000) & (training_data.SalePrice < 300000)].index)

    # Log-transform the target
    y = np.log1p(train.pop("SalePrice")).reset_index(drop=True)

    test_ids = test_data["Id"]
    # combine the training and the test
    df = pd.concat([train.drop(columns="Id"), test_data.drop(columns="Id")], ignore_index=True)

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

def gui():
    import tkinter as tk
    from tkinter import scrolledtext, ttk
    options = [""] + list(map(to_string, factors.columns.tolist()))
    root = tk.Tk()
    root.title("House Price Predictor")
    root.geometry("2000x2000")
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
        width=40,
    ).grid(row=2, column=i, padx=10, pady=5, sticky="w")
    
    for i in range(5):
        combo = ttk.Combobox(
        root,
        textvariable=vars[5+i],
        values=options,
        state="readonly",
        width=40,
    ).grid(row=3, column=i, padx=10, pady=5, sticky="w")
        
    for i in range(5):
        combo = ttk.Combobox(
        root,
        textvariable=vars[10+i],
        values=options,
        state="readonly",
        width=40,
    ).grid(row=4, column=i, padx=10, pady=5, sticky="w")
        
    is_checked = tk.BooleanVar()

    ttk.Checkbutton(
        root, 
        text="Select all factors", 
        variable=is_checked,
    ).grid(row=5, column=i, padx=10, pady=5, sticky="w")

    ttk.Label(root, text = "Predicted Prices:",font=("Arial", 14)).grid(row=6, column=0, columnspan=5, pady=(0, 10))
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
        if is_checked.get():
            model, rmse = train(factors.columns.tolist())
            result = predict(model, factors.columns.tolist())
            result_var.set(result.head())
            return
        else:
            filtered = list(set([var.get() for var in vars if var.get() != ""]))
            if len(filtered) > 0:
                model, rmse = train(filtered)
                result = predict(model, filtered)
                result_var.set(result.head())
            else: 
                result_var.set("Please select at least one variable")

    ttk.Button(root, text="Submit", command=show_all).grid(
        row=5, column=0, columnspan=5, pady=10
    )
        
    root.mainloop()

def model_data(selected):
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
    ridge = Pipeline([("prep", linear_prep), ("model", Ridge(alpha=10))])
    lasso = Pipeline([("prep", linear_prep), ("model", Lasso(alpha=0.0005))])
    gbr = Pipeline([("prep", tree_prep), ("model", GradientBoostingRegressor(
        n_estimators=500, learning_rate=0.05, max_depth=3, random_state=42))])

    # Averages the result from the three regressors 
    blend = VotingRegressor([("ridge", ridge), ("lasso", lasso), ("gbr", gbr)])
    return {"Ridge": ridge, "Lasso": lasso, "Gradient Boosting": gbr, "Blend": blend}

def train(selected):
    X_sel = clean_df.loc[train_idx, selected]
    model = model_data(selected)["Blend"]
    kf = KFold(5, shuffle=True, random_state=42)
    rmse = -cross_val_score(model, X_sel, y,
                            scoring="neg_root_mean_squared_error", cv=kf).mean()
    
    # Trains on the data 
    model.fit(X_sel, y)
    return model, rmse

def predict(model, selected):
    X_test = clean_df.loc[test_idx, selected]
    test_prices = np.expm1(model.predict(X_test))

    results = pd.DataFrame({"Id": test_ids.values, "PredictedPrice": test_prices.round(0)})
    results.to_csv("predicted_prices.csv", index=False) 
    return results


def main():
    gui()

if __name__ == "__main__":
    main()
