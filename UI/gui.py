import tkinter as tk
from tkinter import ttk

from algorithem.predict import factors, predict, train


# Make the columns into user friendly options
def get_display_name(factor):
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


def launch_gui():
    options = [""] + list(map(get_display_name, factors.columns.tolist()))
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
