import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
training_data = pd.read_csv("data/train.csv")
test_data = pd.read_csv("data/test.csv")
factors = training_data.drop(columns = ["Id", "SalePrice"])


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
    gui()

if __name__ == "__main__":
    main()
