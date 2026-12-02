import queue
import threading
import time
import tkinter as tk
from tkinter import ttk

from algorithem.predict import factors, predict, train
from algorithem.validation import evaluate_holdout

# The proposal lets the user pick up to this many factors
MAX_FACTORS = 15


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
        case "LandContour":
<<<<<<< HEAD
            return "Land Flatness"
=======
            return "Property Flatness"
>>>>>>> 603fae5 (Update output)
        case "Utilities":
            return "Utilities"
        case "LotConfig":
            return "Lot Configuration"
        case "LandSlope":
            return "Land Slope"
        case "Neighborhood":
            return "Neighborhood"
        case "Condition1":
            return "Proximity to Conditions"
        case "Condition2":
            return "Proximity to Other Conditions"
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
        case "GarageYrBlt":
            return "Year Garage Built"
        case "GarageType":
            return "Garage Location"
        case "FireplaceQu":
            return "Fireplace Quality"
        case "Fireplaces":
            return "Number of Fireplaces"
        case "Functional":
            return "Home Functionality"
        case "TotRmsAbvGrd":
            return "Total Rooms Above Grade"
        case "KitchenQual":
            return "Kitchen Quality"
        case "KitchenAbvGr":
            return "Number of Kitchens Above Grade"
        case "BedroomAbvGr":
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
            return "Rating of Second Basement Area"
        case "BsmtFinSF1":
            return "Finished Area of First Basement Area"
        # Fall back to the raw column name so no option ever shows as None
        case _:
            return factor


class HousePriceApp:
    def __init__(self, root):
        self.root = root
        self.columns = factors.columns.tolist()
        # The lists show display names, but the model needs the real column names
        self.column_by_name = {get_display_name(c): c for c in self.columns}
        self.all_names = sorted(self.column_by_name, key=str.lower)
        self.visible_names = list(self.all_names)
        self.selected_names = []
        self.outcomes = queue.Queue()
        # (factor count, holdout scores) of the latest run, so the next run can show how the error changed
        self.last_run = None
        # Cheap to compute: it always predicts the median price
        self.baseline_scores = evaluate_holdout(self.columns, "Baseline")

        self.search_text = tk.StringVar()
        self.use_all = tk.BooleanVar(value=False)
        self.count_text = tk.StringVar()
        self.status_text = tk.StringVar(value=f"Pick up to {MAX_FACTORS} factors, then press Train and Predict.")
        self.metrics_text = tk.StringVar(value=self.format_metrics())

        self.build_window()
        self.build_header()
        self.build_picker()
        self.build_actions()
        self.build_metrics()
        self.build_results()
        self.refresh_factor_list()
        self.update_selected_panel()

    def build_window(self):
        self.root.title("House Price Predictor")
        self.root.geometry("1000x820")
        self.root.minsize(800, 600)
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)
        self.root.rowconfigure(4, weight=1)

    def build_header(self):
        header = ttk.Frame(self.root, padding=(16, 12, 16, 0))
        header.grid(row=0, column=0, sticky="ew")
        ttk.Label(header, text="House Price Predictor", font=("Arial", 18, "bold")).pack(anchor="w")
        ttk.Label(
            header,
            text=f"Click a factor to select it, click it again to deselect it. You can pick up to {MAX_FACTORS}.",
        ).pack(anchor="w")

    def build_picker(self):
        picker = ttk.Frame(self.root, padding=(16, 8))
        picker.grid(row=1, column=0, sticky="nsew")
        picker.columnconfigure(0, weight=3)
        picker.columnconfigure(1, weight=2)
        picker.rowconfigure(0, weight=1)

        # Left side: every factor, filtered by the search box
        available = ttk.LabelFrame(picker, text="Available factors", padding=8)
        available.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        available.columnconfigure(0, weight=1)
        available.rowconfigure(1, weight=1)

        search_row = ttk.Frame(available)
        search_row.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        ttk.Label(search_row, text="Search:").pack(side="left")
        self.search_entry = ttk.Entry(search_row, textvariable=self.search_text)
        self.search_entry.pack(side="left", fill="x", expand=True, padx=(6, 0))
        self.search_text.trace_add("write", self.handle_search)

        self.factor_list = tk.Listbox(
            available, selectmode=tk.MULTIPLE, exportselection=False, activestyle="none", height=16
        )
        self.factor_list.grid(row=1, column=0, sticky="nsew")
        factor_scroll = ttk.Scrollbar(available, orient="vertical", command=self.factor_list.yview)
        factor_scroll.grid(row=1, column=1, sticky="ns")
        self.factor_list.configure(yscrollcommand=factor_scroll.set)
        self.factor_list.bind("<<ListboxSelect>>", self.handle_factor_click)
        self.normal_color = self.factor_list.cget("foreground")

        ttk.Checkbutton(
            available,
            text=f"Use all {len(self.columns)} factors instead (ignores the {MAX_FACTORS} limit)",
            variable=self.use_all,
            command=self.toggle_all_factors,
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=(6, 0))

        # Right side: the factors picked so far, in the order they were picked
        chosen = ttk.LabelFrame(picker, text="Selected factors", padding=8)
        chosen.grid(row=0, column=1, sticky="nsew")
        chosen.columnconfigure(0, weight=1)
        chosen.rowconfigure(1, weight=1)

        ttk.Label(chosen, textvariable=self.count_text, font=("Arial", 12, "bold")).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 6)
        )
        self.chosen_list = tk.Listbox(
            chosen, selectmode=tk.EXTENDED, exportselection=False, activestyle="none", height=16
        )
        self.chosen_list.grid(row=1, column=0, sticky="nsew")
        chosen_scroll = ttk.Scrollbar(chosen, orient="vertical", command=self.chosen_list.yview)
        chosen_scroll.grid(row=1, column=1, sticky="ns")
        self.chosen_list.configure(yscrollcommand=chosen_scroll.set)
        self.chosen_list.bind("<Double-Button-1>", self.handle_chosen_double_click)

        buttons = ttk.Frame(chosen)
        buttons.grid(row=2, column=0, columnspan=2, sticky="w", pady=(6, 0))
        self.remove_button = ttk.Button(buttons, text="Remove", command=self.remove_selected)
        self.remove_button.pack(side="left")
        self.clear_button = ttk.Button(buttons, text="Clear all", command=self.clear_selection)
        self.clear_button.pack(side="left", padx=(6, 0))

        # Widgets that are locked while "Use all factors" is ticked
        self.picker_widgets = [
            self.search_entry, self.factor_list, self.chosen_list, self.remove_button, self.clear_button
        ]

    def build_actions(self):
        actions = ttk.Frame(self.root, padding=(16, 4))
        actions.grid(row=2, column=0, sticky="ew")
        self.submit_button = ttk.Button(actions, text="Train and Predict", command=self.start_training)
        self.submit_button.pack(side="left")
        ttk.Label(actions, textvariable=self.status_text).pack(side="left", padx=(12, 0))
        # Only shown while a model is training
        self.progress = ttk.Progressbar(actions, mode="indeterminate", length=140)

    def build_metrics(self):
        metrics = ttk.LabelFrame(
            self.root, text="Error on the 20% of training houses held out from training (goal: log RMSE < 0.15)",
            padding=8,
        )
        metrics.grid(row=3, column=0, sticky="ew", padx=16, pady=(4, 0))
        ttk.Label(metrics, textvariable=self.metrics_text, font="TkFixedFont", justify="left").pack(anchor="w")

    def build_results(self):
        results = ttk.LabelFrame(self.root, text="Predicted prices for the Kaggle test houses", padding=8)
        results.grid(row=4, column=0, sticky="nsew", padx=16, pady=(4, 16))
        results.columnconfigure(0, weight=1)
        results.rowconfigure(0, weight=1)

        self.result_table = ttk.Treeview(results, columns=("id", "price"), show="headings", height=8)
        self.result_table.heading("id", text="House Id")
        self.result_table.heading("price", text="Predicted Price")
        self.result_table.column("id", width=120, anchor="center")
        self.result_table.column("price", width=200, anchor="e")
        self.result_table.grid(row=0, column=0, sticky="nsew")
        result_scroll = ttk.Scrollbar(results, orient="vertical", command=self.result_table.yview)
        result_scroll.grid(row=0, column=1, sticky="ns")
        self.result_table.configure(yscrollcommand=result_scroll.set)

    def handle_search(self, *args):
        self.refresh_factor_list()

    def refresh_factor_list(self):
        # Rebuild the left list so it only shows factors matching the search text
        query = self.search_text.get().strip().lower()
        self.visible_names = [
            name for name in self.all_names
            if query in name.lower() or query in self.column_by_name[name].lower()
        ]
        self.factor_list.delete(0, tk.END)
        for name in self.visible_names:
            self.factor_list.insert(tk.END, name)
        self.sync_factor_list()

    def sync_factor_list(self):
        # Highlight the picked factors and grey out the rest once the limit is reached
        is_full = len(self.selected_names) >= MAX_FACTORS
        for index, name in enumerate(self.visible_names):
            if name in self.selected_names:
                self.factor_list.selection_set(index)
            else:
                self.factor_list.selection_clear(index)
            is_blocked = is_full and name not in self.selected_names
            self.factor_list.itemconfig(index, foreground="gray" if is_blocked else self.normal_color)

    def handle_factor_click(self, event=None):
        clicked = {self.visible_names[i] for i in self.factor_list.curselection()}
        visible = set(self.visible_names)
        for name in [n for n in self.selected_names if n in visible and n not in clicked]:
            self.selected_names.remove(name)
        for name in self.visible_names:
            if name in clicked and name not in self.selected_names:
                if len(self.selected_names) < MAX_FACTORS:
                    self.selected_names.append(name)
                else:
                    self.status_text.set(
                        f"You can pick at most {MAX_FACTORS} factors. Remove one before adding another."
                    )
        self.sync_factor_list()
        self.update_selected_panel()

    def handle_chosen_double_click(self, event=None):
        self.remove_selected()

    def update_selected_panel(self):
        self.chosen_list.delete(0, tk.END)
        for position, name in enumerate(self.selected_names, start=1):
            self.chosen_list.insert(tk.END, f"{position}. {name}")
        if self.use_all.get():
            self.count_text.set(f"Using all {len(self.columns)} factors")
        else:
            self.count_text.set(f"{len(self.selected_names)} / {MAX_FACTORS} selected")

    def remove_selected(self):
        for index in sorted(self.chosen_list.curselection(), reverse=True):
            del self.selected_names[index]
        self.sync_factor_list()
        self.update_selected_panel()

    def clear_selection(self):
        self.selected_names.clear()
        self.sync_factor_list()
        self.update_selected_panel()

    def toggle_all_factors(self):
        # Listboxes ignore updates while disabled, so unlock them before refreshing
        for widget in self.picker_widgets:
            widget.configure(state=tk.NORMAL)
        self.sync_factor_list()
        self.update_selected_panel()
        if self.use_all.get():
            for widget in self.picker_widgets:
                widget.configure(state=tk.DISABLED)

    def get_selected_columns(self):
        if self.use_all.get():
            return list(self.columns)
        return [self.column_by_name[name] for name in self.selected_names]

    def start_training(self):
        selected = self.get_selected_columns()
        if not selected:
            self.status_text.set("Please select at least one factor.")
            return
        self.submit_button.configure(state=tk.DISABLED)
        self.status_text.set(f"Training on {len(selected)} factors...")
        self.progress.pack(side="left", padx=(12, 0))
        self.progress.start(10)
        threading.Thread(target=self.run_training, args=(selected,), daemon=True).start()
        self.root.after(100, self.check_training)

    def run_training(self, selected):
        # Runs in a background thread so the window stays responsive, so it must not touch any widget
        start = time.perf_counter()
        try:
<<<<<<< HEAD
            model, _ = train(selected)
=======
            # Score on the held-out houses first, then refit on every training house for the Kaggle predictions
            scores = evaluate_holdout(selected)
            model = train(selected)
>>>>>>> d5f5399 (update validation method)
            result = predict(model, selected)
            self.outcomes.put(("done", (result, scores), len(selected), time.perf_counter() - start))
        except Exception as error:
            self.outcomes.put(("error", error, len(selected), time.perf_counter() - start))

    def check_training(self):
        try:
            outcome, payload, count, seconds = self.outcomes.get_nowait()
        except queue.Empty:
            self.root.after(100, self.check_training)
            return
        self.progress.stop()
        self.progress.pack_forget()
        self.submit_button.configure(state=tk.NORMAL)
        if outcome == "error":
            self.status_text.set(f"Training failed: {payload}")
            return
        result, scores = payload
        self.show_results(result)
        self.show_scores(count, scores)
        self.status_text.set(f"Done: trained on {count} factors in {seconds:.1f}s.")

    def show_results(self, result):
        self.result_table.delete(*self.result_table.get_children())
        for house_id, price in zip(result["Id"], result["PredictedPrice"]):
            self.result_table.insert("", tk.END, values=(house_id, f"${price:,.0f}"))

    def show_scores(self, count, scores):
        previous = self.last_run
        self.last_run = (count, scores)
        self.metrics_text.set(self.format_metrics(self.last_run, previous))

    def format_metrics(self, current=None, previous=None):
        # current and previous are (factor count, holdout scores) pairs
        rows = []
        if current is not None:
            rows.append((f"This run ({current[0]} factors)", current[1]))
        if previous is not None:
            rows.append((f"Previous run ({previous[0]} factors)", previous[1]))
        rows.append(("Baseline (median price)", self.baseline_scores))
        lines = [f"{'':<27}{'log RMSE':>10}{'average error':>16}"]
        for label, scores in rows:
            lines.append(f"{label:<27}{scores['log_rmse']:>10.4f}{'$' + format(scores['mae'], ',.0f'):>16}")
        if current is None:
            lines.append("Press Train and Predict to see the error for your factors.")
        return "\n".join(lines)


def launch_gui():
<<<<<<< HEAD
    root = tk.Tk()
    HousePriceApp(root)
=======
    allFactors = factors.columns.tolist()
    allFactorsToString = list(map(get_display_name, factors.columns.tolist()))
    options = [""] + allFactorsToString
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

    frame = ttk.Frame(root)
    frame.grid(row=6, column=0, columnspan=5, padx=10, pady=10)

    text = tk.Text(frame, height=15, width=100, wrap="none", font=("Courier New", 10))
    yscroll = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
    xscroll = ttk.Scrollbar(frame, orient="horizontal", command=text.xview)
    text.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)

    text.grid(row=0, column=0)
    yscroll.grid(row=0, column=1, sticky="ns")
    xscroll.grid(row=1, column=0, sticky="ew")

    ##text.insert("end", df.to_string())
    ##text.configure(state="disabled")

    def show_all():
        if is_checked.get():
            model, rmse = train(factors.columns.tolist())
            print(rmse)
            result = predict(model, factors.columns.tolist())
            text.delete("1.0", "end")
            text.insert("end", result.to_string())
            return
        else:
            filtered = list(set([var.get() for var in vars if var.get() != ""]))
            indexes = [allFactorsToString.index(item) for item in filtered]
            filteredFactors = [allFactors[i] for i in indexes]
            if len(filtered) > 0:
                model, rmse = train(filteredFactors)
                print(rmse)
                result = predict(model, filteredFactors)
                text.delete("1.0", "end")
                text.insert("end", result.to_string())
            else:
                text.delete("1.0", "end")
                text.insert("end", "Please select at least one variable")

    ttk.Button(root, text="Submit", command=show_all).grid(
        row=5, column=0, columnspan=5, pady=10
    )

>>>>>>> 2d4b808 (Fixed bug with filter)
    root.mainloop()
