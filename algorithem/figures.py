import numpy as np
from matplotlib import rcParams
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

# Colorblind-safe categorical palette, validated in this order. Every chart draws the models in this
# order so the validated neighbours stay neighbours, and each model keeps its color in every chart
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
MODEL_ORDER = ["Blend", "Lasso", "Gradient Boosting", "Ridge"]
MODEL_COLORS = dict(zip(MODEL_ORDER, [BLUE, ORANGE, AQUA, YELLOW]))
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "savefig.dpi": 200,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "axes.axisbelow": True,
    "axes.labelcolor": INK_SECONDARY,
    "axes.titlecolor": INK,
    "axes.titlelocation": "left",
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "figure.titlesize": 13,
    "figure.titleweight": "bold",
    # Labels like "$38k-$124k" contain two dollar signs, which would otherwise switch to math text
    "text.parse_math": False,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "grid.linestyle": "-",
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": INK_SECONDARY,
    "ytick.labelcolor": INK_SECONDARY,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10,
    "legend.frameon": False,
    "legend.labelcolor": INK_SECONDARY,
    "lines.linewidth": 2,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
})


def get_marker_style(color, hollow=False):
    # Filled dots get a ring in the surface color so they stay readable where they cross a line
    if hollow:
        return {"marker": "o", "markersize": 6, "markerfacecolor": SURFACE,
                "markeredgecolor": color, "markeredgewidth": 1.5}
    return {"marker": "o", "markersize": 6, "markerfacecolor": color,
            "markeredgecolor": SURFACE, "markeredgewidth": 1.5}


def get_models(table):
    present = set(table["model"])
    return [model for model in MODEL_ORDER if model in present]


def mark_reference(ax, value, label, axis="y", show_label=True):
    # A muted hairline, labelled outside the plot so the label never covers data
    if axis == "y":
        ax.axhline(value, color=MUTED, linewidth=1, zorder=1)
        if show_label:
            ax.text(1.01, value, label, transform=ax.get_yaxis_transform(),
                    va="center", ha="left", color=MUTED, fontsize=9)
    else:
        ax.axvline(value, color=MUTED, linewidth=1, zorder=1)
        if show_label:
            ax.text(value, 1.01, label, transform=ax.get_xaxis_transform(),
                    va="bottom", ha="center", color=MUTED, fontsize=9)


def save_figure(figure, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, bbox_inches="tight")
    return path


def draw_forward_selection(history, all_factors_cv, goal, path):
    figure = Figure(figsize=(9.5, 5.2), layout="constrained")
    ax = figure.subplots()
    steps = history["step"].to_numpy()
    cv, std = history["cv_log_rmse"].to_numpy(), history["cv_std"].to_numpy()
    ax.fill_between(steps, cv - std, cv + std, color=BLUE, alpha=0.1, linewidth=0)
    ax.plot(steps, cv, color=BLUE, label="5-fold CV on dev (band: +/- 1 std)", **get_marker_style(BLUE))
    ax.plot(steps, history["holdout_no_outliers_log_rmse"], color=INK_SECONDARY,
            label="Holdout without the outlier house", **get_marker_style(INK_SECONDARY))
    ax.plot(steps, history["holdout_log_rmse"], color=MUTED,
            label="Holdout, every house", **get_marker_style(MUTED, hollow=True))
    mark_reference(ax, goal, f"goal {goal}")
    mark_reference(ax, all_factors_cv, f"all factors, CV {all_factors_cv:.3f}")
    ax.set_xticks(steps, [f"+ {name}" for name in history["added_factor"]], rotation=40, ha="right")
    ax.set_xlim(steps[0] - 0.5, steps[-1] + 0.5)
    ax.grid(axis="y", visible=True)
    ax.set_ylabel("log RMSE (lower is better)")
    ax.set_title("Forward selection: error after each added factor (Blend)")
    ax.legend(loc="upper right")
    return save_figure(figure, path)


def draw_model_comparison(comparison, goal, path):
    rows = comparison[comparison["model"] != "Baseline"]
    baseline = comparison.loc[comparison["model"] == "Baseline", "holdout_log_rmse"].iloc[0]
    set_names = list(dict.fromkeys(rows["factor_set"]))
    models = get_models(rows)
    group_size = len(models) + 1.5
    figure = Figure(figsize=(10.5, 5.6), layout="constrained")
    axes = figure.subplots(1, 2, sharey=True, sharex=True)
    panels = [("holdout_", "Every holdout house"), ("holdout_no_outliers_", "Without the outlier house")]
    for ax, (prefix, title) in zip(axes, panels):
        for slot, model in enumerate(models):
            part = rows[rows["model"] == model].set_index("factor_set").loc[set_names]
            positions = np.arange(len(set_names)) * group_size + slot
            value = part[f"{prefix}log_rmse"].to_numpy()
            spread = [value - part[f"{prefix}log_rmse_low"].to_numpy(),
                      part[f"{prefix}log_rmse_high"].to_numpy() - value]
            color = MODEL_COLORS[model]
            ax.errorbar(value, positions, xerr=spread, fmt="none", ecolor=color, elinewidth=2, capsize=0)
            ax.plot(value, positions, linestyle="none", label=model, **get_marker_style(color))
        mark_reference(ax, goal, f"goal {goal}", axis="x")
        ax.grid(axis="x", visible=True)
        ax.set_title(title, pad=16)
        ax.set_xlabel("holdout log RMSE with 95% bootstrap interval")
    centers = np.arange(len(set_names)) * group_size + (len(models) - 1) / 2
    axes[0].set_yticks(centers, set_names)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=len(models))
    figure.suptitle(f"Holdout error by model and factor set (median-price baseline {baseline:.3f}, off the scale)",
                    x=0.01, ha="left")
    return save_figure(figure, path)


def draw_predicted_vs_actual(points, path):
    figure = Figure(figsize=(6.6, 6.2), layout="constrained")
    ax = figure.subplots()
    usual, unusual = points[~points["is_outlier"]], points[points["is_outlier"]]
    low = min(points["actual"].min(), points["predicted"].min()) * 0.9
    high = max(points["actual"].max(), points["predicted"].max()) * 1.3
    ax.plot([low, high], [low, high], color=AXIS, linewidth=1, label="Perfect prediction")
    ax.scatter(usual["actual"], usual["predicted"], s=26, color=BLUE, alpha=0.8,
               edgecolors=SURFACE, linewidths=0.8, label="Holdout house")
    ax.scatter(unusual["actual"], unusual["predicted"], s=60, color=INK,
               edgecolors=SURFACE, linewidths=1.5, label="Outlier (huge house, partial sale)")
    for row in unusual.itertuples():
        ax.annotate(f"Id {row.house_id}", (row.actual, row.predicted), xytext=(8, 0),
                    textcoords="offset points", va="center", color=INK_SECONDARY)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ticks = [tick for tick in [50_000, 100_000, 200_000, 400_000, 800_000, 1_600_000, 3_200_000]
             if low <= tick <= high]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(FuncFormatter(
            lambda value, _: f"${value / 1e6:,.1f}M" if value >= 1e6 else f"${value / 1000:,.0f}k"))
        axis.set_minor_formatter(NullFormatter())
    ax.grid(visible=True, which="major")
    ax.set_xlabel("Actual sale price")
    ax.set_ylabel("Predicted price")
    ax.set_title("Blend on all factors: holdout predictions")
    # The lower right stays empty: no house is predicted far below a high actual price
    ax.legend(loc="lower right")
    return save_figure(figure, path)


def draw_error_by_price(by_price, path, set_name="All factors"):
    part = by_price[by_price["factor_set"] == set_name]
    bands = list(dict.fromkeys(part["price_band"]))
    models = get_models(part)
    slot = 0.15
    x = np.arange(len(bands))
    figure = Figure(figsize=(11, 4.8), layout="constrained")
    axes = figure.subplots(1, 2)
    panels = [("log_rmse", "Error", "log RMSE"),
              ("bias_pct", "Average over (+) or under (-) prediction", "% of the actual price")]
    for ax, (column, title, label) in zip(axes, panels):
        for position, model in enumerate(models):
            values = part[part["model"] == model].set_index("price_band").loc[bands, column]
            # Bars one slot apart minus a thin gap, so neighbours are separated by the surface
            ax.bar(x + (position - (len(models) - 1) / 2) * slot, values, width=slot - 0.02,
                   color=MODEL_COLORS[model], label=model)
        ax.axhline(0, color=AXIS, linewidth=1)
        ax.set_xticks(x, bands)
        ax.grid(axis="y", visible=True)
        ax.set_title(title)
        ax.set_ylabel(label)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=len(models))
    figure.suptitle(f"Holdout error by price band ({set_name.lower()}, typical houses split into price quintiles)",
                    x=0.01, ha="left")
    return save_figure(figure, path)


def draw_permutation_importance(importance, path, top=15):
    part = importance.head(top).iloc[::-1]
    positions = np.arange(len(part))
    figure = Figure(figsize=(7.5, 5.6), layout="constrained")
    ax = figure.subplots()
    ax.barh(positions, part["log_rmse_increase"], height=0.6, color=BLUE)
    ax.errorbar(part["log_rmse_increase"], positions, xerr=part["std"], fmt="none",
                ecolor=INK_SECONDARY, elinewidth=1, capsize=0)
    ax.set_yticks(positions, part["factor"])
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("rise in holdout log RMSE when the factor is shuffled (whisker: 1 std)")
    ax.set_title(f"Permutation importance, top {top} factors (Blend on all factors)")
    return save_figure(figure, path)


def draw_learning_curves(curves, path):
    models = get_models(curves)
    figure = Figure(figsize=(10, 7), layout="constrained")
    axes = figure.subplots(2, 2, sharex=True, sharey=True)
    for ax in axes.flat[len(models):]:
        ax.set_visible(False)
    for ax, model in zip(axes.flat, models):
        part = curves[curves["model"] == model]
        houses = part["training_houses"].to_numpy()
        cv, std = part["cv_log_rmse"].to_numpy(), part["cv_std"].to_numpy()
        color = MODEL_COLORS[model]
        ax.fill_between(houses, cv - std, cv + std, color=color, alpha=0.1, linewidth=0)
        ax.plot(houses, cv, color=color, label="CV error (houses not trained on)", **get_marker_style(color))
        ax.plot(houses, part["train_log_rmse"], color=MUTED, label="Training error",
                **get_marker_style(MUTED, hollow=True))
        ax.grid(axis="y", visible=True)
        ax.set_title(model)
        ax.legend(loc="upper right", fontsize=8)
    figure.supxlabel("Training houses", color=INK_SECONDARY)
    figure.supylabel("log RMSE", color=INK_SECONDARY)
    figure.suptitle("Learning curves on all factors (5-fold CV on dev, band: +/- 1 std)", x=0.01, ha="left")
    return save_figure(figure, path)


def draw_repeated_splits(splits, goal, path, set_name="All factors"):
    part = splits[splits["factor_set"] == set_name]
    models = get_models(part)
    split_count = part["seed"].nunique()
    rng = np.random.default_rng(0)
    figure = Figure(figsize=(11, 4.8), layout="constrained")
    axes = figure.subplots(1, 2, sharey=True)
    panels = [("log_rmse", "Every holdout house"), ("log_rmse_no_outliers", "Without the outlier houses")]
    for panel, (ax, (column, title)) in enumerate(zip(axes, panels)):
        for position, model in enumerate(models):
            rows = part[part["model"] == model]
            values = rows[column].to_numpy()
            jitter = position + rng.uniform(-0.15, 0.15, len(rows))
            # Hollow dots mark splits whose holdout happened to contain an outlier house
            has_outlier = rows["outliers_in_holdout"].to_numpy() > 0
            color = MODEL_COLORS[model]
            ax.scatter(jitter[~has_outlier], values[~has_outlier], s=36, color=color,
                       edgecolors=SURFACE, linewidths=1, zorder=3)
            ax.scatter(jitter[has_outlier], values[has_outlier], s=36, facecolors=SURFACE,
                       edgecolors=color, linewidths=1.5, zorder=3)
            ax.plot([position - 0.28, position + 0.28], [values.mean()] * 2, color=INK, linewidth=2, zorder=4)
        mark_reference(ax, goal, f"goal {goal}", show_label=panel == len(panels) - 1)
        ax.set_xticks(range(len(models)), models)
        ax.grid(axis="y", visible=True)
        ax.set_title(title)
    axes[0].set_ylabel("holdout log RMSE")
    handles = [
        Line2D([], [], linestyle="none", marker="o", markersize=7, markerfacecolor=INK_SECONDARY,
               markeredgecolor=SURFACE, label="split without an outlier in the holdout"),
        Line2D([], [], linestyle="none", marker="o", markersize=7, markerfacecolor=SURFACE,
               markeredgecolor=INK_SECONDARY, markeredgewidth=1.5, label="split with an outlier in the holdout"),
        Line2D([], [], color=INK, linewidth=2, label="mean over the splits"),
    ]
    figure.legend(handles=handles, loc="outside lower center", ncol=3)
    figure.suptitle(f"Holdout error over {split_count} different 80/20 splits ({set_name.lower()})",
                    x=0.01, ha="left")
    return save_figure(figure, path)


def draw_gui_timing(timing, path):
    figure = Figure(figsize=(6.6, 4.2), layout="constrained")
    ax = figure.subplots()
    ax.plot(timing["factors"], timing["median_seconds"], color=BLUE, **get_marker_style(BLUE))
    # Label only the fewest factors, the GUI's 15-factor limit and all factors; the axis carries the rest
    labelled = timing[timing["factors"].isin([timing["factors"].min(), 15, timing["factors"].max()])]
    for row in labelled.itertuples():
        # The line rises to the right, so labels go below-right of the first point and above-left of the rest
        first = row.factors == timing["factors"].min()
        noun = "factor" if row.factors == 1 else "factors"
        ax.annotate(f"{row.median_seconds:.1f}s ({row.factors} {noun})", (row.factors, row.median_seconds),
                    xytext=(8, -12) if first else (-4, 10), textcoords="offset points",
                    ha="left" if first else "right", color=INK_SECONDARY)
    ax.set_ylim(bottom=0, top=timing["median_seconds"].max() * 1.25)
    ax.grid(axis="y", visible=True)
    ax.set_xlabel("Factors selected")
    ax.set_ylabel("seconds per Train and Predict click")
    ax.set_title("GUI retraining time (Blend, median of 3 runs)")
    return save_figure(figure, path)


def draw_all_figures(folder, *, goal, history, all_factors_cv, comparison, points, by_price,
                     importance, curves, splits, timing):
    return [
        draw_forward_selection(history, all_factors_cv, goal, folder / "forward_selection.png"),
        draw_model_comparison(comparison, goal, folder / "model_comparison.png"),
        draw_predicted_vs_actual(points, folder / "predicted_vs_actual.png"),
        draw_error_by_price(by_price, folder / "error_by_price.png"),
        draw_permutation_importance(importance, folder / "permutation_importance.png"),
        draw_learning_curves(curves, folder / "learning_curves.png"),
        draw_repeated_splits(splits, goal, folder / "repeated_splits.png"),
        draw_gui_timing(timing, folder / "gui_timing.png"),
    ]
