import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.dummy import DummyRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    cross_val_score,
    learning_curve,
    train_test_split,
)

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from algorithem.predict import (
    PARAMS_PATH,
    PROJECT_ROOT,
    clean_df,
    model_data,
    model_params,
    outlier_idx,
    train_idx,
    training_data,
    y,
)

RESULTS_DIR = PARAMS_PATH.parent
FIGURES_DIR = RESULTS_DIR / "figures"
SEED = 42
MAX_FACTORS = 15
GOAL_LOG_RMSE = 0.15
COMPARED_MODELS = ["Ridge", "Lasso", "Gradient Boosting", "Blend"]
ALL_FACTORS = clean_df.columns.tolist()
# The model every other model is compared against in the paired bootstrap
REFERENCE = ("All factors", "Blend")
# Holdout scores get 95% intervals from this many resamples of the holdout houses
BOOTSTRAP_RESAMPLES = 2000
PRICE_BANDS = 5
# Extra 80/20 splits for the repeated-split study
SPLIT_SEEDS = list(range(10))
TRAINING_SHARES = [0.1, 0.25, 0.5, 0.75, 1.0]
TIMED_FACTOR_COUNTS = [1, 5, 10, 15]

# Factors a typical buyer might pick in the GUI, used as the "user-chosen" row of the comparison
EXAMPLE_USER_FACTORS = [
    "OverallQual", "GrLivArea", "Neighborhood", "YearBuilt", "TotalBsmtSF",
    "GarageCars", "FullBath", "LotArea", "KitchenQual", "BedroomAbvGr",
]

# Values tried for each model during tuning
TUNING_GRIDS = {
    "Ridge": {"model__alpha": np.logspace(-1, 2.5, 15)},
    "Lasso": {"model__alpha": np.logspace(-5, -2, 13)},
    "Gradient Boosting": {
        "model__n_estimators": [300, 600, 1000],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__max_depth": [2, 3, 4],
    },
}
# The name each best value is saved under in model_params.json
SAVED_PARAM_NAMES = {
    "Ridge": {"model__alpha": "ridge_alpha"},
    "Lasso": {"model__alpha": "lasso_alpha"},
    "Gradient Boosting": {
        "model__n_estimators": "gbr_n_estimators",
        "model__learning_rate": "gbr_learning_rate",
        "model__max_depth": "gbr_max_depth",
    },
}


def split_holdout(seed=SEED):
    # Stratify on price quintiles so both parts get the same mix of cheap and expensive houses
    price_band = pd.qcut(y.loc[train_idx], 5, labels=False)
    dev, holdout = train_test_split(train_idx, test_size=0.2, random_state=seed, stratify=price_band)
    # Outliers are dropped from the dev set only. The holdout keeps every house it was given,
    # because the Kaggle test set has houses like them too
    return pd.Index(dev).difference(outlier_idx), pd.Index(holdout).sort_values()


dev_idx, holdout_idx = split_holdout()
# The same folds for tuning, selection and comparison, so differences come from the models and factors
FOLDS = KFold(5, shuffle=True, random_state=SEED)


def create_model(selected, model_name="Blend", params=None):
    if model_name == "Baseline":
        # Always predicts the median dev price, whatever the factors are
        return DummyRegressor(strategy="median")
    return model_data(selected, params)[model_name]


def score_predictions(true_log, predicted_log):
    # The models work on log(price): RMSE stays on that scale, MAE is converted back to dollars
    return {
        "log_rmse": float(root_mean_squared_error(true_log, predicted_log)),
        "mae": float(mean_absolute_error(np.expm1(true_log), np.expm1(predicted_log))),
    }


def evaluate_cv(selected, model_name="Blend", params=None, n_jobs=1):
    model = create_model(selected, model_name, params)
    errors = -cross_val_score(
        model, clean_df.loc[dev_idx, selected], y.loc[dev_idx],
        cv=FOLDS, scoring="neg_root_mean_squared_error", n_jobs=n_jobs,
    )
    return float(errors.mean()), float(errors.std())


def predict_holdout(selected, model_name="Blend", params=None, dev=None, holdout=None):
    dev = dev_idx if dev is None else dev
    holdout = holdout_idx if holdout is None else holdout
    model = create_model(selected, model_name, params)
    start = time.perf_counter()
    model.fit(clean_df.loc[dev, selected], y.loc[dev])
    fit_seconds = time.perf_counter() - start
    predicted = pd.Series(model.predict(clean_df.loc[holdout, selected]), index=holdout)
    return predicted, fit_seconds


def score_holdout(predicted):
    scores = score_predictions(y.loc[predicted.index], predicted)
    # A single outlier can move log RMSE a lot, so also report the score without them
    usual = predicted.index.difference(outlier_idx)
    trimmed = score_predictions(y.loc[usual], predicted.loc[usual])
    scores["log_rmse_no_outliers"] = trimmed["log_rmse"]
    scores["mae_no_outliers"] = trimmed["mae"]
    return scores


def evaluate_holdout(selected, model_name="Blend", params=None):
    predicted, _ = predict_holdout(selected, model_name, params)
    return score_holdout(predicted)


def bootstrap_scores(true_log, predicted_log):
    # Resample the houses with replacement to see how far each score could move with other houses.
    # A fixed seed gives every model the same resamples, so models can be compared pair by pair
    true_log, predicted_log = np.asarray(true_log), np.asarray(predicted_log)
    rng = np.random.default_rng(SEED)
    picks = rng.integers(0, len(true_log), size=(BOOTSTRAP_RESAMPLES, len(true_log)))
    squared_errors = (predicted_log - true_log) ** 2
    dollar_errors = np.abs(np.expm1(predicted_log) - np.expm1(true_log))
    return {
        "log_rmse": np.sqrt(squared_errors[picks].mean(axis=1)),
        "mae": dollar_errors[picks].mean(axis=1),
    }


def summarize_holdout(predicted):
    # Each holdout score with its 95% bootstrap interval, on every house and without the outliers
    houses_by_prefix = {
        "holdout_": predicted.index,
        "holdout_no_outliers_": predicted.index.difference(outlier_idx),
    }
    summary = {}
    for prefix, houses in houses_by_prefix.items():
        true_log, predicted_log = y.loc[houses], predicted.loc[houses]
        samples = bootstrap_scores(true_log, predicted_log)
        for metric, value in score_predictions(true_log, predicted_log).items():
            low, high = np.percentile(samples[metric], [2.5, 97.5])
            summary[f"{prefix}{metric}"] = value
            summary[f"{prefix}{metric}_low"] = float(low)
            summary[f"{prefix}{metric}_high"] = float(high)
    return summary


def measure_error_by_price(predicted, set_name, model_name):
    # Typical houses only (the outliers are covered separately), split into price quintiles
    usual = predicted.index.difference(outlier_idx)
    true_price = np.expm1(y.loc[usual])
    bands, edges = pd.qcut(true_price, PRICE_BANDS, labels=False, retbins=True)
    rows = []
    for band in range(PRICE_BANDS):
        houses = bands.index[bands == band]
        actual, guess = true_price.loc[houses], np.expm1(predicted.loc[houses])
        rows.append({
            "factor_set": set_name,
            "model": model_name,
            "price_band": f"${edges[band] / 1000:,.0f}k-${edges[band + 1] / 1000:,.0f}k",
            "houses": len(houses),
            "log_rmse": float(root_mean_squared_error(y.loc[houses], predicted.loc[houses])),
            "mae": float(mean_absolute_error(actual, guess)),
            # Positive means the model guesses too high for these houses on average
            "bias_pct": float(((guess - actual) / actual).mean() * 100),
        })
    return rows


def tune_models(selected):
    params = dict(model_params)
    for model_name, grid in TUNING_GRIDS.items():
        start = time.perf_counter()
        search = GridSearchCV(
            create_model(selected, model_name, params), grid, cv=FOLDS,
            scoring="neg_root_mean_squared_error", n_jobs=-1, refit=False,
        )
        search.fit(clean_df.loc[dev_idx, selected], y.loc[dev_idx])
        best = {}
        for grid_name, saved_name in SAVED_PARAM_NAMES[model_name].items():
            value = search.best_params_[grid_name]
            best[saved_name] = value.item() if isinstance(value, np.generic) else value
        params.update(best)
        settings = ", ".join(f"{name}={value:g}" for name, value in best.items())
        print(f"   {model_name:<18} CV log RMSE {-search.best_score_:.4f}   {settings}"
              f"   ({time.perf_counter() - start:.0f}s)")
    return params


def select_forward_factors(candidates, max_factors=MAX_FACTORS, model_name="Blend", params=None):
    chosen, remaining, history = [], list(candidates), []
    with Parallel(n_jobs=-1) as parallel:
        for step in range(1, min(max_factors, len(remaining)) + 1):
            start = time.perf_counter()
            # Try adding each remaining factor and keep the one with the lowest CV error
            scores = parallel(
                delayed(evaluate_cv)(chosen + [factor], model_name, params) for factor in remaining
            )
            best = int(np.argmin([mean for mean, _ in scores]))
            mean, std = scores[best]
            factor = remaining.pop(best)
            chosen.append(factor)
            history.append({"step": step, "added_factor": factor, "cv_log_rmse": mean, "cv_std": std})
            print(f"   {step:2d}. + {factor:<14} CV log RMSE {mean:.4f} (+/- {std:.4f})"
                  f"   ({time.perf_counter() - start:.0f}s)")
    return chosen, pd.DataFrame(history)


def score_selection_steps(chosen, params=None):
    # Holdout error after each step. It is only reported, never used to pick factors, so it shows
    # whether the CV curve is flattered by choosing factors on those same folds
    scores = Parallel(n_jobs=-1)(
        delayed(evaluate_holdout)(chosen[:step], "Blend", params) for step in range(1, len(chosen) + 1)
    )
    return pd.DataFrame({
        "holdout_log_rmse": [score["log_rmse"] for score in scores],
        "holdout_no_outliers_log_rmse": [score["log_rmse_no_outliers"] for score in scores],
    })


def compare_factor_sets(factor_sets, model_names=COMPARED_MODELS, params=None):
    runs = [("Baseline (median price)", "Baseline", ALL_FACTORS)]
    runs += [(set_name, model_name, selected)
             for set_name, selected in factor_sets.items() for model_name in model_names]
    rows, price_rows, predictions = [], [], {}
    for set_name, model_name, selected in runs:
        cv_mean, cv_std = evaluate_cv(selected, model_name, params, n_jobs=5)
        predicted, fit_seconds = predict_holdout(selected, model_name, params)
        rows.append({
            "factor_set": set_name,
            "model": model_name,
            "factors": 0 if model_name == "Baseline" else len(selected),
            "fit_seconds": fit_seconds,
            "cv_log_rmse": cv_mean,
            "cv_std": cv_std,
            **summarize_holdout(predicted),
        })
        if model_name != "Baseline":
            price_rows += measure_error_by_price(predicted, set_name, model_name)
        predictions[(set_name, model_name)] = predicted
    return pd.DataFrame(rows), pd.DataFrame(price_rows), predictions


def compare_to_reference(predictions, reference=REFERENCE):
    # Paired bootstrap: both models are scored on the same resampled houses, so the interval is for
    # the difference itself. An interval that stays above 0 means the model is really worse
    rows = []
    all_houses = predictions[reference].index
    for houses_name, houses in (("all", all_houses), ("no outliers", all_houses.difference(outlier_idx))):
        true_log = y.loc[houses]
        reference_samples = bootstrap_scores(true_log, predictions[reference].loc[houses])["log_rmse"]
        reference_score = score_predictions(true_log, predictions[reference].loc[houses])["log_rmse"]
        for (set_name, model_name), predicted in predictions.items():
            if (set_name, model_name) == reference:
                continue
            samples = bootstrap_scores(true_log, predicted.loc[houses])["log_rmse"]
            low, high = np.percentile(samples - reference_samples, [2.5, 97.5])
            if low > 0:
                verdict = "worse"
            elif high < 0:
                verdict = "better"
            else:
                verdict = "no clear difference"
            rows.append({
                "houses": houses_name,
                "factor_set": set_name,
                "model": model_name,
                "difference": score_predictions(true_log, predicted.loc[houses])["log_rmse"] - reference_score,
                "difference_low": float(low),
                "difference_high": float(high),
                "verdict": verdict,
            })
    return pd.DataFrame(rows)


def score_split(seed, set_name, model_name, selected, params):
    dev, holdout = split_holdout(seed)
    predicted, _ = predict_holdout(selected, model_name, params, dev, holdout)
    return {
        "seed": seed,
        "factor_set": set_name,
        "model": model_name,
        "outliers_in_holdout": len(holdout.intersection(outlier_idx)),
        **score_holdout(predicted),
    }


def repeat_splits(factor_sets, model_names=COMPARED_MODELS, params=None):
    # The same comparison over other 80/20 splits, so the conclusions do not hang on one split.
    # The hyperparameters were tuned on the seed-42 dev set, which overlaps these holdouts a little
    jobs = []
    for seed in SPLIT_SEEDS:
        jobs.append((seed, "Baseline (median price)", "Baseline", ALL_FACTORS))
        jobs += [(seed, set_name, model_name, selected)
                 for set_name, selected in factor_sets.items() for model_name in model_names]
    rows = Parallel(n_jobs=-1)(delayed(score_split)(*job, params) for job in jobs)
    return pd.DataFrame(rows)


def summarize_splits(splits):
    summary = splits.groupby(["factor_set", "model"], sort=False).agg(
        splits=("seed", "size"),
        log_rmse_mean=("log_rmse", "mean"),
        log_rmse_std=("log_rmse", "std"),
        log_rmse_worst=("log_rmse", "max"),
        no_outliers_mean=("log_rmse_no_outliers", "mean"),
        no_outliers_std=("log_rmse_no_outliers", "std"),
        mae_mean=("mae", "mean"),
        splits_meeting_goal=("log_rmse", lambda s: int((s < GOAL_LOG_RMSE).sum())),
        splits_meeting_goal_no_outliers=("log_rmse_no_outliers", lambda s: int((s < GOAL_LOG_RMSE).sum())),
    )
    return summary.reset_index()


def measure_learning_curves(selected, model_names=COMPARED_MODELS, params=None):
    # Error as the number of training houses grows. A big gap between training and CV error points
    # to overfitting; a CV error that is still falling means more data would still help
    rows = []
    for model_name in model_names:
        sizes, train_scores, cv_scores = learning_curve(
            create_model(selected, model_name, params), clean_df.loc[dev_idx, selected], y.loc[dev_idx],
            train_sizes=TRAINING_SHARES, cv=FOLDS, scoring="neg_root_mean_squared_error",
            shuffle=True, random_state=SEED, n_jobs=-1,
        )
        for size, train_errors, cv_errors in zip(sizes, -train_scores, -cv_scores):
            rows.append({
                "model": model_name,
                "training_houses": int(size),
                "train_log_rmse": float(train_errors.mean()),
                "train_std": float(train_errors.std()),
                "cv_log_rmse": float(cv_errors.mean()),
                "cv_std": float(cv_errors.std()),
            })
    return pd.DataFrame(rows)


def compare_outlier_handling(selected, model_names=COMPARED_MODELS, params=None):
    # Does leaving the outliers out of training help? Same holdout, dev set with and without them
    dev_with_outliers = train_idx.difference(holdout_idx)
    rows = []
    for model_name in model_names:
        for training, dev in (("outliers dropped", dev_idx), ("outliers kept", dev_with_outliers)):
            predicted, _ = predict_holdout(selected, model_name, params, dev=dev)
            rows.append({"model": model_name, "training": training, "training_houses": len(dev),
                         **score_holdout(predicted)})
    return pd.DataFrame(rows)


def rank_factor_importance(selected, model_name="Blend", params=None, n_repeats=10):
    # How much the holdout log RMSE rises when one factor's values are shuffled
    model = create_model(selected, model_name, params)
    model.fit(clean_df.loc[dev_idx, selected], y.loc[dev_idx])
    result = permutation_importance(
        model, clean_df.loc[holdout_idx, selected], y.loc[holdout_idx],
        scoring="neg_root_mean_squared_error", n_repeats=n_repeats, random_state=SEED, n_jobs=-1,
    )
    ranking = pd.DataFrame({
        "factor": selected,
        "log_rmse_increase": result.importances_mean,
        "std": result.importances_std,
    })
    return ranking.sort_values("log_rmse_increase", ascending=False, ignore_index=True)


def find_zeroed_factors(selected, params=None):
    # Lasso pushes unhelpful weights to exactly zero. A factor is unused when every column it is
    # encoded into (one per category for categorical factors) has a zero weight
    lasso = create_model(selected, "Lasso", params)
    lasso.fit(clean_df.loc[dev_idx, selected], y.loc[dev_idx])
    owners = []
    for name, transformer, columns in lasso.named_steps["prep"].transformers_:
        if name == "num":
            owners += list(columns)
        elif name == "cat" and len(columns) > 0:
            for column, categories in zip(columns, transformer.categories_):
                owners += [column] * len(categories)
    weights = pd.DataFrame({"factor": owners, "weight": lasso.named_steps["model"].coef_})
    table = weights.groupby("factor", sort=False)["weight"].agg(
        encoded_columns="size",
        nonzero_columns=lambda w: int((w != 0).sum()),
        largest_abs_weight=lambda w: float(w.abs().max()),
    ).reset_index()
    table["zeroed"] = table["nonzero_columns"] == 0
    return table.sort_values("largest_abs_weight", ascending=False, ignore_index=True)


def time_gui_training(chosen, params=None, repeats=3):
    # One Train and Predict click: a holdout fit on dev, then the final fit on every training house
    final_rows = train_idx.difference(outlier_idx)
    factor_sets = [chosen[:count] for count in TIMED_FACTOR_COUNTS if count <= len(chosen)] + [ALL_FACTORS]
    rows = []
    for selected in factor_sets:
        seconds = []
        for _ in range(repeats):
            start = time.perf_counter()
            evaluate_holdout(selected, "Blend", params)
            create_model(selected, "Blend", params).fit(clean_df.loc[final_rows, selected], y.loc[final_rows])
            seconds.append(time.perf_counter() - start)
        rows.append({
            "factors": len(selected),
            "median_seconds": float(np.median(seconds)),
            "slowest_seconds": float(max(seconds)),
        })
    return pd.DataFrame(rows)


def format_interval(value, low, high, as_dollars=False):
    if as_dollars:
        return f"${value:,.0f} (${low:,.0f}-${high:,.0f})"
    return f"{value:.4f} ({low:.4f}-{high:.4f})"


def format_comparison(comparison, prefix, show_cv):
    table = comparison[["factor_set", "model", "factors"]].copy()
    if show_cv:
        table["CV log RMSE"] = [f"{mean:.4f} +/- {std:.4f}"
                                for mean, std in zip(comparison["cv_log_rmse"], comparison["cv_std"])]
    log_columns = [f"{prefix}log_rmse", f"{prefix}log_rmse_low", f"{prefix}log_rmse_high"]
    mae_columns = [f"{prefix}mae", f"{prefix}mae_low", f"{prefix}mae_high"]
    table["holdout log RMSE (95% CI)"] = [format_interval(*values)
                                          for values in comparison[log_columns].itertuples(index=False)]
    table["holdout MAE (95% CI)"] = [format_interval(*values, as_dollars=True)
                                     for values in comparison[mae_columns].itertuples(index=False)]
    if show_cv:
        table["fit (s)"] = comparison["fit_seconds"].map("{:.2f}".format)
    return table.to_string(index=False)


def print_table(table, **options):
    text = table if isinstance(table, str) else table.to_string(index=False, **options)
    print("\n".join("   " + line for line in text.splitlines()))


def print_split_summary():
    held_out_outliers = training_data.loc[holdout_idx.intersection(outlier_idx), "Id"].tolist()
    print(f"Split: {len(train_idx)} training houses -> {len(dev_idx)} dev + {len(holdout_idx)} holdout"
          f" (seed {SEED}, stratified on price)")
    print(f"Outliers: {len(outlier_idx)} found. Dropped from dev; still in the holdout: "
          f"{', '.join(f'Id {i}' for i in held_out_outliers) or 'none'}")


def run_validation(max_factors=MAX_FACTORS, skip_tuning=False, skip_selection=False):
    # Imported here so the GUI, which imports this module, never has to load matplotlib
    from algorithem.figures import draw_all_figures

    total_start = time.perf_counter()
    RESULTS_DIR.mkdir(exist_ok=True)
    four_places = "{:.4f}".format
    print_split_summary()

    if skip_tuning:
        source = PARAMS_PATH.relative_to(PROJECT_ROOT) if PARAMS_PATH.exists() else "the defaults in predict.py"
        params = dict(model_params)
        print(f"\n1. Tuning skipped, using {source}: {params}")
    else:
        print("\n1. Tuning hyperparameters (5-fold CV on dev, all factors)")
        params = tune_models(ALL_FACTORS)
        PARAMS_PATH.write_text(json.dumps(params, indent=2) + "\n")
        print(f"   Saved to {PARAMS_PATH.relative_to(PROJECT_ROOT)}; the GUI uses them the next time it starts")

    selection_path = RESULTS_DIR / "forward_selection.csv"
    if skip_selection and selection_path.exists():
        history = pd.read_csv(selection_path).head(max_factors)[["step", "added_factor", "cv_log_rmse", "cv_std"]]
        chosen = history["added_factor"].tolist()
        print(f"\n2. Forward selection skipped, reusing {selection_path.relative_to(PROJECT_ROOT)}")
    else:
        print(f"\n2. Forward selection with the Blend, up to {max_factors} factors (5-fold CV on dev)")
        chosen, history = select_forward_factors(ALL_FACTORS, max_factors, params=params)
    history = pd.concat([history, score_selection_steps(chosen, params)], axis=1)
    history.to_csv(selection_path, index=False)
    best_cv = history.loc[history["cv_log_rmse"].idxmin()]
    best_holdout = history.loc[history["holdout_no_outliers_log_rmse"].idxmin()]
    print(f"   Lowest CV error after {int(best_cv['step'])} factors ({best_cv['cv_log_rmse']:.4f}); "
          f"lowest holdout error without outliers after {int(best_holdout['step'])} factors "
          f"({best_holdout['holdout_no_outliers_log_rmse']:.4f})")
    print_table(history, float_format=four_places)

    print("\n3. Comparing factor sets (CV on dev, then the holdout with 95% bootstrap intervals)")
    factor_sets = {
        "All factors": ALL_FACTORS,
        "Forward-selected": chosen,
        "Example user choice": EXAMPLE_USER_FACTORS,
    }
    comparison, by_price, predictions = compare_factor_sets(factor_sets, params=params)
    comparison.to_csv(RESULTS_DIR / "factor_comparison.csv", index=False)
    print("   Every holdout house:")
    print_table(format_comparison(comparison, "holdout_", show_cv=True))
    print("   Without the outlier house:")
    print_table(format_comparison(comparison, "holdout_no_outliers_", show_cv=False))

    print(f"\n4. Paired bootstrap: holdout log RMSE minus that of {REFERENCE[1]} on {REFERENCE[0].lower()}")
    differences = compare_to_reference(predictions)
    differences.to_csv(RESULTS_DIR / "model_differences.csv", index=False)
    shown = differences[["houses", "factor_set", "model", "verdict"]].copy()
    shown.insert(3, "difference (95% CI)", [format_interval(*values) for values in differences[
        ["difference", "difference_low", "difference_high"]].itertuples(index=False)])
    print_table(shown)

    print("\n5. Error by price band (all factors, typical holdout houses, price quintiles)")
    by_price.to_csv(RESULTS_DIR / "error_by_price.csv", index=False)
    all_factor_bands = by_price[by_price["factor_set"] == "All factors"]
    bands = list(dict.fromkeys(all_factor_bands["price_band"]))
    for column, title in (("log_rmse", "log RMSE"), ("bias_pct", "average over (+) / under (-) prediction, %")):
        pivot = all_factor_bands.pivot(index="price_band", columns="model", values=column)
        print(f"   {title}:")
        print_table(pivot.reindex(index=bands, columns=COMPARED_MODELS).reset_index(),
                    float_format="{:.4f}".format if column == "log_rmse" else "{:+.1f}".format)

    print(f"\n6. Repeated splits: {len(SPLIT_SEEDS)} other 80/20 splits (seeds {SPLIT_SEEDS[0]}-{SPLIT_SEEDS[-1]})")
    splits = repeat_splits({"All factors": ALL_FACTORS, "Example user choice": EXAMPLE_USER_FACTORS},
                           params=params)
    splits.to_csv(RESULTS_DIR / "repeated_splits.csv", index=False)
    split_summary = summarize_splits(splits)
    split_summary.to_csv(RESULTS_DIR / "repeated_splits_summary.csv", index=False)
    print(f"   Splits with an outlier in the holdout: {int((splits.groupby('seed')['outliers_in_holdout'].first() > 0).sum())}"
          f" of {len(SPLIT_SEEDS)}. Forward-selected factors are left out: they were chosen on the seed-{SEED} dev set")
    print_table(split_summary, float_format=four_places)

    print("\n7. Learning curves (all factors, 5-fold CV on dev)")
    curves = measure_learning_curves(ALL_FACTORS, params=params)
    curves.to_csv(RESULTS_DIR / "learning_curves.csv", index=False)
    print_table(curves, float_format=four_places)

    print("\n8. Outlier handling: training with and without the outlier houses (all factors)")
    outlier_handling = compare_outlier_handling(ALL_FACTORS, params=params)
    outlier_handling.to_csv(RESULTS_DIR / "outlier_handling.csv", index=False)
    print_table(outlier_handling, float_format=four_places)

    print("\n9. Permutation importance on the holdout (Blend on all factors, top 15)")
    importance = rank_factor_importance(ALL_FACTORS, params=params)
    importance.to_csv(RESULTS_DIR / "permutation_importance.csv", index=False)
    print_table(importance.head(15), float_format=four_places)

    print("\n10. Lasso weights (all factors, fit on dev)")
    lasso = find_zeroed_factors(ALL_FACTORS, params)
    lasso = lasso.merge(importance[["factor", "log_rmse_increase"]], on="factor", how="left")
    lasso.to_csv(RESULTS_DIR / "lasso_weights.csv", index=False)
    zeroed = lasso.loc[lasso["zeroed"], "factor"].tolist()
    print(f"   {len(zeroed)} of {len(lasso)} factors have every weight at zero: {', '.join(zeroed) or 'none'}")

    print("\n11. GUI training time per Train and Predict click (Blend, median of 3 runs)")
    timing = time_gui_training(chosen, params)
    timing.to_csv(RESULTS_DIR / "gui_timing.csv", index=False)
    print_table(timing, float_format="{:.2f}".format)

    print("\n12. Figures")
    reference_predictions = predictions[REFERENCE]
    points = pd.DataFrame({
        "house_id": training_data.loc[reference_predictions.index, "Id"].to_numpy(),
        "actual": np.expm1(y.loc[reference_predictions.index]).to_numpy(),
        "predicted": np.expm1(reference_predictions).to_numpy(),
        "is_outlier": reference_predictions.index.isin(outlier_idx),
    })
    points.to_csv(RESULTS_DIR / "holdout_predictions.csv", index=False)
    all_factors_cv = comparison.loc[
        (comparison["factor_set"] == REFERENCE[0]) & (comparison["model"] == REFERENCE[1]), "cv_log_rmse"
    ].iloc[0]
    paths = draw_all_figures(
        FIGURES_DIR,
        goal=GOAL_LOG_RMSE,
        history=history,
        all_factors_cv=all_factors_cv,
        comparison=comparison,
        points=points,
        by_price=by_price,
        importance=importance,
        curves=curves,
        splits=splits,
        timing=timing,
    )
    for path in paths:
        print(f"   {path.relative_to(PROJECT_ROOT)}")

    print(f"\nDone in {(time.perf_counter() - total_start) / 60:.1f} min. "
          f"Tables saved in {RESULTS_DIR.relative_to(PROJECT_ROOT)}/")


def parse_arguments():
    parser = argparse.ArgumentParser(description="Tune, select factors for, and score the house price models.")
    parser.add_argument("--max-factors", type=int, default=MAX_FACTORS,
                        help=f"how many factors forward selection adds (default {MAX_FACTORS})")
    parser.add_argument("--skip-tuning", action="store_true",
                        help="reuse results/model_params.json (or the defaults) instead of tuning again")
    parser.add_argument("--skip-selection", action="store_true",
                        help="reuse the factors in results/forward_selection.csv instead of selecting again")
    return parser.parse_args()


if __name__ == "__main__":
    from algorithem.validation import parse_arguments, run_validation

    arguments = parse_arguments()
    run_validation(arguments.max_factors, arguments.skip_tuning, arguments.skip_selection)
