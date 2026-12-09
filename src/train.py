"""Phase 4 - train, compare, tune and save the churn model.

Run from the project root:
    python -m src.train

Only the training rows (80%) are used here. The test rows are first touched in Phase 5.

Outputs
    models/churn_model.joblib       final pipeline (preprocessing + model), fitted on all training rows
    models/model_info.json          which model won, its settings, CV scores, library versions, input columns
    reports/model_comparison.csv    cross-validated scores: baseline models and tuned models
"""
import json

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.config import MODELS_DIR, RANDOM_STATE, REPORTS_DIR
from src.features import FEATURES, build_preprocessor, load_validated, split_data

MODEL_PATH = MODELS_DIR / "churn_model.joblib"
INFO_PATH = MODELS_DIR / "model_info.json"
COMPARISON_CSV = REPORTS_DIR / "model_comparison.csv"

PRIMARY_METRIC = "average_precision"  # PR-AUC: the right headline for a 5% positive class
SCORING = ["average_precision", "roc_auc", "recall", "precision", "f1"]  # recall/precision/f1 are at the 0.5 cut-off
MAX_MODEL_MB = 50  # GitHub rejects files over 100 MB; stay well below

# Small, readable grids: the signal is weak, so wide searches would mostly fit noise.
PARAM_GRIDS = {
    "Logistic Regression": {"clf__C": [0.01, 0.1, 1.0, 10.0]},
    "Random Forest": {
        "clf__max_depth": [4, 8, 12],
        "clf__min_samples_leaf": [20, 50, 100],
        "clf__max_features": ["sqrt", 0.5],
    },
    "Extra Trees": {
        "clf__max_depth": [4, 8, 12],
        "clf__min_samples_leaf": [20, 50, 100],
        "clf__max_features": ["sqrt", 0.5],
    },
}


def make_cv(n_splits=5):
    """Stratified 5-fold cross-validation (same folds every run)."""
    return StratifiedKFold(n_splits, shuffle=True, random_state=RANDOM_STATE)


def get_models(n_estimators=200):
    """Three pipelines (preprocessing + model). All use class weights because only 5% of customers churn."""
    return {
        "Logistic Regression": Pipeline(
            [
                ("prep", build_preprocessor()),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=n_estimators,
                        max_depth=10,
                        min_samples_leaf=20,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Extra Trees": Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "clf",
                    ExtraTreesClassifier(
                        n_estimators=n_estimators,
                        max_depth=10,
                        min_samples_leaf=20,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def get_tuned_models(settings, n_estimators=200):
    """Rebuild the three pipelines with the best settings found by `tune_models` (as saved in model_info.json)."""
    models = get_models(n_estimators)
    for name, params in settings.items():
        models[name].set_params(**{f"clf__{k}": v for k, v in params.items()})
    return models


def score_models(models, X, y, cv):
    """Cross-validate every model. Returns mean and std of each metric on validation folds, plus the train-fold PR-AUC."""
    rows = []
    for name, model in models.items():
        res = cross_validate(model, X, y, cv=cv, scoring=SCORING, return_train_score=True)
        row = {"model": name}
        for metric in SCORING:
            row[metric] = res[f"test_{metric}"].mean()
            row[f"{metric}_std"] = res[f"test_{metric}"].std()
        row["train_average_precision"] = res["train_average_precision"].mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def tune_models(models, X, y, cv, grids=None):
    """Grid search each model on PR-AUC. Returns {name: fitted GridSearchCV}."""
    grids = PARAM_GRIDS if grids is None else grids
    searches = {}
    for name, model in models.items():
        search = GridSearchCV(model, grids[name], scoring=PRIMARY_METRIC, cv=cv, refit=True, n_jobs=1)
        searches[name] = search.fit(X, y)
    return searches


def pick_winner(tuned_scores, margin=0.5):
    """Best tuned model by PR-AUC. If a simpler model is within `margin` x the winner's fold std, prefer the simpler one.

    Order of simplicity: Logistic Regression, Random Forest, Extra Trees (as listed in the table).
    """
    best = tuned_scores[PRIMARY_METRIC].idxmax()
    best_score, best_std = tuned_scores.loc[best, PRIMARY_METRIC], tuned_scores.loc[best, f"{PRIMARY_METRIC}_std"]
    for name in tuned_scores.index:  # simplest first
        if tuned_scores.loc[name, PRIMARY_METRIC] >= best_score - margin * best_std:
            return name
    return best


def save_model(model, path=MODEL_PATH, max_mb=MAX_MODEL_MB):
    """Save with compression and refuse files that would be too big for a public GitHub repo."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)
    size_mb = path.stat().st_size / 1e6
    if size_mb > max_mb:
        path.unlink()
        raise ValueError(f"Model file is {size_mb:.0f} MB (limit {max_mb} MB). Use fewer trees or a smaller max_depth.")
    return round(size_mb, 2)


def main():
    """Train and compare the three models, then save the winner."""
    df = load_validated()
    X_train, _, y_train, _ = split_data(df)  # the test rows are not used in this phase
    cv = make_cv()

    print("1/3 baseline scores (5-fold CV on training rows) ...")
    baseline = score_models(get_models(), X_train, y_train, cv)
    print(baseline[["average_precision", "roc_auc", "recall", "precision", "f1"]].round(3))

    print("2/3 tuning (grid search on PR-AUC) ...")
    searches = tune_models(get_models(), X_train, y_train, cv)
    tuned_models = {name: s.best_estimator_ for name, s in searches.items()}
    tuned = score_models(tuned_models, X_train, y_train, cv)
    tuned["best_params"] = {name: {k.replace("clf__", ""): v for k, v in s.best_params_.items()} for name, s in searches.items()}
    print(tuned[["average_precision", "roc_auc", "recall", "precision", "f1"]].round(3))

    winner = pick_winner(tuned)
    print(f"3/3 final model: {winner}")
    final = tuned_models[winner].fit(X_train, y_train)
    size_mb = save_model(final)

    comparison = pd.concat({"baseline": baseline, "tuned": tuned.drop(columns="best_params")}, names=["stage"]).round(4)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(COMPARISON_CSV)

    info = {
        "model": winner,
        "settings": tuned.loc[winner, "best_params"],
        "tuned_settings_all_models": {name: tuned.loc[name, "best_params"] for name in tuned.index},
        "cv_pr_auc": round(float(tuned.loc[winner, "average_precision"]), 4),
        "cv_roc_auc": round(float(tuned.loc[winner, "roc_auc"]), 4),
        "trained_on_rows": int(len(X_train)),
        "input_columns": FEATURES,
        "model_file_mb": size_mb,
        "sklearn_version": sklearn.__version__,
        "random_state": RANDOM_STATE,
    }
    INFO_PATH.write_text(json.dumps(info, indent=2))
    print(f"saved {MODEL_PATH.name} ({size_mb} MB) and {INFO_PATH.name}")


if __name__ == "__main__":
    main()
