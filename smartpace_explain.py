import numpy as np
import pandas as pd
import shap
import xgboost as xgb

# Friendly names for the five model inputs
LABELS = {
    "Age": "Age",
    "M/F": "Gender",
    "Country": "Country",
    "early_pace": "Avg pace, first 10K (min/km)",
    "pace_change_5_10k": "Pace change 5K to 10K (min/km)",
}
ONE_HOT_GROUPS = ["M/F", "Country"]


def _dense(a):
    return a.toarray() if hasattr(a, "toarray") else np.asarray(a)


def _group_of(encoded_name):
    """'cat__Country_USA' -> 'Country', 'num__Age' -> 'Age'."""
    name = encoded_name.split("__", 1)[1]
    for g in ONE_HOT_GROUPS:
        if name.startswith(g + "_"):
            return g
    return name


class SmartPaceExplainer:
    """SHAP values for one saved Pipeline (preprocessor + XGBoost).

    Uses XGBoost's own built-in TreeSHAP (pred_contribs), so it does NOT depend on the
    version of the `shap` library's TreeExplainer. `shap` is only used for the charts.

    - The one-hot columns are added back together, so each of the 5 inputs gets ONE number.
    - probability=True  (classifier): values are in probability points (0.05 = 5 percentage
      points). Each runner's pieces are scaled so that  start risk + pieces = that runner's risk.
    - probability=False (regressor): values are in the model's own units (pace ratio).
    """

    def __init__(self, pipeline, probability=False, **ignored):
        self.prep = pipeline.named_steps["prep"]
        self.model = pipeline.named_steps["model"]
        self.probability = probability

    def explain(self, X):
        """X = output of build_features(). Returns a shap.Explanation with 5 grouped features."""
        Z = _dense(self.prep.transform(X)).astype(float)
        names = list(self.prep.get_feature_names_out())
        groups = np.array([_group_of(n) for n in names])

        contrib = self.model.get_booster().predict(xgb.DMatrix(Z), pred_contribs=True)
        phi, bias = contrib[:, :-1], contrib[:, -1]          # last column = starting point

        if self.probability:                                  # log-odds -> probability points
            total = phi.sum(axis=1)
            p_start = 1.0 / (1.0 + np.exp(-bias))
            p_end = 1.0 / (1.0 + np.exp(-(bias + total)))
            safe = np.abs(total) > 1e-9
            scale = np.where(safe, (p_end - p_start) / np.where(safe, total, 1.0),
                             p_start * (1.0 - p_start))
            phi = phi * scale[:, None]
            base = p_start
        else:
            base = bias

        order = list(X.columns)
        values = np.column_stack([phi[:, groups == f].sum(axis=1) for f in order])

        # numeric version of the data (for colouring in beeswarm); Country has no sensible number
        numeric = X.copy()
        numeric["M/F"] = (X["M/F"] == "M").astype(float)
        numeric["Country"] = np.nan
        display = X.astype(object)                            # what humans should see in a waterfall

        return shap.Explanation(
            values=values,
            base_values=np.asarray(base, dtype=float),
            data=numeric.to_numpy(dtype=float),
            display_data=display.to_numpy(dtype=object),
            feature_names=[LABELS[f] for f in order],
        )


def explain_in_words(exp_row, top=3):
    """One runner's Explanation row (classifier, probability units) -> a short sentence."""
    order = np.argsort(-np.abs(exp_row.values))[:top]
    parts = []
    for i in order:
        pts = exp_row.values[i] * 100
        shown = exp_row.display_data[i]
        shown = f"{shown:.2f}" if isinstance(shown, (float, np.floating)) else shown
        parts.append(f"{exp_row.feature_names[i]} = {shown} "
                     f"({'raises' if pts > 0 else 'lowers'} risk by {abs(pts):.1f} pts)")
    return "; ".join(parts)
