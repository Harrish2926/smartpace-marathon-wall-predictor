import pandas as pd

FEATURES = ["Age", "M/F", "Country", "early_pace", "pace_change_5_10k"]


def build_features(df):
    """Build model inputs from raw columns. Needs: Age, M/F, Country, '5K (min)', '10K (min)'."""
    pace_0_5 = df["5K (min)"] / 5
    pace_5_10 = (df["10K (min)"] - df["5K (min)"]) / 5
    out = pd.DataFrame({
        "Age": df["Age"],
        "M/F": df["M/F"],
        "Country": df["Country"],
        "early_pace": df["10K (min)"] / 10,
        "pace_change_5_10k": pace_5_10 - pace_0_5,
    })
    return out[FEATURES]
