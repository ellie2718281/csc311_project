"""Feature engineering: structured + text features from the survey CSV."""

import re
import numpy as np
import pandas as pd

DATA_FILE = "resources/csc311_project_training_202609.csv"

# Column name constants
EASE_COL = (
    "How easy do you think it would be for someone with no prior experience to "
    "start playing this sport recreationally? Rate it on a scale from 0 to 10, "
    "where 0 means extremely difficult and 10 means extremely easy."
)
LIKERT_COLS = [
    "Success in this sport depends heavily on strategy and planning.",
    "Players must be comfortable with a high risk of injury.",
    "Individual brilliance can outweigh teamwork in this sport.",
]
VENUE_COL = "Where might you play this sport?"
SEASON_COL = "During which seasons would you be most likely to play this sport recreationally in Toronto?"
MUSIC_COL = "What types of music do you most associate with this sport?"
FOOD_COL = "What foods and drinks do you associate with watching this sport in the place or culture you know best?"
COLOR_COL = "What colour do you associate with this sport?"
SONG_COL = "Which song do you associate with this sport?"
FEELING_COL = "How do you feel when you watch this sport?"
PRICE_COL = "How much would you be willing to pay for a decent seat at a professional competition of this sport?"

TEXT_COLS = [FOOD_COL, COLOR_COL, SONG_COL, FEELING_COL]

LIKERT_MAP = {
    "Strongly disagree": 1,
    "Disagree": 2,
    "Neutral": 3,
    "Agree": 4,
    "Strongly agree": 5,
}

VENUES = [
    "Indoor facility",
    "Outdoor public space",
    "School or university facility",
    "Community recreation facility",
    "Private sports facility",
    "At home or nearby",
    "Others",
]

SEASONS = ["Winter", "Spring", "Summer", "Fall"]

MUSIC_GENRES = [
    "Hip-hop or rap",
    "Pop",
    "Rock",
    "Electronic or dance",
    "No particular type",
    "Latin",
    "Country",
    "Folk or traditional",
    "Classical or jazz",
    "Other",
]

LABEL_MAP = {"Soccer": 0, "Baseball": 1, "Basketball": 2}
LABEL_INV = {v: k for k, v in LABEL_MAP.items()}


def _parse_price(val):
    """Parse price strings like '$1,000' or '$200-$300' (range → midpoint)."""
    if pd.isna(val):
        return np.nan
    s = str(val).replace("$", "").replace(",", "").strip()
    # range like "200-300" → midpoint
    m = re.match(r"(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)", s)
    if m:
        return (float(m.group(1)) + float(m.group(2))) / 2
    m = re.match(r"(\d+(?:\.\d+)?)", s)
    if m:
        return float(m.group(1))
    return np.nan


def _multihot(series, options):
    """Binary columns for each option in a comma-separated multi-select."""
    split = series.fillna("").str.split(",")
    result = {}
    for opt in options:
        result[opt] = split.apply(lambda lst: int(any(opt.strip() == x.strip() for x in lst)))
    return pd.DataFrame(result, index=series.index)


def make_features(df):
    """Numeric feature matrix from structured survey columns (imputed)."""
    feats = pd.DataFrame(index=df.index)

    ease = pd.to_numeric(df[EASE_COL], errors="coerce")
    feats["ease"] = ease.fillna(ease.median())

    for i, col in enumerate(LIKERT_COLS):
        mapped = df[col].map(LIKERT_MAP)
        feats[f"likert_{i}"] = mapped.fillna(mapped.mode()[0])

    feats = pd.concat([feats, _multihot(df[VENUE_COL],  VENUES).add_prefix("venue_")],  axis=1)
    feats = pd.concat([feats, _multihot(df[SEASON_COL], SEASONS).add_prefix("season_")], axis=1)
    feats = pd.concat([feats, _multihot(df[MUSIC_COL],  MUSIC_GENRES).add_prefix("music_")], axis=1)

    price = df[PRICE_COL].apply(_parse_price)
    feats["price"] = price.fillna(price.median())

    return feats


def get_text_columns(df):
    """Raw text columns (food, color, song, feeling) with NaN → ""."""
    text = df[TEXT_COLS].fillna("").copy()
    text.columns = ["food", "color", "song", "feeling"]
    return text


def get_labels(df):
    """Integer labels: Soccer=0, Baseball=1, Basketball=2."""
    return df["label"].map(LABEL_MAP).values


def split_by_student(ids, val_frac=0.2, seed=42):
    """Train/val split that keeps all 3 rows per student together."""
    rng = np.random.default_rng(seed)
    students = rng.permutation(ids.unique())
    n_val = int(len(students) * val_frac)
    val_ids = students[:n_val]
    train_ids = students[n_val:]
    return ids.isin(train_ids), ids.isin(val_ids)


def split_three_way(ids, val_frac=0.15, test_frac=0.15, seed=42):
    """70/15/15 train/val/test split — all 3 rows per student stay together."""
    rng = np.random.default_rng(seed)
    students = rng.permutation(ids.unique())
    n_test = int(len(students) * test_frac)
    n_val  = int(len(students) * val_frac)
    test_ids  = students[:n_test]
    val_ids   = students[n_test:n_test + n_val]
    train_ids = students[n_test + n_val:]
    return ids.isin(train_ids), ids.isin(val_ids), ids.isin(test_ids)


def add_interactions(feats):
    f = feats.copy()
    # basketball is mostly indoors and played in winter too
    f["indoor_x_winter"]    = f["venue_Indoor facility"] * f["season_Winter"]
    # basketball has strong hip-hop association
    f["hiphop_x_indoor"]    = f["music_Hip-hop or rap"] * f["venue_Indoor facility"]
    # soccer and baseball are summer outdoor sports
    f["summer_x_outdoor"]   = f["season_Summer"] * f["venue_Outdoor public space"]
    # easy to pick up but risky — interesting combo
    f["ease_x_injury"]      = f["ease"] * f["likert_1"]
    # individual brilliance matters more in high-ticket sports
    f["brilliance_x_price"] = f["likert_2"] * f["price"]
    return f


def load_data(filepath=DATA_FILE):
    df = pd.read_csv(filepath)
    X_struct = make_features(df)
    X_text = get_text_columns(df)
    y = get_labels(df)
    ids = df["id"]
    return df, X_struct, X_text, y, ids


if __name__ == "__main__":
    df, X_struct, X_text, y, ids = load_data()
    print(f"Rows: {len(df)}, Structured features: {X_struct.shape[1]}")
    print(f"Feature columns: {list(X_struct.columns)}")
    print(f"\nLabel counts: { {LABEL_INV[i]: (y==i).sum() for i in range(3)} }")
    print(f"\nMissing in structured features: {X_struct.isnull().sum().sum()}")
    print(f"\nSample price values (raw): {df[PRICE_COL].head(5).tolist()}")
    print(f"Sample price (parsed): {X_struct['price'].head(5).tolist()}")
