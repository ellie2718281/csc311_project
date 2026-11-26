"""Feature engineering: structured + text features from the survey CSV.

Each row of the CSV is one student's answers about one sport (each student
answers for all three sports). This module turns those raw answers into:
    - a numeric feature matrix for the structured questions (ratings,
      multi-select checkboxes, price), and
    - a table of the free-text answers, left as strings so each training
      script can vectorize them itself (e.g. with TF-IDF or bag-of-words).
"""

import re
import numpy as np
import pandas as pd

DATA_FILE = "csc311_project_training_202609.csv"

# Column name constants.
# The CSV headers are the full survey questions, so we store them once here
# instead of retyping the long strings everywhere.

# 0-10 rating of how easy the sport is to pick up.
EASE_COL = (
    "How easy do you think it would be for someone with no prior experience to "
    "start playing this sport recreationally? Rate it on a scale from 0 to 10, "
    "where 0 means extremely difficult and 10 means extremely easy."
)
# Agree/disagree statements (Likert scale).
STRATEGYPLANNING_COL = "Success in this sport depends heavily on strategy and planning."
INJURY_COL = "Players must be comfortable with a high risk of injury."
TEAMWORK_COL = "Individual brilliance can outweigh teamwork in this sport."
# Order matters: the features are named likert_0, likert_1, likert_2 by
# position in this list, and add_interactions uses those names.
LIKERT_COLS = [STRATEGYPLANNING_COL, INJURY_COL, TEAMWORK_COL]
# Multi-select questions: the answer is a comma-separated list of options.
VENUE_COL = "Where might you play this sport?"
SEASON_COL = "During which seasons would you be most likely to play this sport recreationally in Toronto?"
MUSIC_COL = "What types of music do you most associate with this sport?"
# Free-text questions.
FOOD_COL = "What foods and drinks do you associate with watching this sport in the place or culture you know best?"
COLOR_COL = "What colour do you associate with this sport?"
SONG_COL = "Which song do you associate with this sport?"
FEELING_COL = "How do you feel when you watch this sport?"
# Free-form price, e.g. "$100", "$1,000" or "$200-$300".
PRICE_COL = "How much would you be willing to pay for a decent seat at a professional competition of this sport?"

TEXT_COLS = [FOOD_COL, COLOR_COL, SONG_COL, FEELING_COL]

# Likert answers are ordered, so they map to 1-5 rather than one-hot columns.
LIKERT_MAP = {
    "Strongly disagree": 1,
    "Disagree": 2,
    "Neutral": 3,
    "Agree": 4,
    "Strongly agree": 5,
}

# Every possible option for each multi-select question. Each one becomes its
# own 0/1 feature column. These strings must exactly match the survey options.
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

# Class labels as integers (models need numbers) and the reverse mapping for
# turning predictions back into sport names.
LABEL_MAP = {"Soccer": 0, "Baseball": 1, "Basketball": 2}
LABEL_INV = {v: k for k, v in LABEL_MAP.items()}


def _parse_price(val):
    """Parse price strings like '$1,000' or '$200-$300' (range → midpoint).

    Returns NaN for blanks or answers with no number in them (e.g. "free"),
    which make_features later fills with the median.
    """
    if pd.isna(val):
        return np.nan
    # Drop "$" and thousands separators so "$1,000" becomes "1000".
    s = str(val).replace("$", "").replace(",", "").strip()
    # A range like "200-300" (hyphen or en dash) becomes its midpoint, 250.
    m = re.match(r"(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)", s)
    if m:
        return (float(m.group(1)) + float(m.group(2))) / 2
    # Otherwise take the first number that appears at the start.
    m = re.match(r"(\d+(?:\.\d+)?)", s)
    if m:
        return float(m.group(1))
    return np.nan


def _multihot(series, options):
    """Binary columns for each option in a comma-separated multi-select.

    Example: "Indoor facility,At home or nearby" gets a 1 in the
    "Indoor facility" and "At home or nearby" columns and 0 everywhere else.
    A blank answer gets all zeros.
    """
    split = series.fillna("").str.split(",")
    result = {}
    for opt in options:
        # Compare whole stripped options rather than substrings, so one option
        # can't accidentally match inside another.
        result[opt] = split.apply(lambda lst: int(any(opt.strip() == x.strip() for x in lst)))
    return pd.DataFrame(result, index=series.index)


def make_features(df):
    """Numeric feature matrix from structured survey columns (imputed).

    Missing values are filled using statistics of the df passed in, so call
    this on training data only if you need to avoid leaking test information.
    """
    feats = pd.DataFrame(index=df.index)

    # Ease rating: non-numeric answers become NaN, then get the median.
    ease = pd.to_numeric(df[EASE_COL], errors="coerce")
    feats["ease"] = ease.fillna(ease.median())

    # Likert answers: words to 1-5. Blanks get the most common answer (mode).
    for i, col in enumerate(LIKERT_COLS):
        mapped = df[col].map(LIKERT_MAP)
        feats[f"likert_{i}"] = mapped.fillna(mapped.mode()[0])

    # Multi-select answers: one 0/1 column per option. The prefix keeps names
    # unique and readable, e.g. "venue_Indoor facility", "season_Winter".
    feats = pd.concat([feats, _multihot(df[VENUE_COL],  VENUES).add_prefix("venue_")],  axis=1)
    feats = pd.concat([feats, _multihot(df[SEASON_COL], SEASONS).add_prefix("season_")], axis=1)
    feats = pd.concat([feats, _multihot(df[MUSIC_COL],  MUSIC_GENRES).add_prefix("music_")], axis=1)

    # Price: parse to a number, then fill unparseable answers with the median
    # (median rather than mean, because a few huge prices would skew a mean).
    price = df[PRICE_COL].apply(_parse_price)
    feats["price"] = price.fillna(price.median())

    return feats


def get_text_columns(df):
    """Raw text columns (food, color, song, feeling) with NaN → "".

    Columns are renamed to short names so later code can write text["food"]
    instead of the full question.
    """
    text = df[TEXT_COLS].fillna("").copy()
    text.columns = ["food", "color", "song", "feeling"]
    return text


def get_labels(df):
    """Integer labels: Soccer=0, Baseball=1, Basketball=2."""
    return df["label"].map(LABEL_MAP).values


def split_by_student(ids, val_frac=0.2, seed=42):
    """Train/val split that keeps all 3 rows per student together.

    Splitting rows at random would put some of a student's answers in train
    and others in validation, letting the model recognize that student's
    writing style and inflating the validation score.

    Returns two boolean masks over the rows: (train_mask, val_mask).
    """
    # A fixed seed makes the split identical every run, so results are comparable.
    rng = np.random.default_rng(seed)
    # Shuffle the unique student ids, then take the first val_frac of them.
    students = rng.permutation(ids.unique())
    n_val = int(len(students) * val_frac)
    val_ids = students[:n_val]
    train_ids = students[n_val:]
    return ids.isin(train_ids), ids.isin(val_ids)




def add_interactions(feats):
    """Add hand-made products of feature pairs.

    Linear models can only add features together, so they can't learn rules
    like "indoor AND winter" on their own. Multiplying two features creates a
    column that is large only when both are. Tree models (e.g. gradient
    boosting) can learn these combinations themselves and need this less.

    Expects the output of make_features, since it uses its column names.
    """
    f = feats.copy()  # copy so the caller's DataFrame isn't modified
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
    """Read the CSV and build everything the training scripts need.

    Returns:
        df       -- the raw survey DataFrame
        X_struct -- numeric structured features (from make_features)
        X_text   -- free-text answers (from get_text_columns)
        y        -- integer labels (from get_labels)
        ids      -- student id per row, for grouped splits / GroupKFold
    """
    df = pd.read_csv(filepath)
    X_struct = make_features(df)
    X_text = get_text_columns(df)
    y = get_labels(df)
    ids = df["id"]
    return df, X_struct, X_text, y, ids


# Running `python preprocess.py` directly prints a quick sanity check of the
# features. This block doesn't run when other scripts import this module.
if __name__ == "__main__":
    df, X_struct, X_text, y, ids = load_data()
    print(f"Rows: {len(df)}, Structured features: {X_struct.shape[1]}")
    print(f"Feature columns: {list(X_struct.columns)}")
    # Classes should be roughly balanced, since each student answers all three.
    print(f"\nLabel counts: { {LABEL_INV[i]: (y==i).sum() for i in range(3)} }")
    # Should be 0: every structured feature is imputed.
    print(f"\nMissing in structured features: {X_struct.isnull().sum().sum()}")
    # Compare raw and parsed prices to check _parse_price.
    print(f"\nSample price values (raw): {df[PRICE_COL].head(5).tolist()}")
    print(f"Sample price (parsed): {X_struct['price'].head(5).tolist()}")
