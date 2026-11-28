# CSC311: Introduction to Machine Learning
## Project Report

*Predicting Sport from Survey Responses*

**Submitted by**
Group Number: _(fill in)_
Student 1, Student 2, Student 3, Student 4

University of Toronto — Fall 2026

---

## 1 Executive Summary

We explored four model families — Gradient Boosted Decision Trees (GBDT, with sklearn and CatBoost variants), Naïve Bayes, Linear SVM (including an NBSVM variant), and a multilayer perceptron (MLP) — to classify survey responses into three sport categories (Soccer, Baseball, Basketball). Every family was tuned with 5-fold grouped cross-validation before comparison. Our best-performing system is a weighted soft-vote **ensemble** of all four families, achieving **91.4% test accuracy and 91.4% macro-F1**, while the best single model by cross-validation is **NBSVM** (92.2% CV). Text-based models outperform structured-only models because short free-text responses (food, colour, song, feeling) contain strong sport-specific vocabulary that NB-weighted features capture efficiently; structured features (ease, Likert scores, price) add complementary discriminative signal that the ensemble exploits.

---

## 2 Data Exploration

### 2.1 Dataset Structure

The dataset contains **870 rows** from **290 students**, each responding about all three sports. Each row is one (student, sport) pair. Features fall into four types:

| Feature group | Columns | Type | Encoding |
|---|---|---|---|
| Ease rating | ease | Numeric 0–10 | Standardize |
| Likert statements | strategy, injury risk, individual brilliance | Ordinal 1–5 | Ordinal → numeric, standardize |
| Multi-select | venue (7 options), season (4), music genre (10) | Categorical multi-label | Multi-hot binary (21 columns) |
| Price | price | Free-text number | Regex parse → winsorize → log1p |
| Free text | food, colour, song, feeling | Text | TF-IDF / CountVectorizer |

The student ID column was not used as a feature: it is a row identifier with no semantic content, and including it would cause the model to memorize individual students rather than learn generalizable patterns.

### 2.2 Class Balance

Each sport has exactly **290 rows** (perfectly balanced). Class imbalance is therefore not a concern, and accuracy is a valid primary metric. A majority-class baseline would achieve only 33.3%.

### 2.3 Missing Values

All missing-value analysis was performed on the **training split only** to avoid leaking test-set statistics into preprocessing decisions. Missing values were identified using `pandas.isna()` for structured columns and empty strings for text columns.

| Feature | Missing (train) | Soccer | Baseball | Basketball | Decision |
|---|---|---|---|---|---|
| ease | 1.0% | 0.4% | 1.3% | 1.3% | Median imputation inside CV pipeline |
| likert\_\* | ~1.1% | 0.4% | 1.3% | ~1.5% | Mode imputation inside CV pipeline |
| venue / season / music | ~1.0% | 0.4% | 1.3% | 1.3% | Treat blank as all-zero multi-hot row |
| food | 3.3% | 0.4% | 3.4% | 6.0% | Fill with empty string before TF-IDF |
| colour | 1.7% | 0.9% | 2.6% | 1.7% | Fill with empty string before TF-IDF |
| feeling | 1.1% | 0.4% | 1.7% | 1.3% | Fill with empty string before TF-IDF |
| **song** | **9.5%** | **3.9%** | **12.5%** | **12.1%** | Fill with empty string; missingness pattern is class-informative but indicator did not improve CV |
| **price** | **4.3%** | **4.3%** | **4.7%** | **3.9%** | Median imputation inside CV pipeline + `price_missing` binary indicator |

**Why impute with median rather than mean for numeric features?** The mean is sensitive to outliers — price in particular has extreme values up to \$10,000 that would inflate the mean and produce imputed values far from what a typical student would answer. The median is robust: it reflects the central tendency regardless of extreme responses.

**Why impute inside the cross-validation pipeline?** If we computed the median on the full dataset before splitting, the validation fold's values would indirectly influence the imputation statistic used for that same fold. This is a form of data leakage: the model effectively "sees" a summary of the validation fold during training. By fitting `SimpleImputer` only on the training portion of each CV fold, we ensure the imputed values never depend on held-out data.

**Missing value indicators:** When a feature is missing at random (i.e., the probability of missingness is unrelated to the class), imputation alone is sufficient. When missingness is class-informative, we add a binary `feature_missing` column to preserve this signal. Song missingness is non-uniform — Soccer students left it blank 3.9% of the time versus ~12% for Baseball and Basketball — suggesting that filling in a song comes more naturally for soccer fans. Despite this signal, adding a `song_missing` indicator did not improve CV accuracy because TF-IDF already handles absent text: an empty string contributes zero weight to every word, which implicitly signals missingness in the feature space. Price missingness is roughly uniform across classes (~4–5%), so the `price_missing` indicator adds limited predictive value but was retained as a robustness measure.

### 2.4 Outliers and Feature Distributions

**Price** is the only feature with meaningful outliers. The raw distribution is heavily right-skewed: median \$100, Q3 = \$200, but 91 responses exceed the IQR upper fence of \$425 (computed as Q3 + 1.5 × IQR = 200 + 1.5 × 150), and the maximum reaches \$10,000.

We applied two steps in sequence:

**Step 1 — Winsorization at the 99th percentile (\$2,000).** Winsorization replaces values above a threshold with the threshold value itself, keeping all rows in the dataset. We chose the 99th percentile (\$2,000) rather than the IQR fence (\$425) because the IQR fence would affect 91 rows (~13% of price responses) — an overly aggressive truncation that discards real variation in willingness to pay. At the 99th percentile, only 15 responses are capped, preserving almost all of the distribution while removing the most extreme leverage points (e.g., a \$10,000 response that one student entered, possibly for a courtside NBA seat). We did not remove these outliers entirely because they are plausibly genuine answers rather than data entry errors — a linear model's weights would be strongly pulled toward these extreme values without the cap.

**Step 2 — log1p transform.** After winsorization, the distribution still spans [0, 2000] with most values concentrated below \$500. We apply `log1p(price) = log(1 + price)`, which compresses this range to [0, 7.6] and makes the distribution approximately symmetric. We use `log1p` rather than `log` to handle the case where price = 0 (students who said they would pay nothing): `log(0)` is undefined, while `log1p(0) = 0`. This transform benefits any model that is sensitive to the scale of features — particularly Softmax regression and Linear SVM — where a \$10,000 response would otherwise dominate the gradient or margin computation. Tree-based models like GBDT are inherently scale-invariant (they only care about rank order of values), so the transform helps them less, but it does not hurt.

All other numeric features (ease 0–10; Likert 1–5) are bounded by design and contained no implausible values, so no outlier treatment was needed beyond standardization.

![Ease rating histogram (left) and raw price distribution with median marked (right)](../eda_numeric_dists.png)
*Figure 1: Ease is roughly bell-shaped (peak 5–7). Price is heavily right-skewed — a small number of very high responses pull the distribution rightward.*

![Price distribution before (left) and after log1p transform (right)](../eda_price_logtransform.png)
*Figure 2: log1p compresses the price range from [0, 10 000] to [0, 9.2], removing the extreme right tail and making the distribution approximately symmetric.*

### 2.5 Feature Correlations and Low-Variance Features

We computed Spearman rank correlation between all numeric features on the training split. No pair exceeded |r| = 0.5; the only notable correlation is between *strategy/planning* and *injury risk* Likert scores (r = 0.31), consistent with both being rated higher for physically demanding sports. No features were dropped due to redundancy.

Three music genre binary columns — *Classical or jazz*, *Folk or traditional*, and *Other* — were selected by fewer than 5% of respondents. These near-zero-variance columns carry little information; they were retained because regularized linear models and tree models automatically down-weight them.

![Spearman correlation heatmap of numeric features (training split)](../eda_correlation.png)
*Figure 3: No pair of numeric features exceeds |r| = 0.5. The only notable correlation is strategy/planning ↔ injury risk (r = 0.31), consistent with both being high for contact sports.*

![Multi-hot feature selection frequency (red bars fall below the 5% threshold)](../eda_multiselect_variance.png)
*Figure 4: Three music genre columns are selected by fewer than 5% of respondents and carry near-zero variance. All other multi-hot features have sufficient variance to be useful.*

### 2.6 Which Features Are Predictive

We examined each feature against the class label using the training split only.

**Numeric features (box plots and class-conditional means):**

| Feature | Soccer | Baseball | Basketball | Signal? |
|---|---|---|---|---|
| Ease (mean) | 6.19 | **4.03** | 5.99 | Strong — Baseball is distinct |
| Injury risk Likert (mean) | 3.79 | **2.85** | 3.80 | Strong — Baseball is distinct |
| Ind. brilliance Likert (mean) | **2.89** | 3.71 | 3.58 | Moderate — Soccer is distinct |
| Strategy Likert (mean) | 3.97 | 3.54 | 3.89 | Weak |
| Price median | \$200 | **\$50** | \$150 | Strong — Baseball is distinct |

Baseball is the most separable class: it clusters at low ease, low injury risk, and low price. Soccer and Basketball are harder to distinguish on numeric features alone — their primary separator is the *individual brilliance* Likert score and text vocabulary.

![Box plots of ease, injury risk, and log-price by sport class (training split)](../eda_numeric_by_class.png)
*Figure 5: Baseball is visually distinct on all three features. Soccer and Basketball overlap on ease and injury risk, but differ in price (Soccer median \$200 vs. Basketball \$150).*

![Mean Likert scores by sport (training split)](../eda_likert_by_class.png)
*Figure 6: Baseball scores lowest on injury risk and highest on individual brilliance. Soccer scores lowest on individual brilliance. Strategy/planning has the weakest separation.*

**Multi-select features (class-conditional proportions):** Basketball respondents strongly associate the sport with *indoor venues* and *hip-hop/rap* music; Soccer and Baseball are more associated with *outdoor* venues and *summer* season, though Baseball skews more heavily toward *outdoor public spaces* and *summer* while Soccer is spread across seasons.

![Venue, season, and music genre selected fractions per sport (training split)](../eda_multiselect_dists.png)
*Figure 7: Overall frequency of each multi-select option. Most selections are dominated by outdoor/summer/pop-rock, common across all sports.*

![Season fraction selected per sport](../eda_season_by_class.png)  ![Venue fraction selected per sport](../eda_venue_by_class.png)  ![Music genre fraction selected per sport](../eda_music_by_class.png)
*Figure 8: Per-class breakdowns. Basketball is strongly associated with indoor venues and hip-hop. Baseball is dominated by summer and outdoor; Soccer is more evenly spread across seasons.*

**Text features (chi-squared word analysis):** Short free-text responses contain strong sport-specific vocabulary. Top discriminating words: Soccer — *shakira, africa, green, beer* (World Cup cultural associations); Baseball — *hot dogs, blue, ball, excited* (ballpark associations); Basketball — *orange, wings, white* (orange ball, Buffalo Wild Wings). The fact that no single word separates classes cleanly but many words together carry cumulative evidence strongly motivates **Naïve Bayes** and **SVM** model families, which are known to perform well in this high-dimensional, sparse-feature regime.

![Top 12 chi-squared words per sport class (training split)](../eda_top_words.png)
*Figure 9: Most discriminative words by chi-squared score. "Waka" appears in all three panels because "Waka Waka" (Shakira's FIFA World Cup song) is cited across sports; chi-squared scoring filters it appropriately per class.*

These patterns suggest: (1) linear models can exploit the numeric feature separations; (2) NB-based models are well-suited to the sparse text vocabulary; (3) tree models can learn interactions (e.g., indoor AND hip-hop → Basketball) that linear models cannot.

---

## 3 Methodology

### 3.1 Data Split and Cross-Validation

Because each student contributes exactly three rows (one per sport), a naive random row split would leak a student's writing style and answer tendencies from training into validation, inflating scores. For example, if student A's Soccer row goes into the training set and student A's Baseball row goes into validation, the model could learn to recognise student A's handwriting and word choices rather than sport-specific patterns. We therefore split **by student ID**: 80% of students (232 students → 696 rows) form the training set; 20% (58 students → 174 rows) form the held-out test set.

For hyperparameter tuning we apply **5-fold GroupKFold cross-validation** on the training set, again grouped by student ID, so no student's rows appear in both a training fold and its corresponding validation fold. With 232 training students and 5 folds, each fold uses ~186 students for training and ~46 for validation. CV accuracy is averaged across all five folds and used as the tuning signal. The test set is used exactly once — after all tuning — to report final performance.

### 3.2 Preprocessing Pipeline

#### Feature Encoding

**Ease (0–10 numeric):** Treated as a continuous numeric feature. The 7 non-numeric/blank responses (~1%) are replaced by median imputation inside the CV pipeline. StandardScaler is applied so that ease is on the same scale as other features for distance-based and linear models.

**Likert statements (1–5 ordinal):** Each statement ("Success depends heavily on strategy", "Players must be comfortable with a high risk of injury", "Individual brilliance can outweigh teamwork") is encoded as an integer from 1 (Strongly Disagree) to 5 (Strongly Agree). We use **ordinal encoding** rather than one-hot encoding because the Likert scale is ordered — Agree (4) is more than Neutral (3) in a meaningful sense — and treating the scale as numeric preserves this ordering with fewer columns. One-hot encoding would treat each level as independent and discard the ordering. Mode imputation handles the ~1% blanks.

**Multi-select questions (venue, season, music genre):** Each option becomes its own binary column (1 if selected, 0 otherwise), resulting in 7 + 4 + 10 = 21 binary columns. This **multi-hot encoding** is necessary because respondents can select multiple options simultaneously (e.g., "Outdoor public space" AND "School facility"), so a single categorical column cannot represent the answer. We compare whole stripped tokens to avoid partial matches (e.g., "Indoor" matching "Outdoor").

**Price (free-text → numeric):** Price responses are raw text strings such as "Around $100 CAD", "$200–$300", or "I wouldn't pay anything". We parse them in three steps:
1. **Range detection** using `re.search(r"(\d+)\s*[-–]\s*(\d+)")` to find ranges anywhere in the string and return the midpoint.
2. **Single number extraction** using `re.search(r"(\d+(?:\.\d+)?)")` — `re.search` (not `re.match`) is critical here because it finds numbers embedded mid-sentence, e.g. "Around $100 CAD" or "At most 300 dollars".
3. **Zero/unwilling keyword detection** using a compiled regex that catches phrases like "unwilling", "not willing", "nothing", "zero", "wouldn't pay" — these are mapped to \$0 rather than NaN, since the student is expressing a valid preference of zero willingness to pay.

Strings that contain no number and no unwilling keyword (e.g., "Depends on the event") are set to NaN and later imputed inside the CV pipeline. After parsing, we apply winsorization and log1p as described in §2.4.

**Free-text columns (food, colour, song, feeling):** Missing responses are filled with an empty string before vectorization. An empty string contributes zero weight to every word in the TF-IDF matrix, implicitly signalling missingness without requiring a separate indicator column.

#### Why StandardScaler?

After imputation, all numeric and ordinal columns are passed through `StandardScaler`, which subtracts the mean and divides by the standard deviation so that each feature has zero mean and unit variance. This is necessary for models whose loss functions or distance computations are sensitive to feature scale:
- **Softmax / Logistic Regression:** gradient descent updates are proportional to feature magnitudes; a large-scale feature (e.g., raw price in dollars) would dominate the gradient and require a much smaller learning rate.
- **Linear SVM:** the margin width depends on the norm of the weight vector, which is implicitly influenced by feature scale.
- **Naïve Bayes** and **GBDT** are invariant to monotonic rescaling (NB compares probabilities; GBDT uses rank-based splits), so StandardScaler does not affect their predictions but also does not hurt.

The scaler is fitted only on the training portion of each CV fold — fitting it on the whole dataset before splitting would leak validation-fold statistics (mean and standard deviation) into the training process.

#### TF-IDF Vectorization

For free-text responses, we use **TF-IDF (Term Frequency–Inverse Document Frequency)** vectorization. Each word becomes a feature column; its value for a given row is:

TF-IDF(word, row) = (count of word in row) × log(total rows / rows containing word)

The IDF term down-weights words that appear in almost every response (e.g., "sport", "play") and up-weights words that are rare but discriminative (e.g., "shakira", "hotdog"). This is preferable to raw counts because common words would otherwise dominate the feature space without contributing class signal.

Key tuning decisions:
- **`min_df`** (minimum document frequency): words appearing in fewer than `min_df` rows are dropped. This filters out typos and rare words that the model cannot generalise from. Tuned in {3, 5, 10, 20}.
- **`sublinear_tf`**: replaces raw count with 1 + log(count), dampening the effect of a word appearing many times in one response. Tuned as True/False.
- **`ngram_range`**: whether to include individual words only, or also consecutive word pairs (bigrams). Bigrams can capture phrases like "hot dogs" or "World Cup". Tuned as (1,1) or (1,2).
- **`stop_words="english"`**: removes very common English words (the, a, is…) that carry no class signal.

For Naïve Bayes models we use **CountVectorizer** (raw binary or counts) instead of TF-IDF, since NB models the probability of word presence/count directly and the IDF re-weighting is not part of the NB generative model.

### 3.3 Model Families

We trained and tuned four model families. We used sklearn [1] for GBDT, NB, and SVM; PyTorch for MLP; and a custom `NBTransformer` for the NBSVM variant.

#### Family 1 — Gradient Boosted Decision Trees (GBDT)

**Why suited to this data:** While numeric features separate Baseball linearly, Soccer and Basketball share similar numeric profiles and are better separated by feature interactions — e.g., a student who chose "Indoor facility" AND "Hip-hop" is almost certainly describing Basketball, but neither feature alone is sufficient. GBDT builds an ensemble of shallow decision trees sequentially, with each tree correcting the residual errors of the previous ones. Each tree can capture one interaction (a path through the tree corresponds to a conjunction of conditions), and the ensemble accumulates these interactions. GBDT is also invariant to feature scale (it uses rank-order comparisons at each split), so it does not require StandardScaler.

We trained two variants:

**Variant A — sklearn `GradientBoostingClassifier`:** 200 trees, combined text+structured features via `ColumnTransformer`.

| Hyperparameter | Effect | Search range | Best |
|---|---|---|---|
| `max_depth` | Maximum tree depth; deeper = more complex interactions but higher overfitting risk | int [3, 8] | 5 |
| `learning_rate` | Shrinkage per tree; lower = slower learning, better generalisation | [0.01, 0.20] | 0.040 |
| `max_features` | Fraction of features sampled at each split; adds randomness | [0.3, 1.0] | 0.37 |
| `subsample` | Fraction of rows per tree (stochastic boosting); reduces variance | [0.6, 1.0] | 0.78 |
| `min_df` (TF-IDF) | Vocabulary size control | {3, 5, 10} | 3 |

Search: RandomizedSearchCV, 60 trials. Best CV: 90.9%.

**Variant B — CatBoost:** Uses symmetric decision trees and a different gradient estimation scheme (Ordered Boosting) that reduces overfitting on small datasets. Run with the same GroupKFold split and TF-IDF text features.

| Hyperparameter | Best |
|---|---|
| `iterations` | 352 |
| `learning_rate` | 0.119 |
| `depth` | 5 |
| `rsm` (feature sampling) | 0.614 |

Best CV: 90.8% — nearly identical to sklearn GBDT (90.9%), confirming the GBDT family result is robust across implementations.

#### Family 2 — Naïve Bayes (3 variants)

**Why suited to this data:** Naïve Bayes models P(features, class) under a conditional independence assumption — given the class, each word appears independently. While this assumption is violated in practice (words co-occur), NB tends to work well on text classification when classes have distinct vocabularies, which the chi-squared analysis (§2.6) confirmed. We also include the 21 binary multi-hot columns alongside text, since NB naturally handles binary features.

**Training details:** All three variants use `CountVectorizer` over combined text plus the 21 multi-hot binary columns. `SelectKBest(chi2)` is applied to reduce noise features.

- **BernoulliNB** models each feature as Bernoulli (present or absent) and estimates P(word present | class). The absence of a word is also informative (e.g., if "shakira" is absent, the response is less likely Soccer). **Won with CV 91.8%.**
- **MultinomialNB** models raw word counts. For these short responses (often 1–5 words), counts rarely exceed 1, giving similar but slightly worse results (CV 90.1%).
- **ComplementNB** estimates probability using all classes except c. Designed for class imbalance — no advantage here since classes are balanced (CV 89.9%).

| Hyperparameter | Effect | Search space | Best (Bernoulli) |
|---|---|---|---|
| `alpha` | Laplace smoothing; prevents zero probabilities for unseen words | 10 log-spaced in [10⁻², 10] | 0.215 |
| `k` (SelectKBest chi²) | Features retained after chi-squared selection | {50, 100, 200, "all"} | all |
| `ngram_range` | Unigrams vs. unigrams+bigrams | {(1,1), (1,2)} | (1,1) |
| `stop_words` | Remove common English words | {None, "english"} | english |
| `min_df` | Minimum document frequency | {3, 5, 10, 20} | 3 |

#### Family 3 — Linear SVM (two variants: LinearSVC and NBSVM)

**Why suited to this data:** The Support Vector Machine finds the maximum-margin hyperplane separating the classes. In a high-dimensional TF-IDF space (thousands of word features), most feature directions are irrelevant and the data is nearly linearly separable in a good projection. The soft-margin formulation (controlled by `C`) allows some misclassifications to avoid overfitting.

**Variant A — LinearSVC:** We use dual-form LinearSVC (`dual=True`) which is preferred when the number of features exceeds the number of samples. Two text configurations were tuned — combined TF-IDF and one vectorizer per column — and the better CV score kept. The per-column approach allows each field its own `min_df` and `sublinear_tf`, which is especially useful because song responses are sparse (many unique artist names) while food responses are denser.

| Hyperparameter | Effect | Search space | Best (separate text) |
|---|---|---|---|
| `C` | Soft-margin regularization | 10 log-spaced in [10⁻², 10²] | 0.139 |
| `ngram_range` | Unigrams vs. bigrams | {(1,1), (1,2)} | (1,1) |
| `stop_words` | Remove common English words | {None, "english"} | english |
| `sublinear_tf` | Dampen high word counts | {True, False} | True (food) |
| `min_df` per column | Minimum document frequency | {3, 5, 10} | 3–5 |

Separate-text variant won (CV 91.7% vs. combined 91.1%).

**Variant B — NBSVM:** Implements Wang & Manning (2012) [2]. TF features are multiplied element-wise by per-word NB log-ratios before the SVM:

weight(word) = max_c |log[ P(word | class=c) / P(word | class≠c) ]|

This pre-weighting amplifies discriminative words and suppresses common words, combining NB's strong text priors with SVM's large-margin robustness. A custom `NBTransformer` sklearn transformer handles this inside the pipeline.

| Hyperparameter | Effect | Search space | Best |
|---|---|---|---|
| `alpha` | NB Laplace smoothing | {0.1, 0.5, 1.0} | 0.1 |
| `C` | SVM soft-margin regularization | 8 log-spaced in [10⁻², 10²] | 0.139 |
| `ngram_range` | Unigrams vs. bigrams | {(1,1), (1,2)} | (1,2) |
| `sublinear_tf` | Dampen high raw word counts | {True, False} | False |
| `min_df` | Minimum document frequency | {3, 5, 10} | 5 |

Best CV: 92.2% — the highest of any single model. Bigrams won, suggesting phrases like "hot dogs" and "world cup" carry signal beyond individual words.

#### Family 4 — MLP (Multilayer Perceptron)

**Why suited to this data:** An MLP can learn non-linear decision boundaries without manually specifying interactions. We include it to test whether a neural model offers any advantage over the linear/tree-based families on this small dataset.

**Training details:** A 1-hidden-layer PyTorch network (128 units, ReLU, dropout). The same structured+TF-IDF features are used as for other families, projected to a dense representation before the hidden layer. Trained with AdamW optimizer, `ReduceLROnPlateau` learning-rate scheduler, and early stopping on a held-out 15% of training students to prevent overfitting.

| Hyperparameter | Search range | Best |
|---|---|---|
| `hidden` units | {64, 128, 256} | 128 |
| `dropout` | [0.3, 0.7] | 0.579 |
| `lr` | [10⁻⁴, 10⁻²] | 9.2×10⁻⁴ |
| `weight_decay` | [10⁻⁴, 10⁻¹] | 0.014 |
| `batch_size` | {16, 32} | 16 |
| `min_df` (TF-IDF) | {3, 5, 10} | 3 |

Best CV: 88.4% — the lowest of the four families. With only 696 training rows, the MLP does not have enough data to outperform well-regularized linear and tree models.

#### Ensemble (Weighted Soft Vote)

A weighted soft-vote over the best variant from each of the four families (GBDT, NB, SVM, MLP). Weights are proportional to each model's CV accuracy. `CalibratedClassifierCV(method="sigmoid", cv=5)` converts LinearSVC and NBSVM decision scores to [0,1] probabilities before averaging — without calibration, one model's large scores would dominate regardless of actual confidence.

P(class | x) = Σ_m (w_m / Σw) × P_m(class | x)

Approximate weights: GBDT ≈ 26%, NB ≈ 27%, SVM (NBSVM) ≈ 27%, MLP ≈ 20% — the higher-CV families receive slightly more weight.

### 3.5 Evaluation Metrics

We report **accuracy** (fraction correctly classified) and **macro-averaged F1** (unweighted mean of per-class F1 scores). Because the classes are perfectly balanced (290 rows each), accuracy and macro-F1 are closely aligned — but we include macro-F1 to show there is no hidden collapse where the model achieves high accuracy by performing well on two classes and poorly on the third. We also report a **confusion matrix** and per-class **precision and recall** for the best single model to identify which class pairs are hardest to separate.

---

## 4 Results

### 4.1 Model Comparison

All models are tuned on the training split (5-fold GroupKFold CV) and evaluated once on the held-out test set. No model selection or tuning decision was based on test results.

| Model | Family | CV Accuracy | Test Accuracy | Test Macro-F1 |
|---|---|---|---|---|
| **Ensemble (weighted soft vote)** | — | *not CV'd* † | **0.9138** | **0.9142** |
| LinearSVC | SVM | 0.9167 | 0.9138 | 0.9138 |
| **NBSVM** | SVM | **0.9223** | 0.8966 | 0.8967 |
| NB (Bernoulli) | NB | 0.9181 | 0.9080 | 0.9084 |
| NB (Multinomial) | NB | 0.9009 | 0.8966 | 0.8966 |
| NB (Complement) | NB | 0.8994 | 0.8966 | 0.8973 |
| GBDT (sklearn) | GBDT | 0.9095 | 0.8966 | 0.8966 |
| CatBoost | GBDT | 0.9082 | 0.8966 | 0.8969 |
| MLP | MLP | 0.8838 | 0.8760 | 0.8758 |

*† The ensemble is assembled from already-tuned individual models and was evaluated only on the held-out test set after all component models were finalized.*

NBSVM leads by CV (92.2%) while LinearSVC leads on the test set (91.4%). With only 174 test examples, a 3-row difference changes accuracy by ~1.7%, so test scores carry meaningful variance; we weight CV heavily for model selection. Both GBDT variants reach identical test accuracy (89.7%), confirming the GBDT family result is not library-specific. MLP trails all other families by 1–2 percentage points, consistent with the small dataset size (696 training rows). The ensemble is the most robust choice as it aggregates complementary errors across all families.

**Chosen final model:** The **ensemble** (test accuracy 91.4%, macro-F1 91.4%). The prediction script implements **BernoulliNB** as a dependency-free inference path, achieving 90.8% test accuracy.

### 4.2 Error Analysis

**NBSVM — per-class metrics (best by CV):**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Soccer | 0.94 | 0.86 | 0.90 | 58 |
| Baseball | 0.85 | 0.91 | 0.88 | 58 |
| Basketball | 0.90 | 0.91 | 0.91 | 58 |
| **macro avg** | **0.90** | **0.90** | **0.90** | 174 |

**Confusion matrices (rows = true, columns = predicted):**

NBSVM:
```
              Soccer  Baseball  Basketball
Soccer            50         6           2
Baseball           1        53           4
Basketball         2         3          53
```

Ensemble:
```
              Soccer  Baseball  Basketball
Soccer            50         5           3
Baseball           0        54           4
Basketball         0         3          55
```

The dominant error is **Soccer predicted as Baseball** (5–6 cases). Baseball has lower precision in NBSVM (0.85) because some Soccer examples are incorrectly labelled as Baseball. The ensemble eliminates all Baseball→Soccer and Basketball→Soccer errors by combining structured-feature models (which place Baseball far from Soccer on ease and price) with text models. The remaining errors — Baseball/Basketball confused with each other — occur when students associate Basketball with vocabulary typical of Baseball settings or vice versa, and when song responses are absent (~12% of Baseball and Basketball rows), leaving only structured features as signal.

### 4.3 Final Model Accuracy Estimate

We estimate the final model's accuracy on the unseen test set at **91%**, supported by:

1. **Held-out test result:** Ensemble achieves 91.38% accuracy, 91.42% macro-F1 on 174 fully held-out examples.
2. **CV stability:** NBSVM folds range narrowly around 92.2%, indicating low variance across student subsets.
3. **Cross-model agreement:** LinearSVC independently achieves 91.4%; NB Bernoulli achieves 90.8%. Convergence across different model families around 90–92% supports this as the true performance range.
4. **Conservative adjustment:** NBSVM's CV (92.2%) overestimates its test accuracy (89.7%), a typical pattern when the survey population and period are fixed. The ensemble closes this gap to <1%.

**Single-number estimate: 91%.**

---

## 5 Contributions and Learning

- **Student 1:** _(describe contributions and lesson learned — ≤ 3 sentences)_
- **Student 2:** _(describe contributions and lesson learned — ≤ 3 sentences)_
- **Student 3:** _(describe contributions and lesson learned — ≤ 3 sentences)_
- **Student 4:** _(describe contributions and lesson learned — ≤ 3 sentences)_

---

## 6 References

[1] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.

[2] S. Wang and C. D. Manning, "Baselines and Bigrams: Simple, Good Sentiment and Topic Classification," in *Proc. ACL*, 2012, pp. 90–94.
