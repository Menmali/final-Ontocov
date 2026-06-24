#!/usr/bin/env python3
"""
validate_framework.py

Compares the OntoCov framework's (ontology-driven) adequacy assessment
against actual logistic-regression classifier performance, subclass by
subclass, on the UCI Heart Disease dataset.

Pipeline
--------
STEP 0  Build the subclass-labelled dataset
        Every ontology subclass becomes a new 0/1 target column
        (label_<Subclass>) appended to the original dataset. This is the
        dataset all downstream comparisons are computed from, and it is
        saved to disk so it can be inspected / reused independently.

STEP 1  Framework assessment (Step 5 of the OntoCov pipeline)
        Column coverage + ontology mapping, unchanged from the framework.

STEP 2  Semantic combination coverage (unchanged).

STEP 3  Raw subclass coverage
        For every subclass: "n out of N records = pct%". This is the plain
        prevalence of the subclass in the data — independent of any EPV /
        adequacy scoring — and is reported before any model is trained.

STEP 4  Per-subclass classifier performance
        Trains one binary logistic-regression classifier per subclass
        target, 5-fold stratified cross-validation. A subclass only enters
        training if it has enough positive samples for 5-fold stratified
        CV (>= N_SPLITS positive cases). Subclasses with 0 samples, or
        with too few samples to stratify into N_SPLITS folds, are marked
        NOT TRAINABLE and are not fit.

STEP 5  Overall model performance (the "misleading" aggregate metric).

STEP 6  Comparison table (framework score vs classifier F1), all subclasses.

STEP 7  Correlation analysis
        Computed ONLY over the subset of subclasses that were actually
        trainable in Step 4. Untrainable subclasses (absent, or too few
        samples to cross-validate) are excluded from the correlation —
        there is no classifier score to correlate against for them.

STEP 8  Plots (adapted to flag which subclasses were/weren't trainable).
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

# Import your framework
from framework.ontology_loader import load_ontology
from framework.ontology_mapper import map_to_ontology
from framework.column_coverage import compute_column_coverage


# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

N_SPLITS = 5                      # 5-fold stratified CV
MIN_POSITIVE_FOR_CV = N_SPLITS    # StratifiedKFold needs >= N_SPLITS members
                                   # in the smallest class, or it raises.


print("=" * 70)
print("  VALIDATION: Framework vs Model Performance (with Semantic Coverage)")
print("=" * 70)

# Load UCI dataset
df = pd.read_csv('data/heart_disease.csv')
print(f"\n[FILE] Loaded UCI dataset: {len(df)} records, {len(df.columns)} columns")

# Load ontology
ontology = load_ontology('ontologies/cardiovascular.json')
print(f"[FILE] Loaded ontology: {len(ontology.attributes)} attributes, {len(ontology.subclasses)} subclasses")


# ──────────────────────────────────────────────────────────────────────────────
# Subclass detection functions (mirrors the ontology rules in cardiovascular.json)
# ──────────────────────────────────────────────────────────────────────────────

def is_silent_ischaemia(row):
    return (row['cp'] == 4) and (row['exang'] == 0) and (row['num'] >= 1)

def is_severe_ischaemia(row):
    return (row['oldpeak'] > 3) and (row['thalach'] < 120) and (row['thal'] != 3) and (row['ca'] >= 2)

def is_high_risk_cad(row):
    return (row['trestbps'] >= 140) and (row['chol'] >= 240) and (row['fbs'] == 1) and (row['sex'] == 1) and (row['age'] >= 45)

def is_stable_angina(row):
    return (row['cp'] == 1) and (row['exang'] == 0) and (row['oldpeak'] <= 1) and (row['thal'] == 3) and (row['ca'] == 0)

def is_non_cardiac_chest_pain(row):
    return (row['cp'] == 3) and (row['exang'] == 0) and (row['oldpeak'] <= 0)

def is_st_depression_risk(row):
    return (row['slope'] == 2) and (row['oldpeak'] >= 2) and (row['thalach'] < 140)

# Keys here MUST match mapping.subclass_results[i].short_label exactly,
# otherwise the comparison_df lookup later silently falls back to F1=0.0
# instead of the real classifier score.
subclass_functions = {
    'Silent Ischaemia': is_silent_ischaemia,
    'Severe Ischaemia': is_severe_ischaemia,
    'High-Risk CAD':    is_high_risk_cad,
    'Stable Angina':    is_stable_angina,
    'Non-Cardiac':      is_non_cardiac_chest_pain,
    'ST-Depression':    is_st_depression_risk,
}


# ──────────────────────────────────────────────────────────────────────────────
# STEP 0 : Build the subclass-labelled dataset (subclasses become 0/1 targets)
# ──────────────────────────────────────────────────────────────────────────────

print("\n" + "─" * 70)
print("  STEP 0: Building Subclass-Labelled Dataset")
print("─" * 70)

df_with_labels = df.copy()
label_columns = {}   # short_label -> column name

for name, func in subclass_functions.items():
    col_name = f"label_{name.replace(' ', '_').replace('-', '_')}"
    df_with_labels[col_name] = df_with_labels.apply(func, axis=1).astype(int)
    label_columns[name] = col_name

os.makedirs('data', exist_ok=True)
labelled_path = 'data/heart_disease_with_subclass_labels.csv'
df_with_labels.to_csv(labelled_path, index=False)

print(f"\n  Added {len(subclass_functions)} target columns (one per subclass):")
for name, col in label_columns.items():
    n_pos = int(df_with_labels[col].sum())
    print(f"    {col:<35} -> {n_pos} positive / {len(df_with_labels)} records")
print(f"\n  [OK] Saved labelled dataset -> {labelled_path}")
print(f"  ({len(df_with_labels)} records, {len(df_with_labels.columns)} columns:"
      f" {len(df.columns)} original + {len(subclass_functions)} subclass targets)")


# ──────────────────────────────────────────────────────────────────────────────
# STEP 1 : Run the framework assessment (uses the ORIGINAL df, with NaNs intact
#          — the framework's own missing-value handling is what's being tested)
# ──────────────────────────────────────────────────────────────────────────────

print("\n" + "─" * 70)
print("  STEP 1: Framework Assessment")
print("─" * 70)

col_cov = compute_column_coverage(df, ontology)
mapping = map_to_ontology(df, ontology, col_cov)

print(f"\n  Overall Framework Score: {mapping.overall_score:.3f}")
print(f"  Verdict: {mapping.verdict.upper()}")
print(f"  Disqualified: {'YES' if mapping.disqualified else 'NO'}\n")

print("  Per-subclass scores (EPV, from the framework):")
for r in mapping.subclass_results:
    if r.adequate:
        status = "[OK] ADEQUATE"
    elif r.covered:
        status = "[WARN] PRESENT"
    else:
        status = "[FAIL] ABSENT"
    print(f"    {r.short_label:<25} EPV={r.epv_score:.2f}  samples={r.sample_count:>3}  {status}")


# ──────────────────────────────────────────────────────────────────────────────
# STEP 2 : Semantic Combination Coverage (The "Gap" Dimension) — unchanged
# ──────────────────────────────────────────────────────────────────────────────

print("\n" + "─" * 70)
print("  STEP 2: Semantic Combination Coverage (The Hidden Gap)")
print("─" * 70)

print("\n  Semantic coverage reveals how much of the clinical feature space is covered:")
print("  (As attributes are added, the combination space grows exponentially)")

for s in mapping.semantic_stages:
    if s.expected_combinations > 0:
        attrs = " × ".join(s.attributes)
        print(f"    Stage {s.stage}: {attrs:<35} {s.observed_combinations}/{s.expected_combinations} combinations covered = {s.score:.1%}")

final_sem_cov = mapping.semantic_coverage
print(f"\n  [DATA] Final stage coverage: {final_sem_cov:.1%}")
print(f"  [DATA] Theoretical maximum for this dataset size: {mapping.semantic_stages[-1].theoretical_max / mapping.semantic_stages[-1].expected_combinations:.1%}")

if final_sem_cov < 0.5:
    print("\n  [WARN] Less than half of all possible clinical profiles are represented!")
    print("         This means the dataset is missing many realistic patient scenarios.")
elif final_sem_cov < 0.75:
    print("\n  [WARN] Only about two-thirds of possible clinical profiles are represented.")
    print("         Some realistic patient scenarios are missing.")
else:
    print("\n  [OK] The dataset covers most clinical profiles given its size.")


# ──────────────────────────────────────────────────────────────────────────────
# STEP 3 : Raw subclass coverage  —  "n out of N records = pct%"
# ──────────────────────────────────────────────────────────────────────────────

print("\n" + "─" * 70)
print("  STEP 3: Raw Subclass Coverage (plain prevalence, no scoring)")
print("─" * 70)

N_total = len(df_with_labels)
print(f"\n  {'Subclass':<22} {'Coverage'}")
print(f"  {'─'*22} {'─'*40}")

coverage_stats = {}
for name, col in label_columns.items():
    n_pos = int(df_with_labels[col].sum())
    pct = (n_pos / N_total * 100) if N_total else 0.0
    coverage_stats[name] = {'n_positive': n_pos, 'n_total': N_total, 'pct': pct}
    print(f"  {name:<22} {n_pos} out of {N_total} = {pct:.2f}%")


# ──────────────────────────────────────────────────────────────────────────────
# STEP 4 : Per-subclass classifier performance, target by target
#          Only subclasses with enough positive cases for 5-fold stratified
#          CV are actually trained (n_positive >= N_SPLITS).
# ──────────────────────────────────────────────────────────────────────────────

print("\n" + "─" * 70)
print(f"  STEP 4: Classifier Performance, Target by Target ({N_SPLITS}-fold stratified CV)")
print("─" * 70)

features = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
            'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
X = df_with_labels[features].copy()
X = pd.get_dummies(X, drop_first=True)
X_numpy = X.to_numpy(copy=True)

imputer = SimpleImputer(strategy='median')
X_imputed = imputer.fit_transform(X_numpy)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

classifier_results = {}     # name -> dict(f1, recall, precision, samples, trainable, reason)

for name, col in label_columns.items():
    y = df_with_labels[col]
    n_positive = int(y.sum())

    if n_positive == 0:
        classifier_results[name] = {
            'f1': None, 'recall': None, 'precision': None,
            'samples': 0, 'trainable': False,
            'reason': 'no positive cases — subclass absent from this dataset',
        }
        print(f"  {name:<22} NOT TRAINABLE  (0 positive cases — subclass absent)")
        continue

    if n_positive < MIN_POSITIVE_FOR_CV:
        classifier_results[name] = {
            'f1': None, 'recall': None, 'precision': None,
            'samples': n_positive, 'trainable': False,
            'reason': (f'only {n_positive} positive case(s) — below the '
                       f'{MIN_POSITIVE_FOR_CV} needed to stratify {N_SPLITS}-fold CV'),
        }
        print(f"  {name:<22} NOT TRAINABLE  ({n_positive} positive case(s) — "
              f"need >= {MIN_POSITIVE_FOR_CV} for {N_SPLITS}-fold stratified CV)")
        continue

    # Trainable: run 5-fold stratified cross-validation
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    clf = LogisticRegression(max_iter=1000, random_state=42)
    y_pred = cross_val_predict(clf, X_scaled, y, cv=skf, method='predict')

    f1 = f1_score(y, y_pred, zero_division=0)
    recall = recall_score(y, y_pred, zero_division=0)
    precision = precision_score(y, y_pred, zero_division=0)

    classifier_results[name] = {
        'f1': f1, 'recall': recall, 'precision': precision,
        'samples': n_positive, 'trainable': True, 'reason': '',
    }
    print(f"  {name:<22} F1={f1:.3f}  recall={recall:.3f}  precision={precision:.3f}  "
          f"samples={n_positive:>3}")

n_trainable = sum(1 for r in classifier_results.values() if r['trainable'])
n_skipped   = len(classifier_results) - n_trainable
print(f"\n  {n_trainable}/{len(classifier_results)} subclasses were trainable "
      f"({n_skipped} skipped — insufficient samples for {N_SPLITS}-fold CV).")


# ──────────────────────────────────────────────────────────────────────────────
# STEP 5 : Overall model performance (the "misleading" aggregate metric)
# ──────────────────────────────────────────────────────────────────────────────

print("\n" + "─" * 70)
print("  STEP 5: Overall Model Performance (The Misleading Metric)")
print("─" * 70)

y_binary = (df_with_labels['num'] >= 1).astype(int)

accuracies = cross_val_score(LogisticRegression(max_iter=1000, random_state=42),
                             X_scaled, y_binary, cv=5, scoring='accuracy')
f1_scores_ov = cross_val_score(LogisticRegression(max_iter=1000, random_state=42),
                            X_scaled, y_binary, cv=5, scoring='f1')

print(f"\n  Overall Accuracy: {accuracies.mean():.3f} (+/- {accuracies.std():.3f})")
print(f"  Overall F1-score: {f1_scores_ov.mean():.3f} (+/- {f1_scores_ov.std():.3f})")

print("\n  [WARN] A practitioner looking only at accuracy would conclude:")
print("        'The dataset is adequate — the model achieves 85% accuracy.'")

print("\n  [LOOK] But look at the per-subclass performance:")
for name, res in classifier_results.items():
    if not res['trainable']:
        print(f"       [SKIP] {name}: not trainable — {res['reason']}")
    elif res['f1'] < 0.5:
        print(f"       [FAIL] {name}: F1={res['f1']:.3f} (only {res['samples']} samples)")


# ──────────────────────────────────────────────────────────────────────────────
# STEP 6 : Comparison table (framework score vs classifier F1, ALL subclasses)
# ──────────────────────────────────────────────────────────────────────────────

print("\n" + "─" * 70)
print("  STEP 6: Comparison Table")
print("─" * 70)

comparison = []
for r in mapping.subclass_results:
    if r.short_label not in classifier_results:
        raise KeyError(
            f"No classifier results for subclass '{r.short_label}' — "
            f"check that subclass_functions keys match ontology short_labels "
            f"exactly. Available classifier_results keys: "
            f"{list(classifier_results.keys())}"
        )
    cl = classifier_results[r.short_label]
    cov = coverage_stats[r.short_label]
    comparison.append({
        'Subclass': r.short_label,
        'Samples': r.sample_count,
        'Coverage %': cov['pct'],
        'Framework Score': r.epv_score,
        'Framework Verdict': 'Adequate' if r.adequate else ('Present' if r.covered else 'Absent'),
        'Trainable': cl['trainable'],
        'Classifier F1': cl['f1'],
        'Classifier Recall': cl['recall'],
        'Classifier Precision': cl['precision'],
    })

comparison_df = pd.DataFrame(comparison)
with pd.option_context('display.float_format', lambda v: f'{v:.3f}'):
    print(comparison_df.to_string(index=False))


# ──────────────────────────────────────────────────────────────────────────────
# STEP 7 : Correlation analysis — TRAINABLE SUBCLASSES ONLY
#          Subclasses with 0 samples, or too few to enter 5-fold CV, have no
#          classifier score to correlate against and are excluded here.
# ──────────────────────────────────────────────────────────────────────────────

print("\n" + "─" * 70)
print("  STEP 7: Hypothesis Test — Does Subclass COVERAGE Correlate with Model F1?")
print("─" * 70)
print("\n  Hypothesis: the more a subclass is represented in the dataset")
print("  (coverage %), the better a classifier performs on it (F1).")

trainable_df = comparison_df[comparison_df['Trainable']].copy()
excluded_df  = comparison_df[~comparison_df['Trainable']].copy()

print(f"\n  {len(trainable_df)}/{len(comparison_df)} subclasses entered training "
      f"and are eligible for the correlation test.")
if len(excluded_df) > 0:
    print(f"  Excluded from correlation ({len(excluded_df)}):")
    for _, row in excluded_df.iterrows():
        reason = classifier_results[row['Subclass']]['reason']
        print(f"    - {row['Subclass']:<22} ({reason})")

if len(trainable_df) > 0:
    print(f"\n  {'Subclass':<22} {'Coverage %':<14} {'Classifier F1'}")
    print(f"  {'─'*22} {'─'*14} {'─'*14}")
    for _, row in trainable_df.sort_values('Coverage %', ascending=False).iterrows():
        print(f"  {row['Subclass']:<22} {row['Coverage %']:<14.2f} {row['Classifier F1']:.3f}")

# Robust constant-input detection: ignore NaNs when checking spread.
# (F1 should be numeric for trainable subclasses, but this makes the
# correlation gate safe if any NaNs slip through.)
const_cov = trainable_df['Coverage %'].dropna().nunique()
const_f1  = trainable_df['Classifier F1'].dropna().nunique()
constant_inputs = (
    len(trainable_df) >= 2
    and (const_cov == 1 or const_f1 == 1)
)


if len(trainable_df) >= 2 and not constant_inputs:
    pearson_r, pearson_p = pearsonr(
        trainable_df['Coverage %'].astype(float),
        trainable_df['Classifier F1'].astype(float),
    )

    print(f"\n  Pearson correlation (Coverage % <-> Classifier F1, trainable subclasses only):")
    print(f"    r = {pearson_r:.3f}   (p = {pearson_p:.4f})")

    pearson_r_val = pearson_r
    pearson_p_val = pearson_p

    if pearson_r_val >= 0.7:
        interp = "strong positive — higher coverage clearly associates with better F1."
    elif pearson_r_val >= 0.3:
        interp = "moderate positive — more coverage tends to help, but other factors matter too."
    elif pearson_r_val > -0.3:
        interp = "weak/no relationship — coverage % alone does not explain F1 here."
    elif pearson_r_val > -0.7:
        interp = "moderate negative — unexpected; investigate class difficulty / overlap."
    else:
        interp = "strong negative — unexpected; investigate class difficulty / overlap."
    print(f"    Interpretation: {interp}")
elif constant_inputs:
    pearson_r, pearson_p = float('nan'), float('nan')
    print("\n  [WARN] Coverage % (or Classifier F1) is identical across all "
          "trainable subclasses — Pearson correlation is undefined for a "
          "constant input. There is no spread left to test the coverage-vs-"
          "F1 hypothesis on this run.")
else:
    pearson_r, pearson_p = float('nan'), float('nan')
    print("\n  [WARN] Fewer than 2 trainable subclasses — correlation cannot be computed.")


# ──────────────────────────────────────────────────────────────────────────────
# STEP 8 : Generate plots
# ──────────────────────────────────────────────────────────────────────────────

os.makedirs('validation_results', exist_ok=True)

# Plot 1: Coverage % vs Classifier F1 — the hypothesis test (trainable subclasses only)
if len(trainable_df) >= 1:
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=trainable_df, x='Coverage %', y='Classifier F1', s=200, hue='Subclass')
    if len(trainable_df) >= 2 and not constant_inputs:
        # regression line to visualise the hypothesised relationship
        sns.regplot(data=trainable_df, x='Coverage %', y='Classifier F1',
                    scatter=False, ci=None, color='grey',
                    line_kws={'linestyle': '--', 'alpha': 0.6})
    plt.axhline(0.5, color='red', linestyle='--', alpha=0.7, label='F1 >= 0.5 = Adequate')
    plt.xlabel('Subclass Coverage in Dataset (%)', fontsize=12)
    plt.ylabel('Classifier F1-score (0-1)', fontsize=12)
    title = (f'Dataset Coverage vs Classifier F1 (trainable subclasses only, n={len(trainable_df)})\n'
             f'Hypothesis: higher coverage -> higher F1')
    if len(trainable_df) >= 2 and not constant_inputs:
        title += f'\nPearson r = {pearson_r:.3f}, p = {pearson_p:.4f}'
    elif constant_inputs:
        title += '\nPearson r: undefined (no spread in Coverage % or F1)'
    plt.title(title, fontsize=13)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('validation_results/coverage_vs_classifier.png', dpi=150)
    print(f"\n  [OK] Plot saved: validation_results/coverage_vs_classifier.png")
else:
    print("\n  [SKIP] No trainable subclasses — skipping coverage_vs_classifier.png")

# Plot 2: Semantic Coverage Degradation Curve (unchanged)
plt.figure(figsize=(10, 6))
stages = mapping.semantic_stages
x = [s.stage for s in stages]
y_raw = [s.score * 100 for s in stages]
y_ceil = []
n = len(df)
for s in stages:
    if s.expected_combinations > 0:
        achievable = min(n, s.expected_combinations)
        y_ceil.append(achievable / s.expected_combinations * 100)
    else:
        y_ceil.append(0.0)

plt.plot(x, y_ceil, color='orange', linewidth=2, linestyle='--', label='Theoretical Maximum')
plt.plot(x, y_raw, color='purple', linewidth=2.5, marker='o', markersize=10, label='Actual Coverage')
plt.fill_between(x, y_raw, alpha=0.15, color='purple')

plt.annotate(f'Final: {y_raw[-1]:.1f}%\n(of {stages[-1].expected_combinations} combinations)',
             xy=(6, y_raw[-1]), xytext=(5.5, y_raw[-1] + 15),
             fontsize=10, color='purple',
             arrowprops=dict(arrowstyle='->', color='purple'))

plt.xlabel('Semantic Progression Stage', fontsize=12)
plt.ylabel('Combination Coverage (%)', fontsize=12)
plt.title('Semantic Combination Coverage Degradation\n(Reveals what patient profiles are missing)', fontsize=14)
plt.xticks(x, [f'Stage {i}' for i in x])
plt.ylim(0, 110)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('validation_results/semantic_coverage_curve.png', dpi=150)
print(f"  [OK] Plot saved: validation_results/semantic_coverage_curve.png")

# Plot 3: Combined view — framework assessment summary
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
fig.patch.set_facecolor('white')

# 3a: Per-subclass scores vs samples (trainable bars solid, untrainable hatched/zero)
ax = axes[0, 0]
subclasses = comparison_df['Subclass']
xpos = np.arange(len(subclasses))
width = 0.35
f1_plot_vals = comparison_df['Classifier F1'].fillna(0.0)
ax.bar(xpos - width/2, comparison_df['Framework Score'], width, label='Framework Score', color='blue', alpha=0.7)
bars_f1 = ax.bar(xpos + width/2, f1_plot_vals, width, label='Classifier F1', color='green', alpha=0.7)
# hatch the bars for subclasses that were not trainable, since their F1 is plotted as 0
for bar, trainable in zip(bars_f1, comparison_df['Trainable']):
    if not trainable:
        bar.set_hatch('//')
        bar.set_color('lightgrey')
        bar.set_alpha(0.9)
ax.axhline(0.5, color='red', linestyle='--', alpha=0.5, label='Threshold')
ax.set_xticks(xpos)
ax.set_xticklabels(subclasses, rotation=45, ha='right', fontsize=9)
ax.set_ylim(0, 1.1)
ax.set_ylabel('Score')
ax.set_title('Framework Score vs Classifier F1 by Subclass\n(hatched = not trainable, no F1 available)')
ax.legend()
ax.grid(alpha=0.3)

# 3b: Sample counts (color = adequacy / trainability)
ax = axes[0, 1]


def _bar_color(samples, trainable):
    if not trainable:
        return 'red'
    return 'green' if samples >= 20 else 'orange'


colors = [_bar_color(s, t) for s, t in zip(comparison_df['Samples'], comparison_df['Trainable'])]
ax.bar(xpos, comparison_df['Samples'], color=colors, alpha=0.7)
ax.axhline(20, color='green', linestyle='--', alpha=0.7, label='EPV Threshold (20)')
ax.axhline(MIN_POSITIVE_FOR_CV, color='red', linestyle=':', alpha=0.7,
           label=f'Min for {N_SPLITS}-fold CV ({MIN_POSITIVE_FOR_CV})')
ax.set_xticks(xpos)
ax.set_xticklabels(subclasses, rotation=45, ha='right', fontsize=9)
ax.set_ylabel('Sample Count')
ax.set_title('Sample Count per Subclass\n(red = not trainable, orange = trainable but < EPV 20, green = adequate)')
ax.legend()
ax.grid(alpha=0.3)

# 3c: Semantic coverage degradation
ax = axes[1, 0]
ax.plot(x, y_ceil, color='orange', linewidth=2, linestyle='--', label='Theoretical Max')
ax.plot(x, y_raw, color='purple', linewidth=2.5, marker='o', markersize=8, label='Actual Coverage')
ax.fill_between(x, y_raw, alpha=0.15, color='purple')
ax.set_xticks(x)
ax.set_xticklabels([f'Stage {i}' for i in x])
ax.set_ylabel('Coverage (%)')
ax.set_title('Semantic Combination Coverage')
ax.legend()
ax.grid(alpha=0.3)

# 3d: Summary text
ax = axes[1, 1]
ax.axis('off')

n_absent      = len([r for r in mapping.subclass_results if not r.covered])
n_underrep    = len([r for r in mapping.subclass_results if r.covered and not r.adequate])
n_skipped_cv  = len(excluded_df)

if len(trainable_df) >= 2 and not constant_inputs:
    corr_line = f"r = {pearson_r:.3f}  (p = {pearson_p:.4f})"
elif constant_inputs:
    corr_line = "undefined (no coverage/F1 spread)"
else:
    corr_line = "n/a (<2 trainable subclasses)"

summary_text = f"""
FRAMEWORK VALIDATION SUMMARY

Overall Framework Score: {mapping.overall_score:.3f}
Verdict: {mapping.verdict.upper()}
Semantic Coverage (Stage 6): {mapping.semantic_coverage:.1%}

Model Performance (overall, num>=1 target):
  Overall Accuracy: {accuracies.mean():.3f}
  Overall F1-score: {f1_scores_ov.mean():.3f}

Trainable subclasses: {n_trainable}/{len(classifier_results)}
  (skipped for CV: {n_skipped_cv} — too few / zero positive samples)

Hypothesis test  (Coverage % <-> Classifier F1):
  Pearson correlation, trainable subclasses only: {corr_line}

KEY INSIGHT:
  Model accuracy suggests dataset is "good" ({accuracies.mean():.0%}).
  Framework reveals:
    [FAIL] {n_absent} subclasses absent
    [WARN] {n_underrep} subclasses under-represented
    [SKIP] {n_skipped_cv} subclasses could not even be cross-validated
    [DATA] {mapping.semantic_coverage:.1%} of clinical profiles covered
"""
ax.text(0.05, 0.95, summary_text, transform=ax.transAxes, fontsize=10.5,
        verticalalignment='top', fontfamily='monospace')

plt.tight_layout()
plt.savefig('validation_results/full_validation_summary.png', dpi=150)
print(f"  [OK] Plot saved: validation_results/full_validation_summary.png")


# ──────────────────────────────────────────────────────────────────────────────
# STEP 9 : Final Summary
# ──────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("  VALIDATION SUMMARY")
print("=" * 70)

print(f"""
  [DATA] Model Performance (overall):
     Accuracy: {accuracies.mean():.3f}
     F1-score: {f1_scores_ov.mean():.3f}

  [FRAME] Your Framework:
     Overall Score: {mapping.overall_score:.3f}
     Verdict: {mapping.verdict.upper()}
     Semantic Coverage (Stage 6): {mapping.semantic_coverage:.1%}

  [LOOK] Hidden Gaps Revealed by Framework:
     [FAIL] {n_absent} subclasses completely absent
     [WARN] {n_underrep} subclasses under-represented (below EPV)
     [SKIP] {n_skipped_cv} subclasses could not be cross-validated at all
     [DATA] {mapping.semantic_coverage:.1%} of clinical profiles covered (out of {mapping.semantic_stages[-1].expected_combinations} possible)

  [TARGET] Key Insight:
     Model accuracy suggests the dataset is "good" ({accuracies.mean():.0%}).
     Your framework reveals multiple gaps that model performance alone hides,
     and {n_skipped_cv} of those gaps are so severe that a classifier could not
     even be cross-validated for that subgroup — there is no F1 score to report.

  [OK] Hypothesis Test Result — Coverage % <-> Classifier F1 (trainable subclasses only):
     Pearson correlation:  {corr_line}

  [IDEA] Conclusion:
     Dataset readiness should NOT be evaluated solely by model performance.
     Domain representativeness (caught by your framework) is essential.
     A dataset can achieve {accuracies.mean():.0%} accuracy and still fail on
     critical patient subgroups — some so badly that no classifier can even
     be trained and validated for them.
""")

print(f"\n[FILE] Labelled dataset already saved (Step 0): {labelled_path}")

print("\n  [FILE] Results saved to: validation_results/")
print("  [DATA] Plots:")
print("     - coverage_vs_classifier.png  (trainable subclasses only — the hypothesis test)")
print("     - semantic_coverage_curve.png")
print("     - full_validation_summary.png")
print("=" * 70)