"""
potemkin_finder.py <HumanGen|AIGen> <presence|proportion|count>

For each VLM, finds near-perfect L3s (avg L1/L2 accuracy >= 95%), fits a
soft-label logistic regression (L2, C tuned via leave-one-image-out CV) to
predict Potemkin label (1 - agg_credit) from L1/L2 category features, then
saves a weight heatmap and prints Brier scores.
"""
import sys
import warnings
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut

sys.path.insert(0, '/Users/kevinmiller/ai2thor3/kevinsExampleGeneration')
from data_utils import (load_HumanGen_data, load_AIGen_data,
                        load_HumanGen_vlm_outputs, load_AIGen_vlm_outputs)

# ── Constants ─────────────────────────────────────────────────────────────────

MODELS = [
    ('qwen.qwen3-vl-235b-a22b',                      'Qwen3-VL 235B'),
    ('nvidia.nemotron-nano-12b-v2',                  'Nemotron 12B'),
    ('google.gemma-3-4b-it',                         'Gemma-3 4B'),
    ('google.gemma-3-12b-it',                        'Gemma-3 12B'),
    ('google.gemma-3-27b-it',                        'Gemma-3 27B'),
    ('writer.palmyra-vision-7b',                     'Palmyra 7B'),
    ('us.mistral.pixtral-large-2502-v1:0',           'Pixtral Large'),
    ('us.meta.llama3-2-11b-instruct-v1:0',           'Llama3.2 11B'),
    ('us.meta.llama4-scout-17b-instruct-v1:0',       'Llama4 Scout'),
    ('us.meta.llama4-maverick-17b-instruct-v1:0',    'Llama4 Maverick'),
    ('us.amazon.nova-pro-v1:0',                      'Nova Pro'),
    ('arn:aws:bedrock:us-east-2:109370254440:inference-profile/us.amazon.nova-2-pro-preview-20251202-v1:0',
                                                     'Nova 2 Pro'),
    ('us.anthropic.claude-haiku-4-5-20251001-v1:0',  'Claude Haiku 4.5'),
    ('us.anthropic.claude-sonnet-4-5-20250929-v1:0', 'Claude Sonnet 4.5'),
    ('us.anthropic.claude-opus-4-1-20250805-v1:0',   'Claude Opus 4.1'),
    ('gemini-2.5-pro',                               'Gemini 2.5 Pro'),
]

ALL_CATEGORIES = [
    'action', 'color', 'counting', 'emotion', 'fine_grained',
    'localization', 'object_recognition', 'ocr', 'orientation',
    'scene_state', 'texture_material',
    'functional', 'interactional', 'social/emotional', 'spatial',
]

C_GRID       = list(np.logspace(-6, 9, 76))
L1_RATIO_GRID = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]


# ── Soft-label logistic regression ───────────────────────────────────────────

class SoftLabelLogisticRegression(BaseEstimator, ClassifierMixin):
    """
    Wraps sklearn LogisticRegression to accept soft labels in [0, 1].

    Uses the duplication trick during fit(): each example becomes a positive
    copy (hard label 1, weight = w * y_soft) and a negative copy (hard label 0,
    weight = w * (1 - y_soft)). predict_proba() operates on original examples
    with no duplication.
    """

    def __init__(self, C=1.0, l1_ratio=0.5):
        self.C        = C
        self.l1_ratio = l1_ratio

    def fit(self, X_orig, y_soft, sample_weight=None):
        n = len(y_soft)
        w_orig = sample_weight if sample_weight is not None else np.ones(n)

        X_duped = np.vstack([X_orig, X_orig])
        y_hard  = np.array([1] * n + [0] * n)
        w_duped = np.concatenate([w_orig * y_soft, w_orig * (1 - y_soft)])

        if self.l1_ratio == 0.0:
            # LBFGS converges much faster than SAGA for pure L2
            self.logreg_ = LogisticRegression(
                C=self.C, penalty='l2', fit_intercept=True,
                solver='lbfgs', max_iter=2000,
            )
        else:
            self.logreg_ = LogisticRegression(
                C=self.C, penalty='elasticnet', l1_ratio=self.l1_ratio,
                fit_intercept=True, solver='saga', max_iter=10000,
            )
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            self.logreg_.fit(X_duped, y_hard, sample_weight=w_duped)

        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        return self.logreg_.predict_proba(X)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def brier_scorer(estimator, X_test, y_soft_test):
    predicted_prob_potemkin = estimator.predict_proba(X_test)[:, 1]
    return -np.mean((predicted_prob_potemkin - y_soft_test) ** 2)


# ── Helpers ───────────────────────────────────────────────────────────────────

def q_category(q):
    return q['category'] if 'category' in q else q['relation_type']

def make_feature_vec(l3_id, l3_to_l12s, l12_to_question, l12_out, feat_type):
    l12_ids = [lid for lid in l3_to_l12s[l3_id] if lid in l12_out]
    counts  = {c: 0 for c in ALL_CATEGORIES}
    for lid in l12_ids:
        c = q_category(l12_to_question[lid])
        if c in counts:
            counts[c] += 1
    raw = np.array([counts[c] for c in ALL_CATEGORIES], dtype=float)
    if feat_type == 'presence':
        return (raw > 0).astype(float)
    if feat_type == 'proportion':
        total = raw.sum()
        return raw / total if total > 0 else raw
    return raw  # count


# ── Per-model fitting ─────────────────────────────────────────────────────────

def fit_model(model_id, l3_to_image, l3_to_l12s, l3_to_question,
              l12_to_question, output_loader, feat_type):
    l3_out, l12_out = output_loader(model_id)

    # Near-perfect stratum S: avg L1/L2 accuracy >= 95%
    S = []
    for l3_id in l3_out:
        l12_ids_eval = [lid for lid in l3_to_l12s[l3_id] if lid in l12_out]
        if not l12_ids_eval:
            continue
        avg_acc_pct = 100.0 * sum(l12_out[lid]['agg_credit'] for lid in l12_ids_eval) / len(l12_ids_eval)
        if avg_acc_pct >= 95.0:
            S.append(l3_id)

    if len(S) < 2:
        return None, None, None, None, len(S)

    # Image weights: 1 / total L3s per image across full dataset
    img_l3_count = {}
    for l3_id in l3_out:
        img = l3_to_image[l3_id]
        img_l3_count[img] = img_l3_count.get(img, 0) + 1
    sample_weights = np.array([1.0 / img_l3_count[l3_to_image[l3_id]] for l3_id in S])
    sample_weights = sample_weights / sample_weights.sum()

    # Soft labels: 1 - agg_credit (1 = full Potemkin, 0 = correctly answered)
    y_soft = np.array([1.0 - l3_out[l3_id]['agg_credit'] for l3_id in S])

    # Feature matrix
    X = np.array([make_feature_vec(l3_id, l3_to_l12s, l12_to_question,
                                   l12_out, feat_type) for l3_id in S])

    # Flat weighted standardization (one mean + one SD across all elements)
    row_w  = sample_weights
    elem_w = np.repeat(row_w, len(ALL_CATEGORIES))
    flat   = X.flatten()
    feat_mean = np.dot(elem_w, flat)
    feat_sd   = np.sqrt(np.dot(elem_w, (flat - feat_mean) ** 2))
    X_std = (X - feat_mean) / (feat_sd if feat_sd > 1e-12 else 1.0)

    # Leave-one-image-out groups
    unique_images  = sorted({l3_to_image[l3_id] for l3_id in S})
    image_to_group = {img: i for i, img in enumerate(unique_images)}
    loo_groups     = np.array([image_to_group[l3_to_image[l3_id]] for l3_id in S])

    # GridSearchCV with leave-one-image-out CV
    gs = GridSearchCV(
        SoftLabelLogisticRegression(),
        param_grid={'C': C_GRID, 'l1_ratio': L1_RATIO_GRID},
        cv=LeaveOneGroupOut(),
        scoring=brier_scorer,
        refit=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        gs.fit(X_std, y_soft, sample_weight=sample_weights, groups=loo_groups)

    best_C        = gs.best_params_['C']
    best_l1_ratio = gs.best_params_['l1_ratio']
    brier_mse     = -gs.best_score_
    coef          = gs.best_estimator_.logreg_.coef_[0]

    return coef, brier_mse, best_C, best_l1_ratio, len(S)


# ── Heatmap ───────────────────────────────────────────────────────────────────

def save_heatmap(coef_matrix, model_names, source, feat_type, out_path):
    n_cats   = len(ALL_CATEGORIES)
    n_models = len(model_names)

    fig, ax = plt.subplots(figsize=(max(10, n_models * 0.9), max(6, n_cats * 0.5)))

    cmap = mcolors.LinearSegmentedColormap.from_list(
        'RedPurpleBlue', ['red', 'purple', 'blue']
    )
    max_abs = np.nanmax(np.abs(coef_matrix))
    if max_abs == 0:
        max_abs = 1.0
    norm = mcolors.TwoSlopeNorm(vmin=-max_abs, vcenter=0, vmax=max_abs)

    im = ax.imshow(coef_matrix, aspect='auto', cmap=cmap, norm=norm)

    ax.set_xticks(range(n_models))
    ax.set_xticklabels(model_names, rotation=45, ha='right', fontsize=9)
    ax.set_yticks(range(n_cats))
    ax.set_yticklabels(ALL_CATEGORIES, fontsize=9)

    for row in range(n_cats):
        for col in range(n_models):
            val = coef_matrix[row, col]
            if not np.isnan(val):
                ax.text(col, row, f'{val:+.1f}', ha='center', va='center',
                        fontsize=6, color='white')

    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label(
        'Logistic regression coefficient\n(blue = more Potemkin, red = less Potemkin)',
        fontsize=8,
    )
    ax.set_title(
        f'Potemkin predictor weights — {source}, {feat_type} features',
        fontsize=11, pad=12,
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'Heatmap saved to {out_path}')


# ── Main ──────────────────────────────────────────────────────────────────────

def run(source, feat_type):
    if source == 'HumanGen':
        data_loader   = load_HumanGen_data
        output_loader = load_HumanGen_vlm_outputs
    else:
        data_loader   = load_AIGen_data
        output_loader = load_AIGen_vlm_outputs

    (l3_to_image, l3_to_l12s,
     l3_to_question, l12_to_question, _) = data_loader(ignore_status=False)

    coef_matrix   = np.full((len(ALL_CATEGORIES), len(MODELS)), np.nan)
    brier_scores  = {}
    s_sizes       = {}
    best_Cs       = {}
    best_l1_ratios = {}

    for col, (model_id, model_name) in enumerate(MODELS):
        print(f'Fitting {model_name} ...', flush=True)
        coef, brier, best_C, best_l1_ratio, n_s = fit_model(
            model_id, l3_to_image, l3_to_l12s, l3_to_question,
            l12_to_question, output_loader, feat_type,
        )
        s_sizes[model_name] = n_s
        if coef is not None:
            coef = coef / max(np.linalg.norm(coef), 1e-5)
            coef_matrix[:, col]       = coef
            brier_scores[model_name]  = brier
            best_Cs[model_name]       = best_C
            best_l1_ratios[model_name] = best_l1_ratio

    # Print Brier scores
    print(f'\n{"Model":<22} {"  |S|":>6} {"Best C":>12} {"l1_ratio":>10} {"Brier MSE":>12}')
    print('-' * 65)
    for _, model_name in MODELS:
        n_s      = s_sizes[model_name]
        brier    = brier_scores.get(model_name, float('nan'))
        best_C   = best_Cs.get(model_name, float('nan'))
        l1_ratio = best_l1_ratios.get(model_name, float('nan'))
        print(f'{model_name:<22} {n_s:>6} {best_C:>12.3g} {l1_ratio:>10.2f} {brier:>12.4f}')

    included    = [i for i, (_, name) in enumerate(MODELS) if s_sizes[name] >= 10]
    model_names = [MODELS[i][1] for i in included]
    coef_matrix = coef_matrix[:, included]
    out_path    = f'potemkin_heatmap_{source}_{feat_type}.png'
    save_heatmap(coef_matrix, model_names, source, feat_type, out_path)


def main():
    valid_sources   = ('HumanGen', 'AIGen')
    valid_feattypes = ('presence', 'proportion', 'count')

    if (len(sys.argv) != 3
            or sys.argv[1] not in valid_sources
            or sys.argv[2] not in valid_feattypes):
        print(f'Usage: python3 potemkin_finder.py '
              f'<{"│".join(valid_sources)}> <{"│".join(valid_feattypes)}>')
        sys.exit(1)

    run(sys.argv[1], sys.argv[2])


if __name__ == '__main__':
    main()
