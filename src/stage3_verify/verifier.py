"""Document-grouped logistic span edit verifier and operating-point evaluation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
import math

import numpy as np
from scipy.optimize import minimize


FEATURE_NAMES = (
    "delta_ctc_lp",
    "delta_ctc_per_char",
    "delta_lm_lp",
    "seed_support_frac",
    "beam_support_frac",
    "norm_beam_margin",
    "abs_len_diff",
    "is_matra",
    "is_virama_conjunct",
    "is_nasal",
    "is_base_char",
)


def example_to_features(ex: dict) -> np.ndarray:
    """Convert one candidate-edit dict into the fixed numerical feature vector."""
    struct = ex.get("edit_structure", "MIXED")
    return np.array(
        [
            float(ex.get("delta_ctc_lp", 0.0)),
            float(ex.get("delta_ctc_per_char", 0.0)),
            float(ex.get("delta_lm_lp", 0.0)),
            float(ex.get("seed_support_frac", 0.0)),
            float(ex.get("beam_support_frac", 0.0)),
            float(ex.get("norm_beam_margin", 0.0)),
            float(abs(int(ex.get("edit_len_diff", 0)))),
            1.0 if struct == "MATRA" else 0.0,
            1.0 if struct == "VIRAMA_CONJUNCT" else 0.0,
            1.0 if struct == "NASAL_MOD" else 0.0,
            1.0 if struct == "BASE_CHAR" else 0.0,
        ],
        dtype=np.float64,
    )


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


class SpanEditVerifier:
    """Calibrated L2-regularized logistic verifier for span edit acceptance."""

    def __init__(self, c_reg: float = 1.0):
        self.c_reg = float(c_reg)
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None
        self.bias_: float = 0.0
        self.constant_prob_: float | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SpanEditVerifier":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if X.ndim != 2 or len(X) != len(y) or len(X) == 0:
            raise ValueError("X must be 2D and aligned with nonempty y")

        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.scale_ = np.where(std < 1e-8, 1.0, std)
        Xs = (X - self.mean_) / self.scale_

        pos_rate = float(y.mean())
        if pos_rate == 0.0 or pos_rate == 1.0:
            self.weights_ = np.zeros(X.shape[1], dtype=np.float64)
            self.bias_ = 0.0
            self.constant_prob_ = pos_rate
            return self

        self.constant_prob_ = None
        d = Xs.shape[1]
        reg = 1.0 / max(self.c_reg, 1e-6)
        n = float(len(y))

        def obj(params: np.ndarray) -> tuple[float, np.ndarray]:
            w = params[:d]
            b = params[d]
            logits = Xs @ w + b
            # Binary cross-entropy + L2 weight penalty
            loss_vec = np.logaddexp(0.0, logits) - y * logits
            loss = float(loss_vec.mean()) + 0.5 * reg * float(np.dot(w, w)) / n
            probs = _sigmoid(logits)
            diff = (probs - y) / n
            grad_w = Xs.T @ diff + (reg / n) * w
            grad_b = float(diff.sum())
            return loss, np.concatenate([grad_w, [grad_b]])

        res = minimize(obj, np.zeros(d + 1, dtype=np.float64), jac=True, method="L-BFGS-B")
        self.weights_ = res.x[:d].copy()
        self.bias_ = float(res.x[d])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None or self.weights_ is None:
            raise RuntimeError("SpanEditVerifier must be fit before calling predict_proba")
        X = np.asarray(X, dtype=np.float64)
        if self.constant_prob_ is not None:
            return np.full(len(X), self.constant_prob_, dtype=np.float64)
        Xs = (X - self.mean_) / self.scale_
        return _sigmoid(Xs @ self.weights_ + self.bias_)

    @staticmethod
    def decide(prob: float, *, tau_accept: float = 0.70, tau_retain: float = 0.30) -> str:
        if tau_retain >= tau_accept:
            raise ValueError("tau_retain must be < tau_accept")
        if prob >= tau_accept:
            return "accept"
        if prob <= tau_retain:
            return "retain"
        return "refer"


def _compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_scores = y_score[order]
    i = 0
    while i < len(sorted_scores):
        j = i + 1
        while j < len(sorted_scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    pos_rank_sum = float(ranks[y_true == 1].sum())
    return (pos_rank_sum - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg)


def _compute_average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    n_pos = int((y_true == 1).sum())
    if n_pos == 0:
        return None
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted == 1)
    precisions = tp / np.arange(1, len(y_sorted) + 1)
    return float(precisions[y_sorted == 1].sum() / n_pos)


def score_operating_point(
    examples: Sequence[dict],
    probs: np.ndarray,
    *,
    tau_accept: float,
    tau_retain: float,
) -> dict:
    """Compute edit acceptance precision, harmful edit rate, and referral rate at fixed thresholds."""
    accepted = retained = referred = 0
    acc_beneficial = acc_harmful = acc_neutral = 0
    net_edits_delta = 0

    for ex, p in zip(examples, probs, strict=True):
        action = SpanEditVerifier.decide(float(p), tau_accept=tau_accept, tau_retain=tau_retain)
        delta_ed = int(ex["delta_edits"])  # new_edits - raw_edits (< 0 means beneficial!)
        if action == "accept":
            accepted += 1
            net_edits_delta += delta_ed
            if delta_ed < 0:
                acc_beneficial += 1
            elif delta_ed > 0:
                acc_harmful += 1
            else:
                acc_neutral += 1
        elif action == "retain":
            retained += 1
        else:
            referred += 1

    total = len(examples)
    return {
        "tau_accept": float(tau_accept),
        "tau_retain": float(tau_retain),
        "total": total,
        "accepted": accepted,
        "retained": retained,
        "referred": referred,
        "accepted_beneficial": acc_beneficial,
        "accepted_harmful": acc_harmful,
        "accepted_neutral": acc_neutral,
        "accepted_precision": (acc_beneficial / accepted) if accepted else None,
        "harmful_edit_rate": (acc_harmful / accepted) if accepted else 0.0,
        "referral_rate": (referred / total) if total else 0.0,
        "net_edits_saved": int(-net_edits_delta),
    }


def grouped_cross_fit_evaluate(
    examples: Sequence[dict],
    *,
    stress_distractors: Sequence[dict] = (),
    n_folds: int = 5,
    c_reg: float = 1.0,
) -> dict:
    """Evaluate `SpanEditVerifier` via document-grouped out-of-fold cross-fitting."""
    if not examples:
        raise ValueError("examples must be nonempty")

    doc_indices: dict[str, list[int]] = defaultdict(list)
    for idx, ex in enumerate(examples):
        doc_indices[str(ex.get("document") or f"doc_{idx}")].append(idx)

    eff_folds = min(n_folds, len(doc_indices))
    if eff_folds < 2:
        raise ValueError("Need at least 2 distinct documents for grouped cross-fitting")

    sorted_docs = sorted(doc_indices.items(), key=lambda item: (-len(item[1]), item[0]))
    fold_sizes = [0] * eff_folds
    doc_to_fold: dict[str, int] = {}
    for doc, idxs in sorted_docs:
        f = min(range(eff_folds), key=lambda k: (fold_sizes[k], k))
        doc_to_fold[doc] = f
        fold_sizes[f] += len(idxs)

    X_all = np.vstack([example_to_features(ex) for ex in examples])
    y_all = np.array([1 if int(ex["delta_edits"]) < 0 else 0 for ex in examples], dtype=np.int64)
    oof_probs = np.zeros(len(examples), dtype=np.float64)

    stress_doc_to_fold = doc_to_fold
    oof_stress_probs = np.zeros(len(stress_distractors), dtype=np.float64)
    X_stress = (
        np.vstack([example_to_features(ex) for ex in stress_distractors])
        if stress_distractors
        else None
    )

    fold_weights: list[np.ndarray] = []
    for f in range(eff_folds):
        val_mask = np.array(
            [doc_to_fold[str(ex.get("document") or f"doc_{idx}")] == f for idx, ex in enumerate(examples)],
            dtype=bool,
        )
        train_mask = ~val_mask
        model = SpanEditVerifier(c_reg=c_reg).fit(X_all[train_mask], y_all[train_mask])
        oof_probs[val_mask] = model.predict_proba(X_all[val_mask])
        fold_weights.append(model.weights_)
        if X_stress is not None:
            s_mask = np.array(
                [stress_doc_to_fold.get(str(ex.get("document") or ""), 0) == f for ex in stress_distractors],
                dtype=bool,
            )
            if s_mask.any():
                oof_stress_probs[s_mask] = model.predict_proba(X_stress[s_mask])

    auroc = _compute_auroc(y_all, oof_probs)
    ap = _compute_average_precision(y_all, oof_probs)
    sweep = []
    for tau_a in (0.40, 0.45, 0.50, 0.55, 0.65, 0.70, 0.75, 0.80):
        for tau_r in (0.20, 0.25, 0.30, 0.35, 0.40):
            if tau_r >= tau_a:
                continue
            op = score_operating_point(examples, oof_probs, tau_accept=tau_a, tau_retain=tau_r)
            if stress_distractors:
                s_acc = sum(
                    1 for p in oof_stress_probs if SpanEditVerifier.decide(float(p), tau_accept=tau_a, tau_retain=tau_r) == "accept"
                )
                s_ret = sum(
                    1 for p in oof_stress_probs if SpanEditVerifier.decide(float(p), tau_accept=tau_a, tau_retain=tau_r) == "retain"
                )
                s_ref = len(oof_stress_probs) - s_acc - s_ret
                op["stress_total"] = len(oof_stress_probs)
                op["stress_accepted_harmful"] = s_acc
                op["stress_rejected_retained"] = s_ret
                op["stress_referred"] = s_ref
                op["stress_harmful_block_rate"] = (s_ret + s_ref) / len(oof_stress_probs)
                op["stress_strict_retain_rate"] = s_ret / len(oof_stress_probs)
            sweep.append(op)

    default_op = next(
        (op for op in sweep if math.isclose(op["tau_accept"], 0.70) and math.isclose(op["tau_retain"], 0.30)),
        sweep[0],
    )
    best_net_op = max(
        sweep,
        key=lambda op: (op["net_edits_saved"], -(op["accepted_harmful"]), op["accepted_beneficial"]),
    )
    mean_weights = dict(zip(FEATURE_NAMES, np.mean(fold_weights, axis=0).round(4).tolist()))

    return {
        "n_examples": len(examples),
        "n_beneficial": int((y_all == 1).sum()),
        "n_harmful_or_neutral": int((y_all == 0).sum()),
        "n_documents": len(doc_indices),
        "n_folds": eff_folds,
        "auroc": auroc,
        "average_precision": ap,
        "default_operating_point": default_op,
        "best_net_operating_point": best_net_op,
        "mean_standardized_weights": mean_weights,
        "oof_probs": oof_probs.tolist(),
        "oof_stress_probs": oof_stress_probs.tolist() if stress_distractors else [],
        "sweep": sweep,
    }
