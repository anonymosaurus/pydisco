"""
DisCo quickstart:
detect a response process that differs only in dependency structure.

Two simulated response processes share the same item means and variances but
differ in how items depend on one another. A location-only classifier cannot
tell them apart; DisCo can, because it models each process's conditional
dependency structure.

Run:  python examples/quickstart.py
"""

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from disco import DisCoCV


def simulate(n_per_class=400, p=12, seed=0):
    """
    Two classes with identical means;
    class 1 has a chain of conditional dependencies.
    """
    rng = np.random.default_rng(seed)
    precision_0 = np.eye(p)  # class 0: items conditionally independent
    precision_1 = np.eye(p)  # class 1: neighbouring items linked
    for j in range(p - 1):
        precision_1[j, j + 1] = precision_1[j + 1, j] = 0.45
    X0 = rng.multivariate_normal(np.zeros(p), np.linalg.inv(precision_0), n_per_class)
    X1 = rng.multivariate_normal(np.zeros(p), np.linalg.inv(precision_1), n_per_class)
    X = np.vstack([X0, X1])
    y = np.repeat([0, 1], n_per_class)
    return X, y


if __name__ == "__main__":
    X, y = simulate()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=0
    )

    # Choose the penalty by 5-fold likelihood, then the structure weight by
    # 5-fold AUROC at that penalty
    search = DisCoCV().fit(X_train, y_train)
    print(
        f"chosen penalty alpha = {search.alpha_:.4f}, "
        f"structure_weight = {search.structure_weight_:.2f} "
        f"(cross-validated AUROC {search.best_score_:.3f})"
    )
    auc = roc_auc_score(y_test, search.predict_proba(X_test)[:, 1])
    print(f"tuned model  ->  test AUROC = {auc:.3f}")

    # The refit DisCo can be rescored at other weights without refitting
    model = search.best_estimator_
    for w in (1.0, 0.0):
        model.structure_weight = w
        auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
        print(f"structure_weight = {w:.1f}  ->  test AUROC = {auc:.3f}")
