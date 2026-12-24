import numpy as np
import pytest
from scipy.stats import multivariate_normal
from sklearn.base import clone
from sklearn.exceptions import FitFailedWarning
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

from disco import DisCo, DisCoCV
from disco.core import _make_splits

ALPHA = 0.05  # a small penalty, so the graphs keep their edges


def make_data(n_per_class=300, p=8, mean_shift=0.0, seed=0):
    """Class 0: independent items. Class 1: chain-linked items, optionally shifted in mean."""
    rng = np.random.default_rng(seed)
    prec1 = np.eye(p)
    for j in range(p - 1):
        prec1[j, j + 1] = prec1[j + 1, j] = 0.45
    X0 = rng.multivariate_normal(np.zeros(p), np.eye(p), n_per_class)
    X1 = rng.multivariate_normal(
        np.full(p, mean_shift), np.linalg.inv(prec1), n_per_class
    )
    return np.vstack([X0, X1]), np.repeat([0, 1], n_per_class)


def test_fit_predict_shapes_and_probabilities():
    X, y = make_data()
    model = DisCo(alpha=ALPHA).fit(X, y)
    proba = model.predict_proba(X)
    assert proba.shape == (X.shape[0], 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert set(model.predict(X)) <= {0, 1}
    np.testing.assert_array_equal(model.classes_, [0, 1])


def test_arbitrary_labels_and_multiclass():
    X, _ = make_data()
    rng = np.random.default_rng(1)
    X3 = np.vstack([X, rng.normal(0.8, 1.0, size=(300, X.shape[1]))])
    y3 = np.array(["honest"] * 300 + ["faking"] * 300 + ["careless"] * 300)
    model = DisCo(alpha=ALPHA).fit(X3, y3)
    assert model.predict_proba(X3).shape == (900, 3)
    assert set(model.predict(X3)) <= {"honest", "faking", "careless"}


def test_detects_structure_only_differences():
    """Equal means, different dependency structure: w=1 detects it, w=0 cannot."""
    X, y = make_data(seed=2)
    Xt, yt = make_data(seed=3)
    model = DisCo(alpha=ALPHA).fit(X, y)
    model.structure_weight = 1.0
    auc_structure = roc_auc_score(yt, model.predict_proba(Xt)[:, 1])
    model.structure_weight = 0.0
    auc_location = roc_auc_score(yt, model.predict_proba(Xt)[:, 1])
    assert auc_structure > 0.75
    assert abs(auc_location - 0.5) < 0.1


def test_zero_structure_weight_gives_linear_log_odds():
    """At w=0 every class shares the background precision, so the log-odds are affine in x."""
    X, y = make_data(mean_shift=0.5)
    model = DisCo(alpha=ALPHA, structure_weight=0.0).fit(X, y)
    a, b = X[:50], X[50:100]
    lo = lambda Z: np.diff(model.predict_log_proba(Z), axis=1).ravel()
    np.testing.assert_allclose(lo(0.5 * (a + b)), 0.5 * (lo(a) + lo(b)), atol=1e-8)


def test_retuning_weight_matches_fresh_fit():
    X, y = make_data(mean_shift=0.3)
    fitted = DisCo(alpha=ALPHA).fit(X, y)
    fitted.structure_weight = 0.4
    fresh = DisCo(alpha=ALPHA, structure_weight=0.4).fit(X, y)
    np.testing.assert_allclose(fitted.predict_proba(X), fresh.predict_proba(X))


@pytest.mark.parametrize("w", [-0.1, 1.5])
def test_structure_weight_must_be_in_unit_interval(w):
    X, y = make_data(n_per_class=50)
    model = DisCo(
        alpha=ALPHA, structure_weight=w
    )  # scikit-learn: no checks in __init__
    with pytest.raises(ValueError, match="structure_weight"):
        model.fit(X, y)
    model = DisCo(alpha=ALPHA).fit(X, y)
    model.structure_weight = w  # retuning a fitted model is checked at prediction time
    with pytest.raises(ValueError, match="structure_weight"):
        model.predict(X)


def test_missing_values():
    X, y = make_data()
    X = X.copy()
    X[0, 0] = np.nan
    with pytest.raises(ValueError):
        DisCo(alpha=ALPHA).fit(X, y)
    model = DisCo(alpha=ALPHA, impute_missing=True).fit(X, y)
    assert np.isfinite(model.predict_proba(X)).all()


def test_unfitted_model_raises():
    X, _ = make_data()
    with pytest.raises(ValueError, match="not fitted"):
        DisCo().predict(X)


def test_feature_count_mismatch_raises():
    X, y = make_data()
    model = DisCo(alpha=ALPHA).fit(X, y)
    with pytest.raises(ValueError):
        model.predict(X[:, :-1])


def test_fixed_penalty_is_used_as_given():
    X, y = make_data(n_per_class=150)
    model = DisCo(alpha=0.1).fit(X, y)
    assert model.alpha_ == 0.1
    assert model.alphas_ is None and model.alpha_cv_results_ is None


@pytest.mark.parametrize(
    "params",
    [
        {"alpha": 0},
        {"alpha": -0.1},
        {"alpha": None},
        {"alpha": "cv"},
        {"alpha": True},
        {"max_iter": 0},
        {"alphas": 0},
        {"alphas": 1},
        {"alphas": [0.1, -0.1]},
    ],
)
def test_invalid_parameters_raise_at_fit(params):
    X, y = make_data(n_per_class=50)
    model = DisCo(**params)  # scikit-learn: no checks in __init__
    with pytest.raises(ValueError, match="alpha|max_iter"):
        model.fit(X, y)


# ---------- penalty search by class-conditional likelihood ----------


def heldout_log_likelihood(model, X, y):
    """Mean log-density of each row under its own class, computed independently."""
    Z = model.global_scaler_.transform(X)
    return np.mean(
        [
            multivariate_normal(
                model.means_[c], np.linalg.inv(model.precisions_[c])
            ).logpdf(z)
            for z, c in zip(Z, y)
        ]
    )


def test_penalty_search_matches_search_by_hand():
    """alpha_ maximizes the mean held-out log-likelihood of each row under its
    own class's mean and graph, and the final fit uses it."""
    X, y = make_data(n_per_class=100, mean_shift=0.2)
    alphas = [0.02, 0.1, 0.4]
    cv = StratifiedKFold(3, shuffle=True, random_state=0)
    model = DisCo(alphas=alphas, cv=cv).fit(X, y)

    by_hand = np.zeros((3, 3))
    for f, (tr, te) in enumerate(cv.split(X, y)):
        for i, a in enumerate(alphas):
            # Search fits get 10% of max_iter
            m = DisCo(alpha=a, max_iter=20).fit(X[tr], y[tr])
            by_hand[f, i] = heldout_log_likelihood(m, X[te], y[te])
    for f in range(3):
        np.testing.assert_allclose(
            model.alpha_cv_results_[f"split{f}_test_score"], by_hand[f]
        )
    np.testing.assert_allclose(
        model.alpha_cv_results_["mean_test_score"], by_hand.mean(0)
    )
    np.testing.assert_allclose(model.alpha_cv_results_["alphas"], alphas)
    assert model.alpha_ == alphas[by_hand.mean(0).argmax()]
    assert model.n_splits_ == 3

    fixed = DisCo(alpha=model.alpha_).fit(X, y)
    np.testing.assert_allclose(model.predict_proba(X), fixed.predict_proba(X))


def test_default_penalty_grid_and_reproducibility():
    X, y = make_data(n_per_class=100, mean_shift=0.5)
    a = DisCo(alphas=4, cv=3).fit(X, y)
    b = DisCo(alphas=4, cv=3, n_jobs=2).fit(X, y)
    assert a.alpha_ in a.alphas_
    # The grid ends at the largest sample-size-scaled absolute covariance between
    # two standardized items in any class or in the pooled within-class deviations
    Z = (X - X.mean(0)) / X.std(0)
    parts = [Z[y == c] for c in (0, 1)]
    parts.append(np.vstack([P - P.mean(0) for P in parts]))
    n_bar = len(X) / 2
    off = ~np.eye(X.shape[1], dtype=bool)
    expected = max(
        np.sqrt(len(P) / n_bar) * np.abs(np.cov(P, rowvar=False, bias=True)[off]).max()
        for P in parts
    )
    np.testing.assert_allclose(a.alphas_[-1], expected)
    np.testing.assert_allclose(a.alphas_[0], expected * 0.01)
    np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))


def test_penalty_search_keeps_groups_in_one_fold():
    X, y = make_data(n_per_class=60)
    groups = np.repeat(np.arange(40), 3)  # each group's rows share a class
    DisCo(alphas=2, cv=3).fit(X, y, groups=groups)
    for train, test in _make_splits(3, X, y, groups):
        assert not set(groups[train]) & set(groups[test])


def test_penalty_that_fails_in_a_fold_is_not_chosen():
    """A tiny penalty cannot be fit to a six-row class with 20 items, so it is
    left out of the search with a warning and a workable penalty is chosen."""
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(size=(200, 20)), rng.normal(size=(12, 20))])
    y = np.repeat([0, 1], [200, 12])
    with pytest.warns(FitFailedWarning, match="penalty search scores failed"):
        model = DisCo(alphas=[1e-4, 0.5], cv=2).fit(X, y)
    assert np.isnan(model.alpha_cv_results_["mean_test_score"][0])
    assert model.alpha_ == 0.5


def test_search_that_fails_everywhere_falls_back_to_largest_penalty():
    """A fold whose training rows hold one row of a class cannot be fit."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(44, 4))
    y = np.repeat([0, 1], [40, 4])
    rows = np.arange(44)
    bad_test = np.r_[0:10, 41:44]  # leaves one class-1 row for training
    good_test = np.r_[10:20, 40]
    cv = [
        (np.setdiff1d(rows, bad_test), bad_test),
        (np.setdiff1d(rows, good_test), good_test),
    ]
    with pytest.warns(UserWarning, match="No penalty could be scored"):
        model = DisCo(alphas=3, cv=cv).fit(X, y)
    assert model.alpha_ == model.alphas_[-1]


@pytest.mark.parametrize("estimator", [DisCo(), DisCoCV()])
def test_single_sample_class_raises_before_the_search(estimator, recwarn):
    X, y = make_data(n_per_class=50)
    y[0] = 2
    with pytest.raises(ValueError, match="Class 2 has only 1 sample"):
        estimator.fit(X, y)
    assert not [w for w in recwarn if issubclass(w.category, FitFailedWarning)]


def test_scikit_learn_compatibility():
    X, y = make_data(n_per_class=150)
    model = DisCo(alpha=ALPHA, structure_weight=0.5)
    clone_ = clone(model)
    assert clone_.get_params()["structure_weight"] == 0.5
    scores = cross_val_score(model, X, y, cv=3, scoring="roc_auc")
    assert scores.shape == (3,)


def test_predict_log_proba_is_log_of_predict_proba():
    X, y = make_data(mean_shift=0.3)
    model = DisCo(alpha=ALPHA).fit(X, y)
    np.testing.assert_allclose(
        np.exp(model.predict_log_proba(X)), model.predict_proba(X), atol=1e-12
    )
    np.testing.assert_allclose(np.exp(model.predict_log_proba(X)).sum(axis=1), 1.0)


def test_quiet_by_default(capsys):
    X, y = make_data(n_per_class=100)
    DisCo(alphas=3, cv=2).fit(X, y)
    DisCoCV(alphas=2, structure_weights=2, cv=2).fit(X, y)
    assert capsys.readouterr().out == ""


def test_init_only_stores_parameters():
    model = DisCo()
    assert not hasattr(model, "classes_")


def test_needs_two_classes():
    X, _ = make_data(n_per_class=50)
    with pytest.raises(ValueError, match="at least 2 classes"):
        DisCo(alpha=ALPHA).fit(X, np.zeros(len(X)))


def test_dataframe_feature_names():
    pd = pytest.importorskip("pandas")
    X, y = make_data(n_per_class=50)
    df = pd.DataFrame(X, columns=[f"item{j}" for j in range(X.shape[1])])
    model = DisCo(alpha=ALPHA).fit(df, y)
    np.testing.assert_array_equal(model.feature_names_in_, df.columns)
    with pytest.raises(ValueError, match="feature names"):
        model.predict(df[df.columns[::-1]])


def test_failed_graph_raises_shared_penalty_for_all_graphs():
    """A small class makes the solver fail at a tiny penalty; every graph must be
    refit at the same raised penalty, not just the one that failed."""
    rng = np.random.default_rng(0)
    p = 20
    X = np.vstack([rng.normal(size=(200, p)), rng.normal(size=(6, p))])
    y = np.repeat([0, 1], [200, 6])
    with pytest.warns(UserWarning, match="all graphs were refit"):
        model = DisCo(alpha=1e-4).fit(X, y)
    assert model.alpha_ > 1e-4
    used = [info["alpha_used"] for info in model.get_fit_report().values()]
    used.append(model.pooled_graph_info_["alpha_used"])
    assert used == [model.alpha_] * 3
    assert np.isfinite(model.predict_proba(X)).all()


# ---------- DisCoCV ----------


def test_disco_cv_matches_search_by_hand():
    """The penalty is DisCo's likelihood choice on the same folds, the weight has
    the best mean held-out AUROC at that penalty, and the refit model is DisCo at
    the chosen pair."""
    X, y = make_data(n_per_class=100, mean_shift=0.2)
    alphas, weights = [0.02, 0.1, 0.4], [0.0, 0.5, 1.0]
    cv = StratifiedKFold(3, shuffle=True, random_state=0)
    model = DisCoCV(alphas=alphas, structure_weights=weights, cv=cv).fit(X, y)

    assert model.alpha_ == DisCo(alphas=alphas, cv=cv).fit(X, y).alpha_
    by_hand = np.zeros((3, 3))
    for f, (tr, te) in enumerate(cv.split(X, y)):
        m = DisCo(alpha=model.alpha_, max_iter=20).fit(X[tr], y[tr])
        for j, w in enumerate(weights):
            m.structure_weight = w
            by_hand[f, j] = roc_auc_score(y[te], m.predict_proba(X[te])[:, 1])
    for f in range(3):
        np.testing.assert_allclose(
            model.cv_results_[f"split{f}_test_score"], by_hand[f]
        )
    mean = by_hand.mean(axis=0)
    np.testing.assert_allclose(model.cv_results_["mean_test_score"], mean)
    np.testing.assert_allclose(model.cv_results_["param_structure_weight"], weights)
    assert model.best_params_ == {
        "alpha": model.alpha_,
        "structure_weight": weights[mean.argmax()],
    }
    assert model.cv_results_["rank_test_score"][model.best_index_] == 1

    refit = DisCo(alpha=model.alpha_, structure_weight=model.structure_weight_)
    refit.fit(X, y)
    np.testing.assert_allclose(model.predict_proba(X), refit.predict_proba(X))


def test_disco_cv_default_grids_and_reproducibility():
    X, y = make_data(n_per_class=100, mean_shift=0.2)
    a = DisCoCV(alphas=4, structure_weights=5, cv=3).fit(X, y)
    b = DisCoCV(alphas=4, structure_weights=5, cv=3, n_jobs=2).fit(X, y)
    assert a.n_splits_ == 3
    assert a.cv_results_["mean_test_score"].shape == (5,)
    assert a.alpha_cv_results_["mean_test_score"].shape == (4,)
    np.testing.assert_allclose(a.structure_weights_, np.linspace(0, 1, 5))
    np.testing.assert_allclose(a.alphas_, DisCo(alphas=4, cv=3).fit(X, y).alphas_)
    np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))


def test_disco_cv_keeps_groups_in_one_fold():
    X, y = make_data(n_per_class=60)
    groups = np.repeat(np.arange(40), 3)  # each group's rows share a class
    model = DisCoCV(alphas=2, structure_weights=3, cv=3).fit(X, y, groups=groups)
    assert model.alpha_ == DisCo(alphas=2, cv=3).fit(X, y, groups=groups).alpha_


def test_disco_cv_multiclass_and_custom_scoring():
    X, _ = make_data(n_per_class=100)
    rng = np.random.default_rng(1)
    X3 = np.vstack([X, rng.normal(0.8, 1.0, size=(100, X.shape[1]))])
    y3 = np.array(["honest"] * 100 + ["faking"] * 100 + ["careless"] * 100)
    model = DisCoCV(alphas=2, structure_weights=3, cv=3).fit(X3, y3)
    assert model.predict_proba(X3).shape == (300, 3)
    acc = DisCoCV(alphas=2, structure_weights=3, cv=3, scoring="accuracy")
    acc.fit(X3, y3)
    assert 0 <= acc.best_score_ <= 1
    # The penalty does not depend on the scoring
    assert acc.alpha_ == model.alpha_


def test_disco_cv_sorts_the_weights():
    X, y = make_data(n_per_class=60, mean_shift=0.2)
    model = DisCoCV(alphas=2, structure_weights=[1.0, 0.0, 0.5], cv=2).fit(X, y)
    np.testing.assert_array_equal(model.structure_weights_, [0.0, 0.5, 1.0])
    np.testing.assert_array_equal(
        model.cv_results_["param_structure_weight"], [0.0, 0.5, 1.0]
    )


@pytest.mark.parametrize(
    "params",
    [
        {"structure_weights": [0.5, 1.2]},
        {"structure_weights": 0},
        {"alphas": [0.1, -0.1]},
        {"alphas": [0.1, np.inf]},
        {"alphas": 0},
        {"alphas": 1},
        {"max_iter": 0},
    ],
)
def test_disco_cv_rejects_invalid_grids(params):
    X, y = make_data(n_per_class=50)
    with pytest.raises(ValueError):
        DisCoCV(**params).fit(X, y)


def test_indefinite_precision_with_positive_det_rejected():
    """An indefinite matrix with an even number of negative eigenvalues has
    det > 0, so Cholesky must catch it."""
    X, y = make_data(n_per_class=50, p=4)
    model = DisCo(alpha=ALPHA).fit(X, y)
    indefinite = np.diag([-1.0, -1.0, 1.0, 1.0])
    assert np.linalg.slogdet(indefinite)[0] > 0
    with pytest.raises(ValueError, match="not positive definite"):
        model._gaussian_log_likelihood(X, np.zeros(4), indefinite)


@pytest.mark.parametrize(
    "params",
    [
        {"alpha": np.inf},
        {"alpha": np.nan},
        {"alphas": [0.1, np.inf]},
        {"structure_weight": True},
        {"structure_weight": np.nan},
    ],
)
def test_nonfinite_and_bool_params_raise(params):
    X, y = make_data(n_per_class=50)
    with pytest.raises(ValueError):
        DisCo(**params).fit(X, y)


def test_all_nan_column_with_impute_missing_raises():
    X, y = make_data(n_per_class=50)
    X = X.copy()
    X[:, 0] = np.nan
    with pytest.raises(ValueError, match="entirely missing"):
        DisCo(alpha=ALPHA, impute_missing=True).fit(X, y)
    with pytest.raises(ValueError, match="entirely missing"):
        DisCoCV(alphas=2, structure_weights=2, cv=2, impute_missing=True).fit(X, y)


def test_convergence_warning_surfaced_on_final_fit_only():
    from sklearn.exceptions import ConvergenceWarning

    X, y = make_data(n_per_class=100, p=12)
    with pytest.warns(ConvergenceWarning):
        DisCo(alpha=0.001, max_iter=1).fit(X, y)


def test_score_fold_fails_fast_on_unworkable_alpha():
    from disco.core import _make_splits, _score_fold

    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(size=(200, 20)), rng.normal(size=(12, 20))])
    y = np.repeat([0, 1], [200, 12])
    splits = _make_splits(2, X, y, None)
    tr, te = splits[0]
    est = DisCo(alphas=[1e-4, 0.5], cv=2)
    calls = 0
    orig = DisCo._fit_graph

    def counting_fit_graph(self, emp_cov, alpha, *, alpha_diag=None, _warnings=None):
        nonlocal calls
        calls += 1
        return orig(self, emp_cov, alpha, alpha_diag=alpha_diag, _warnings=_warnings)

    DisCo._fit_graph = counting_fit_graph
    try:
        ll, scores = _score_fold(est, X, y, tr, te, 1e-4)
    finally:
        DisCo._fit_graph = orig
    assert np.isnan(ll)
    assert scores.size == 0
    # Must abort on attempt 0 without 50x retries (at most 3 graphs in attempt 0)
    assert calls <= 3


def test_unscaled_large_variance_retry_step_scales():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(size=(200, 20)), rng.normal(size=(6, 20))]) * 100.0
    y = np.repeat([0, 1], [200, 6])
    with pytest.warns(UserWarning, match="all graphs were refit"):
        model = DisCo(alpha=500.0, scale_data=False).fit(X, y)
    assert not model.used_identity_fallback_
    assert model.alpha_ > 501.0
    assert np.isfinite(model.predict_proba(X)).all()


def test_imbalanced_offdiag_penalty_scaling_with_shared_diagonal():
    """On imbalanced classes, alpha_used (diagonal shift) is shared across all
    graphs while alpha_offdiag scales as alpha * sqrt(n_bar / n_g)."""
    from sklearn.covariance import empirical_covariance, graphical_lasso

    X_full, y_full = make_data(n_per_class=200, p=8, mean_shift=0.0, seed=7)
    X = np.vstack([X_full[y_full == 0][:180], X_full[y_full == 1][:20]])
    y = np.repeat([0, 1], [180, 20])
    alpha = 0.1
    model = DisCo(alpha=alpha).fit(X, y)

    report = model.get_fit_report()
    assert report[0]["alpha_used"] == alpha
    assert report[1]["alpha_used"] == alpha
    assert model.pooled_graph_info_["alpha_used"] == alpha
    assert np.isclose(report[0]["alpha_offdiag"], alpha * np.sqrt(100 / 180))
    assert np.isclose(report[1]["alpha_offdiag"], alpha * np.sqrt(100 / 20))
    assert np.isclose(model.pooled_graph_info_["alpha_offdiag"], alpha * np.sqrt(100 / 200))

    Z = model.global_scaler_.transform(X)
    for c, n_c in ((0, 180), (1, 20)):
        S_c = empirical_covariance(Z[y == c])
        _, P_expected = graphical_lasso(
            S_c + alpha * np.eye(8), alpha=alpha * np.sqrt(100 / n_c), max_iter=200
        )
        P_expected = 0.5 * (P_expected + P_expected.T)
        np.testing.assert_allclose(model.precisions_[c], P_expected, atol=1e-10)

    # On balanced classes, both classes receive alpha_offdiag == alpha_used
    X_bal = np.vstack([X_full[y_full == 0][:100], X_full[y_full == 1][:100]])
    y_bal = np.repeat([0, 1], [100, 100])
    bal_model = DisCo(alpha=alpha).fit(X_bal, y_bal)
    bal_report = bal_model.get_fit_report()
    assert bal_report[0]["alpha_offdiag"] == alpha
    assert bal_report[1]["alpha_offdiag"] == alpha
    assert np.isclose(bal_model.pooled_graph_info_["alpha_offdiag"], alpha / np.sqrt(2))


def test_channel_divergence_defaults_and_identities():
    """Fitted DisCo and DisCoCV expose d_level_, d_dep_, d_total_, and dep_share_ by default."""
    X, y = make_data(n_per_class=120, p=8, mean_shift=0.8, seed=11)
    model = DisCo(alpha=0.1, structure_weight=0.6).fit(X, y)

    assert model.d_level_ >= 0.0
    assert model.d_dep_ >= 0.0
    assert np.isclose(model.d_total_, model.d_level_ + model.d_dep_)
    assert np.isclose(model.dep_share_, model.d_dep_ / model.d_total_)
    assert 0.0 <= model.dep_share_ <= 1.0

    # At w = 0, precision matrices are identical so d_dep == 0, dep_share == 0, pct_dep == 0
    d0 = model.channel_divergence(structure_weight=0.0)
    assert d0["d_dep"] == 0.0
    assert d0["dep_share"] == 0.0
    assert d0["pct_dep"] == 0.0
    assert d0["d_level"] > 0.0
    assert np.isclose(d0["d_total"], d0["d_level"])

    # Manual symmetric Jeffreys check at w = 1.0
    d1 = model.channel_divergence(structure_weight=1.0)
    mu0, mu1 = model.means_[0], model.means_[1]
    th0, th1 = model.precisions_[0], model.precisions_[1]
    sig0, sig1 = np.linalg.inv(th0), np.linalg.inv(th1)
    p = len(mu0)
    dl_exp = 0.25 * float((mu1 - mu0) @ (th0 + th1) @ (mu1 - mu0))
    dd_exp = 0.25 * float(np.trace(th0 @ sig1) + np.trace(th1 @ sig0) - 2 * p)
    sh_exp = dd_exp / (dl_exp + dd_exp)
    assert np.isclose(d1["d_level"], dl_exp, rtol=1e-10, atol=1e-10)
    assert np.isclose(d1["d_dep"], dd_exp, rtol=1e-10, atol=1e-10)
    assert np.isclose(d1["dep_share"], sh_exp, rtol=1e-10, atol=1e-10)
    assert np.isclose(d1["pct_dep"], 100.0 * sh_exp, rtol=1e-10, atol=1e-10)

    # Identical class means -> d_level == 0, dep_share == 1.0, pct_dep == 100.0
    rng = np.random.default_rng(42)
    X0 = rng.normal(size=(100, 6))
    X1 = rng.normal(size=(100, 6)) @ (np.eye(6) + 0.4 * np.diag(np.ones(5), 1))
    X0 -= X0.mean(axis=0)
    X1 -= X1.mean(axis=0)
    Xm = np.vstack([X0, X1])
    ym = np.repeat([0, 1], 100)
    m_dep = DisCo(alpha=0.1, structure_weight=1.0).fit(Xm, ym)
    assert np.isclose(m_dep.d_level_, 0.0, atol=1e-12)
    assert m_dep.d_dep_ > 0.0
    assert np.isclose(m_dep.dep_share_, 1.0, atol=1e-12)
    assert np.isclose(m_dep.channel_divergence()["pct_dep"], 100.0, atol=1e-10)

    # DisCoCV copies fitted divergence attributes and delegates methods
    cv_model = DisCoCV(alphas=3, structure_weights=5, cv=2).fit(X, y)
    assert cv_model.d_level_ == cv_model.best_estimator_.d_level_
    assert cv_model.d_dep_ == cv_model.best_estimator_.d_dep_
    assert cv_model.d_total_ == cv_model.best_estimator_.d_total_
    assert cv_model.dep_share_ == cv_model.best_estimator_.dep_share_
    assert cv_model.channel_divergence(structure_weight=0.0)["d_dep"] == 0.0

    # Invalid override raises ValueError
    with pytest.raises(ValueError, match="structure_weight"):
        model.channel_divergence(structure_weight=1.5)
    with pytest.raises(ValueError, match="structure_weight"):
        model.channel_divergence(structure_weight=np.nan)


def test_channel_divergence_multiclass_and_log_odds_decomposition():
    """Multiclass pairwise averaging and exact respondent-level log-odds identity."""
    rng = np.random.default_rng(123)
    X = np.vstack([
        rng.normal(loc=0.0, size=(80, 6)),
        rng.normal(loc=0.8, size=(80, 6)),
        rng.normal(loc=-0.5, size=(80, 6)) @ (np.eye(6) + 0.3 * np.diag(np.ones(5), 1)),
    ])
    y = np.repeat([0, 1, 2], 80)
    m3 = DisCo(alpha=0.15, structure_weight=0.7).fit(X, y)
    div = m3.channel_divergence()
    assert set(div["pairwise"].keys()) == {(0, 1), (0, 2), (1, 2)}
    assert np.isclose(div["d_level"], np.mean([v["d_level"] for v in div["pairwise"].values()]))
    assert np.isclose(div["d_dep"], np.mean([v["d_dep"] for v in div["pairwise"].values()]))
    assert np.isclose(div["dep_share"], div["d_dep"] / (div["d_level"] + div["d_dep"]))
    assert np.isclose(div["pct_dep"], 100.0 * div["dep_share"])

    # Must specify classes for K > 2
    with pytest.raises(ValueError, match="classes="):
        m3.decompose_log_odds(X[:10])

    dec3 = m3.decompose_log_odds(X[:20], classes=(0, 2))
    lp3 = m3.predict_log_proba(X[:20])
    np.testing.assert_allclose(dec3["total"], lp3[:, 2] - lp3[:, 0], atol=1e-10)
    np.testing.assert_allclose(dec3["level"] + dec3["dep"] + dec3["prior"], dec3["total"], atol=1e-12)

    # Binary DisCoCV decomposition + w = 0 vanishing dependency term
    Xb, yb = make_data(n_per_class=100, p=8, mean_shift=0.6, seed=9)
    cv = DisCoCV(alphas=3, structure_weights=[0.0, 0.5, 1.0], cv=2).fit(Xb, yb)
    dec = cv.decompose_log_odds(Xb[:30])
    lpb = cv.predict_log_proba(Xb[:30])
    np.testing.assert_allclose(dec["total"], lpb[:, 1] - lpb[:, 0], atol=1e-10)

    dec0 = cv.decompose_log_odds(Xb[:30], structure_weight=0.0)
    np.testing.assert_allclose(dec0["dep"], 0.0, atol=1e-12)
