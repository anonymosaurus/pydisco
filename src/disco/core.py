"""Discriminant Analysis of Conditional Dependence (DisCo).

This module defines :class:`DisCo`, a scikit-learn compatible classifier that
models each class with its own Gaussian graphical model and assigns each
observation to the class whose model explains it best, and :class:`DisCoCV`,
which also chooses DisCo's structure weight by cross-validation.
"""

# Standard libraries:
from itertools import combinations
import numbers # handles abstract numeric typs
import warnings # handles warnings

# Scientific computation libraries:
import numpy as np # numerical operations
from joblib import Parallel, delayed # parallel processing
from scipy.linalg import cho_solve
from scipy.special import logsumexp # log-sum-exp trick for numerical stability
from scipy.stats import rankdata # ranks of data
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.covariance import empirical_covariance, graphical_lasso
from sklearn.exceptions import FitFailedWarning
from sklearn.metrics import get_scorer
from sklearn.model_selection import StratifiedGroupKFold, check_cv
from sklearn.preprocessing import StandardScaler
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

# Constants:
# Number of penalties tried before any graph that still fails falls back to the
# identity matrix
_MAX_GRAPH_ATTEMPTS = 50

# Amount added to penalty after an attempt if any graph failed
_ALPHA_STEP = 0.02

# Smallest penalty on the default search grid, as a share of the largest
_ALPHA_MIN_RATIO = 0.01

# Share of max_iter given to each fit of the penalty search. The search makes
# many fits, so each is cut short. This is a trick to speed up model fitting 
# similar to sklearn's GraphicalLassoCV. The final fit gets the full max_iter.
_SEARCH_ITER_SHARE = 0.1


def _symmetrize(M):
    """Return the symmetric part of a square matrix."""
    return 0.5 * (M + M.T)


def _prec_inv_and_logdet(theta):
    """Return ``(theta^{-1}, log|theta|)`` for a positive-definite precision matrix."""
    theta_sym = _symmetrize(np.asarray(theta, dtype=float))
    try:
        chol = np.linalg.cholesky(theta_sym)
        eye = np.eye(theta_sym.shape[0], dtype=float)
        sigma = _symmetrize(cho_solve((chol, True), eye))
        logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
    except np.linalg.LinAlgError:
        sign, logdet = np.linalg.slogdet(theta_sym)
        if sign <= 0 or not np.isfinite(logdet):
            raise np.linalg.LinAlgError("Precision matrix is not positive definite.")
        sigma = _symmetrize(np.linalg.inv(theta_sym))
        logdet = float(logdet)
    return sigma, logdet


def _jeffreys_divergence_pair(mu_a, theta_a, sigma_a, logdet_a, mu_b, theta_b, sigma_b, logdet_b):
    """Return exact symmetric Jeffreys divergence ``(d_level, d_dep)`` in nats.

    Decomposes ``D(a, b) = 0.5 * [D_KL(a || b) + D_KL(b || a)]`` additively into
    its mean-difference (``D_mu`` / level) and precision-difference (``D_Theta``
    / dependency) components:

    - ``d_mu(a || b)    = 0.5 * (mu_a - mu_b)^T theta_b (mu_a - mu_b)``
    - ``d_Theta(a || b) = 0.5 * [tr(theta_b sigma_a) - p - (log|theta_b| - log|theta_a|)]``
    """
    p = mu_a.shape[0]
    diff = mu_a - mu_b
    d_lvl_ab = 0.5 * float(diff @ theta_b @ diff)
    d_lvl_ba = 0.5 * float(diff @ theta_a @ diff)
    d_dep_ab = 0.5 * (float(np.sum(theta_b * sigma_a)) - p - (logdet_b - logdet_a))
    d_dep_ba = 0.5 * (float(np.sum(theta_a * sigma_b)) - p - (logdet_a - logdet_b))
    # Clamp tiny floating-point rounding dust below zero
    d_level = max(0.0, 0.5 * (d_lvl_ab + d_lvl_ba))
    d_dep = max(0.0, 0.5 * (d_dep_ab + d_dep_ba))
    return d_level, d_dep


def _share(numerator, denominator):
    """Return ``numerator / denominator`` or ``0.0`` when denominator is non-positive."""
    return float(numerator / denominator) if denominator > 0.0 else 0.0


def _grid(values, name, min_count, make, is_valid, valid_text):
    """Return the candidate values of a search in ascending order.

    Parameters
    ----------
    values : int or array-like
        Number of candidates, at least ``min_count``, or the candidates.
    name : str
        Name of the parameter, for error messages.
    min_count : int
        Smallest number of candidates an integer may ask for.
    make : callable
        Builds the candidates from their number.
    is_valid : callable
        Checks each given candidate, returning an array of booleans.
    valid_text : str
        What a valid candidate is, for error messages.

    Returns
    -------
    grid : ndarray of shape (n_values,)

    Raises
    ------
    ValueError
        If ``values`` is neither an integer of at least ``min_count`` nor a
        non-empty 1-D array of valid candidates.
    """
    # If values is an integer, build that many candidates
    # (True and False are excluded because Python also treats them as integers)
    if isinstance(values, numbers.Integral) and not isinstance(values, bool):
        # If too few candidates requested, stop with an error that shows the
        # parameter name
        if values < min_count:
            raise ValueError(f"{name} must be at least {min_count}; got {values}.")
        # If enough candidates requested, build the candidates with the function
        # the caller passed
        return make(values)
    # Otherwise, values is a list of candidates; convert it to floats
    grid = np.asarray(values, dtype=float)
    # Reject anything that is not a non-empty 1-D array of valid candidates
    if grid.ndim != 1 or grid.size == 0 or not np.all(is_valid(grid)):
        raise ValueError(
            f"{name} must be an integer of at least {min_count} or a non-empty "
            f"1-D array of {valid_text}."
        )
    # Return the candidates from smallest to largest, so that ties later go to
    # the smallest
    return np.sort(grid)


def _penalty_range(X, y, n_alphas):
    """Return the default base penalties, log-spaced up to the largest useful one.

    Each graph uses the shared diagonal shift ``alpha`` and a sample-size-scaled
    off-diagonal penalty ``alpha * sqrt(n_bar / n_g)``, where ``n_bar`` is the
    mean class size and ``n_g`` is the graph's sample count. The graphical lasso
    removes every connection of a graph once its off-diagonal penalty reaches
    the largest absolute covariance between two items in that graph's data. Each
    block's maximum off-diagonal covariance is therefore scaled by
    ``sqrt(n_g / n_bar)`` so that at ``alpha_max`` every graph has no edges.
    The range runs from ``_ALPHA_MIN_RATIO * alpha_max`` up to ``alpha_max``.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features)
        Training data, imputed and scaled.
    y : ndarray of shape (n_samples,)
        Class labels.
    n_alphas : int
        Number of penalties.

    Returns
    -------
    alphas : ndarray of shape (n_alphas,)
    """
    classes = np.unique(y)
    # Average class size across classes (shared reference scale for off-diagonal scaling)
    n_bar = X.shape[0] / len(classes)
    # One block of rows per class: X[y == c] keeps the rows whose label is c
    blocks = [X[y == c] for c in classes]
    # Overall block: every row minus its own class mean, stacked over classes
    # This is the data of the background graph
    blocks.append(np.vstack([block - block.mean(axis=0) for block in blocks]))
    # True everywhere except on the diagonal to pick out the covariances between
    # different items
    off_diagonal = ~np.eye(X.shape[1], dtype=bool)
    # The largest scaled absolute between-item covariance over all blocks
    alpha_max = max(
        # Scale by sqrt(n_g / n_bar) so alpha_max zeroes out each graph under
        # alpha_off = alpha * sqrt(n_bar / n_g)
        np.sqrt(block.shape[0] / n_bar)
        * np.abs(empirical_covariance(block)[off_diagonal]).max(initial=0.0)
        # Repeated for every block; max() takes the largest over blocks
        for block in blocks
    )
    # With no covariance at all, as with a single item, use 1, the variance of
    # a standardized item
    if alpha_max <= 0:
        alpha_max = 1.0
    # np.logspace(a, b, n) returns n values evenly spaced on the log10 scale from
    # 10**a to 10**b; here from 1% of alpha_max up to alpha_max
    return np.logspace(
        np.log10(_ALPHA_MIN_RATIO * alpha_max), np.log10(alpha_max), n_alphas
    )


def _make_splits(cv, X, y, groups):
    """Return the search folds as a list of (train, test) index pairs.

    An integer gives the number of stratified folds, in order and without
    shuffling, or, with ``groups``, stratified folds that keep each group's
    rows together. A splitter or an iterable of (train, test) pairs is used
    as given.
    """
    # An integer number of folds together with groups
    if isinstance(cv, numbers.Integral) and groups is not None:
        # folds that keep each group's rows together and the class shares
        # roughly equal
        cv = StratifiedGroupKFold(n_splits=cv)
    return list(check_cv(cv, y, classifier=True).split(X, y, groups))
    # check_cv turns an integer into StratifiedKFold (no shuffling),
    # keeps a splitter as given, and wraps a list of (train, test) pairs;
    # split() yields the (train, test) row indices of each fold;
    # list() collects them so they can be reused


def _score_fold(estimator, X, y, train, test, alpha, weights=None, scorer=None):
    """Fit one fold of the penalty search at one penalty and score it.

    Parameters
    ----------
    estimator : DisCo
        Model whose settings the fold fit copies.
    X, y : ndarrays
        All training data and labels, before imputation and scaling.
    train, test : ndarrays of int
        Row indices of the fold.
    alpha : float
        Penalty.
    weights : ndarray of shape (n_weights,) or None, default=None
        Structure weights at which to also score the fit with ``scorer``.
    scorer : callable or None, default=None
        A scikit-learn scorer, used with ``weights``.

    Returns
    -------
    log_likelihood : float
        Mean log-density of the held-out rows under the means and graphs of
        their own classes, or NaN if the graphs could not be fit at this
        penalty.
    scores : ndarray of shape (n_weights,)
        Held-out ``scorer`` value at each weight, NaN where it failed. Empty
        when ``weights`` is None.
    """
    # Set none weights to an empty tuple, so the loop at the end does nothing
    weights = () if weights is None else weights
    # One score per weight, NaN until computed (NaN marks a failed score)
    scores = np.full(len(weights), np.nan)
    # Create a fresh copy of the model with the same settings, except the four
    # below
    model = clone(estimator).set_params(
        # Fit at this candidate penalty instead of searching ("auto") again
        alpha=float(alpha),
        # At least one iteration, in case max_iter is very small
        # 10% of max_iter; int() rounds down
        max_iter=max(1, int(_SEARCH_ITER_SHARE * estimator.max_iter)),
        # Each penalty is judged at w = 1, with each class using its own graph
        structure_weight=1.0,
        # Mute during the search fits
        verbose=False,
    )
    # Short fits often stop before converging, and some graphs fail; both are
    # expected during the search
    with warnings.catch_warnings():
        # Inside this block every warning is ignored
        warnings.simplefilter("ignore")
        # As in scikit-learn's searches, a failed fit scores NaN rather than
        # stopping the search
        try:
            # Fit the graphs to this fold's training rows without retrying at
            # higher penalties, since any penalty change would be discarded below
            model._fit_impl(X[train], y[train], retry_on_failure=False)
        # Any error during the fit
        except Exception:
            # gives NaN for the likelihood; the weight scores stay NaN
            return np.nan, scores
        # A fit that had to raise the penalty, or replace a graph by the
        # identity matrix, did not fit the graphs at this penalty
        # alpha_ differs from alpha if the fit had to raise the penalty after a graph
        # failed
        if model.alpha_ != float(alpha) or model.used_identity_fallback_:
            # Counted as a failure at this penalty
            return np.nan, scores
        try:
            # Score each held-out row under its own class's mean and graph, and
            # average over the rows
            log_likelihood = float(
                np.mean(model._class_conditional_log_likelihood(X[test], y[test]))
            )
        # For example, a held-out class that is missing from the training rows
        except Exception:  # noqa: BLE001
            # The likelihood failed; the weight scores below can still be computed
            log_likelihood = np.nan
        # The graphs do not depend on the weight, so the same fit is rescored
        # at every weight
        # For each structure weight (j counts 0, 1, 2, ...)
        for j, w in enumerate(weights):
            # Change the weight on the fitted model; prediction reads it, so no refit
            # is needed
            model.structure_weight = w
            try:
                # The scorer predicts the held-out rows and compares the predictions
                # with their labels (e.g., AUROC)
                scores[j] = scorer(model, X[test], y[test])
            # For example, a test fold missing a class has no AUROC
            except Exception:  # noqa: BLE001
                # This score stays NaN
                scores[j] = np.nan
    # The fold's mean log-likelihood and its score at every weight
    return log_likelihood, scores


def _summarize_search(scores, key, values, name, ignore_failed):
    """Collect the results of a grid search and choose the best value.

    Parameters
    ----------
    scores : ndarray of shape (n_splits, n_values)
        Held-out score of each value in each fold, NaN where it failed.
    key : str
        Name of the results entry that holds the values.
    values : ndarray of shape (n_values,)
        Values searched, in increasing order.
    name : str
        Name of the setting searched, for warnings.
    ignore_failed : bool
        If True, each value is averaged over the folds where it worked. If
        False, a value that failed in any fold gets no mean and is not
        chosen, as is needed when the folds' scores are on different scales.

    Returns
    -------
    results : dict of ndarrays
        ``key``, ``"split{k}_test_score"`` for each fold k,
        ``"mean_test_score"`` and ``"std_test_score"``.
    best : int
        Index of the value with the highest mean. Ties go to the smallest
        value. If no value has a mean, the largest value, with a warning.
    """
    # Number of failed (NaN) entries over all folds and values
    n_failed = int(np.isnan(scores).sum())
    # If any failed, warn and say how the failures are handled
    if n_failed:
        # The explanation that matches ignore_failed
        rule = (
            f"each {name} is averaged over the folds where it worked"
            if ignore_failed
            else f"a {name} that failed in any fold is not considered"
        )
        # FitFailedWarning is the warning type scikit-learn's own searches use for
        # failed fits
        warnings.warn(
            f"{n_failed} of {scores.size} {name} search scores failed; {rule}.",
            FitFailedWarning,
        )
    # The results start with the values searched (a copy, so that later changes to
    # values do not change the results)
    results = {key: values.copy()}
    # One entry per fold: row k of scores holds every value's score in fold k
    for k, fold in enumerate(scores):
        results[f"split{k}_test_score"] = fold
    # nanmean and nanstd skip NaN; mean and std give NaN if any fold is NaN. The
    # choice follows ignore_failed
    mean, std = (np.nanmean, np.nanstd) if ignore_failed else (np.mean, np.std)
    # A value that failed in every fold has no mean, which numpy reports with
    # a RuntimeWarning
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        # Mean over the folds (axis=0 runs down the rows of folds): one number per
        # value
        results["mean_test_score"] = mean(scores, axis=0)
        # Standard deviation over the folds: one number per value
        results["std_test_score"] = std(scores, axis=0)

    # Shorter name for the means
    means = results["mean_test_score"]
    # No value has a mean at all
    if np.isnan(means).all():
        # Fall back to the largest value (the last one, because the values are
        # sorted)
        best = len(values) - 1
        # and tell the user
        warnings.warn(
            f"No {name} could be scored in {'any' if ignore_failed else 'every'} "
            f"fold; using the largest on the grid, {values[best]:.4g}.",
            UserWarning,
        )
    else:
        # The first maximum, which is the smallest such value because the
        # values are in increasing order
        # nanargmax gives the position of the largest mean, skipping NaN
        best = int(np.nanargmax(means))
    # The results, and the position of the chosen value
    return results, best


class _BaseDisCo(ClassifierMixin, BaseEstimator):
    """Input checks and predictions shared by :class:`DisCo` and :class:`DisCoCV`.

    A subclass sets ``classes_`` in ``fit``, through
    :meth:`_validate_training_data`, and defines ``_joint_log_likelihood``,
    the unnormalized log-posterior score of each class. The predictions
    follow from those scores.
    """

    # scikit-learn calls this method to learn what inputs the model accepts.
    # Tags describe the model to scikit-learn's checks and tools
    def __sklearn_tags__(self):
        """Return the estimator tags, declaring NaN support when imputing."""
        # Start from the tags that scikit-learn's base classes define
        tags = super().__sklearn_tags__()
        # Declare that NaN inputs are accepted when the model imputes them
        tags.input_tags.allow_nan = self.impute_missing
        return tags

    def _finite_rule(self):
        """Return the ``ensure_all_finite`` option for ``validate_data``.

        Missing values pass through (to be imputed later) only when
        ``impute_missing=True``. Infinite values are always rejected.
        """
        # "allow-nan" lets NaN through; True rejects both NaN and infinite values
        return "allow-nan" if self.impute_missing else True

    def _validate_training_data(self, X, y):
        """Check the training data and set ``classes_``.

        X becomes a 2-D float array with at least two rows and y a 1-D array
        with one label per row. This also records ``n_features_in_`` and, for
        a DataFrame, ``feature_names_in_``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : array-like of shape (n_samples,)
            Class labels.

        Returns
        -------
        X : ndarray of shape (n_samples, n_features)
        y : ndarray of shape (n_samples,)

        Raises
        ------
        ValueError
            If y does not hold class labels, has fewer than two classes, or
            has a class with fewer than two samples.
        """
        # scikit-learn's standard input check: converts X and y to arrays, checks
        # that they have the same number of rows, and records n_features_in_ (and
        # feature_names_in_ for a DataFrame)
        X, y = validate_data(
            self,
            X,
            y,
            # Store X as 64-bit floats
            dtype=np.float64,
            # At least two rows
            ensure_min_samples=2,
            # Whether NaN is allowed (see _finite_rule)
            ensure_all_finite=self._finite_rule(),
        )
        # Make sure y holds class labels, not a continuous target
        check_classification_targets(y)

        # The sorted class labels, and how many rows each class has
        self.classes_, class_counts = np.unique(y, return_counts=True)
        # A classifier needs at least two classes
        # Only one class
        if len(self.classes_) < 2:
            raise ValueError(
                # type(self).__name__ is the class name: DisCo or DisCoCV
                f"{type(self).__name__} needs samples of at least 2 classes; "
                f"got 1 class ({self.classes_[0]!r})."
            )
        # A precision matrix needs at least two rows to estimate. Checked
        # before the penalty search, which would otherwise fail in every fold
        # Position of the smallest class
        smallest = int(np.argmin(class_counts))
        # That class has fewer than two rows
        if class_counts[smallest] < 2:
            raise ValueError(
                f"Class {self.classes_[smallest]} has only 1 sample; need at least 2."
            )
        # The converted arrays
        return X, y

    def predict_log_proba(self, X):
        """Return the log of the class probabilities.

        Equivalent to ``np.log(predict_proba(X))``, but computed with the
        log-sum-exp trick so that it stays accurate when a probability is too
        small to represent.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            New data.

        Returns
        -------
        log_proba : ndarray of shape (n_samples, n_classes)
            Log class probabilities, with columns ordered as ``classes_``.
        """
        # Subtract each row's log normalizer so its probabilities sum to 1
        # Unnormalized class scores: one row per observation, one column per class.
        # Each subclass defines _joint_log_likelihood
        log_post = self._joint_log_likelihood(X)
        # logsumexp gives, for each row, the log of the sum of exp(scores).
        # Subtracting it makes exp() of each row sum to 1
        return log_post - logsumexp(log_post, axis=1, keepdims=True)

    def predict_proba(self, X):
        """Return the class probabilities.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            New data.

        Returns
        -------
        proba : ndarray of shape (n_samples, n_classes)
            Class probabilities, with columns ordered as ``classes_``. Each row
            sums to 1.
        """
        # Probabilities are exp() of the log probabilities
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        """Return the most likely class label for each row.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            New data.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted class labels.
        """
        # Class scores of each row
        log_post = self._joint_log_likelihood(X)
        # argmax picks the column with the highest score in each row; classes_ maps
        # that column to its label
        return self.classes_[np.argmax(log_post, axis=1)]


class DisCo(_BaseDisCo):
    """Discriminant Analysis of Conditional Dependence (DisCo).

    A supervised classifier built on Gaussian graphical models. Each class is
    described by a mean vector and a sparse precision matrix (its "graph"),
    and each observation is assigned to the class whose model best explains
    it. All graphs are estimated at one shared graphical-lasso penalty, so the
    per-class log-likelihoods are on a comparable scale. Every graph shares the
    same diagonal shift ``alpha`` (keeping regularized item variances on a
    common scale), while each graph's off-diagonal ``l1`` penalty scales as
    ``alpha * sqrt(n_bar / n_g)`` (where ``n_bar`` is the mean class size and
    ``n_g`` is the graph's sample count) to match the covariance noise rate and
    prevent spurious edges in smaller classes. On balanced classes, every class
    graph receives the exact same off-diagonal penalty ``alpha``. Any number of
    classes is supported.

    By default the penalty is chosen by cross-validated class-conditional
    log-likelihood. Within each fold, every graph is fit to the training rows
    at each candidate penalty, and every held-out row is scored under the mean
    and graph of its own class. The penalty with the highest mean held-out
    log-likelihood over the folds is used. Each search fit is cut short at 10%
    of ``max_iter``, as in scikit-learn's GraphicalLassoCV; the final fit gets
    the full ``max_iter``. The structure weight is fixed here; use
    :class:`DisCoCV` to choose it by cross-validated classification
    performance.

    Parameters
    ----------
    alpha : "auto" or float, default="auto"
        Graphical-lasso penalty used for every graph. "auto" chooses it from
        ``alphas`` by cross-validated class-conditional log-likelihood. A
        positive number is used as given.

    alphas : int or array-like of shape (n_alphas,), default=10
        Candidate base penalties when ``alpha="auto"``, each positive. An
        integer (at least 2) gives that many penalties spaced evenly on a log
        scale, from 1% of the largest useful base penalty ``alpha_max`` up to
        it, where ``alpha_max`` is the maximum of
        ``sqrt(n_g / n_bar) * max_{j != l} |(S_g)_{jl}|`` over all classes and
        the pooled within-class deviations; at or above it every graph has no
        connections.

    cv : int, cross-validation splitter or iterable, default=5
        Folds for the penalty search when ``alpha="auto"``. An integer gives
        that many stratified folds, or, when ``groups`` is passed to
        :meth:`fit`, stratified folds that keep each group's rows together. A
        splitter or an iterable of (train, test) index arrays is used as
        given; ``groups`` is passed to the splitter's ``split`` method.

    structure_weight : float, default=1.0
        Weight on each class's own dependency structure relative to the shared
        background structure, in [0, 1]. At 1, each class is scored with its
        own precision matrix. At 0, every class uses the shared background
        precision matrix, so the classes differ only in their means.
        Values in between shrink each class's precision matrix toward the
        background one. The weight can be changed on a fitted model without
        refitting.

    max_iter : int, default=200
        Maximum number of iterations of the graphical-lasso solver.

    scale_data : bool, default=True
        If True, standardize each column before fitting, using the mean and
        standard deviation of the training data.

    impute_missing : bool, default=False
        If True, replace missing values (NaN) with the column means learned
        during fit. If False, missing values raise an error.

    n_jobs : int or None, default=None
        Number of parallel jobs for the penalty search. Each penalty in each
        fold is one job. None means 1 unless in a ``joblib.parallel_backend``
        context; -1 uses all processors.

    verbose : bool, default=False
        If True, print progress messages during fitting.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels, sorted.

    priors_ : dict
        Share of the training sample in each class, keyed by class label.

    means_ : dict
        Mean vector of each class on the standardized scale, keyed by class
        label.

    precisions_ : dict
        Sparse precision matrix of each class, keyed by class label.

    logdets_ : dict
        Log-determinant of each class's precision matrix, keyed by class
        label.

    pooled_precision_ : ndarray of shape (n_features, n_features)
        Shared background precision matrix, estimated from the pooled
        within-class deviations.

    alpha_ : float
        Shared base/diagonal graphical-lasso penalty used for every graph: the
        chosen penalty when ``alpha="auto"``, otherwise ``alpha``. It is higher
        if some graph could not be estimated at that value; the penalty is then
        raised for all graphs together, and a warning is issued.

    alphas_ : ndarray of shape (n_alphas,) or None
        Penalties searched, in increasing order. None when ``alpha`` is a
        number.

    alpha_cv_results_ : dict of ndarrays or None
        Penalty search results, as in scikit-learn's GraphicalLassoCV:
        ``"alphas"``, ``"split{k}_test_score"`` (mean held-out
        class-conditional log-likelihood in fold k), ``"mean_test_score"`` and
        ``"std_test_score"``. The mean is NaN for a penalty whose fit failed in
        any fold; such a penalty is not chosen. None when ``alpha`` is a
        number.

    n_splits_ : int or None
        Number of folds of the penalty search. None when ``alpha`` is a
        number.

    graph_fit_info_ : dict
        Fitting diagnostics for each class graph, keyed by class label.

    pooled_graph_info_ : dict
        Fitting diagnostics for the background graph.

    used_identity_fallback_ : bool
        True if any graph could not be estimated and was replaced by the
        identity matrix.

    global_scaler_ : StandardScaler or None
        Scaler fitted to the training data, or None if ``scale_data=False``.

    feature_means_ : ndarray of shape (n_features,) or None
        Training column means used for imputation, or None if
        ``impute_missing=False``.

    n_iter_ : int
        Largest number of graphical-lasso iterations used by any graph.

    d_level_ : float
        Symmetric Jeffreys divergence (in nats; ``D_mu`` / ``D_level``)
        attributable to class-mean differences under the fitted blended
        precision matrices, averaged over all unordered class pairs.

    d_dep_ : float
        Symmetric Jeffreys divergence (in nats; ``D_Theta`` / ``D_dep``)
        attributable to differences between the fitted blended precision
        matrices, averaged over all unordered class pairs. Equals 0 when
        ``structure_weight == 0``.

    d_total_ : float
        Total symmetric Jeffreys divergence, ``d_level_ + d_dep_``.

    dep_share_ : float
        Share of total divergence attributable to the dependency channel
        (``eta_Theta``), ``d_dep_ / (d_level_ + d_dep_)`` in ``[0, 1]``
        (0 if ``d_total_ == 0``; percentage ``%_dep = 100 * dep_share_``).

    n_features_in_ : int
        Number of features seen during fit.

    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when X has feature
        names that are all strings.

    See Also
    --------
    DisCoCV : DisCo with the structure weight also chosen by
        cross-validation.

    Examples
    --------
    >>> import numpy as np
    >>> from disco import DisCo
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(200, 5))
    >>> y = np.repeat([0, 1], 100)
    >>> X[y == 1, 0] += 1.0
    >>> model = DisCo(alphas=5, cv=3).fit(X, y)
    >>> bool(model.alpha_ in model.alphas_)
    True
    >>> model.predict_proba(X[:2]).shape
    (2, 2)
    >>> DisCo(alpha=0.1).fit(X, y).alpha_
    0.1
    """

    # scikit-learn's rule: __init__ only stores the settings, unchanged and under the
    # same names, and checks happen in fit. The * makes every setting keyword-only,
    # e.g., DisCo(alpha=0.1) rather than DisCo(0.1)
    def __init__(
        self,
        *, # all parameter after this must be keyword-only, e.g., DisCo(alpha=0.1), not DisCo(0.1)
        alpha="auto",
        alphas=10,
        cv=5,
        structure_weight=1.0,
        max_iter=200,
        scale_data=True,
        impute_missing=False,
        n_jobs=None,
        verbose=False,
    ):
        # Store each setting as given; get_params and set_params read and write these
        # attributes
        self.alpha = alpha
        self.alphas = alphas
        self.cv = cv
        self.structure_weight = structure_weight
        self.max_iter = max_iter
        self.scale_data = scale_data
        self.impute_missing = impute_missing
        self.n_jobs = n_jobs
        self.verbose = verbose

    def _check_params(self):
        """Check the parameters that are fixed at fit time.

        scikit-learn estimators check their parameters in :meth:`fit`, not in
        ``__init__``, so that :meth:`set_params` and cloning stay simple.

        Raises
        ------
        ValueError
            If ``alpha`` is neither "auto" nor a positive number, or
            ``max_iter`` is not a positive integer.
        """
        # alpha must be either the string "auto"
        if not (
            (isinstance(self.alpha, str) and self.alpha == "auto")
            or (
                # or a finite positive real number (excluding booleans)
                isinstance(self.alpha, numbers.Real)
                and not isinstance(self.alpha, bool)
                and np.isfinite(self.alpha)
                and self.alpha > 0
            )
        ):
            # Otherwise stop with an error; !r shows the value as Python writes it
            # (e.g., quotes around a string)
            raise ValueError(
                f'alpha must be "auto" or a positive finite number; got {self.alpha!r}.'
            )
        # max_iter must be an integer (not True or False) of at least 1
        if (
            isinstance(self.max_iter, bool)
            or not isinstance(self.max_iter, numbers.Integral)
            or self.max_iter < 1
        ):
            raise ValueError(
                f"max_iter must be a positive integer; got {self.max_iter!r}."
            )

    def _checked_structure_weight(self):
        """Return ``structure_weight`` as a float after checking its range.

        Called in :meth:`fit` and again at prediction time, because the weight
        may be changed on a fitted model.

        Returns
        -------
        w : float
            The structure weight.

        Raises
        ------
        ValueError
            If the weight is not a finite real number in [0, 1].
        """
        if isinstance(self.structure_weight, bool) or not isinstance(
            self.structure_weight, numbers.Real
        ):
            raise ValueError(
                f"structure_weight must be in [0, 1]; got {self.structure_weight!r}."
            )
        # Convert to a plain float (e.g., from a NumPy number)
        w = float(self.structure_weight)
        # Must lie between 0 and 1, inclusive
        if not (np.isfinite(w) and 0.0 <= w <= 1.0):
            raise ValueError(
                f"structure_weight must be in [0, 1]; got {self.structure_weight}."
            )
        # The checked weight
        return w

    def _reset_state(self):
        """Clear everything learned in a previous fit."""
        # Attributes ending in "_" are set by fit(), following the
        # scikit-learn convention
        # Set every fitted attribute back to empty, so nothing from an earlier fit
        # remains
        self.classes_ = None
        self.priors_ = {}
        self.means_ = {}
        self.precisions_ = {}
        self.logdets_ = {}
        self.pooled_precision_ = None
        self.pooled_graph_info_ = {}
        self.global_scaler_ = None
        self.alpha_ = None
        self.alphas_ = None
        self.alpha_cv_results_ = None
        self.n_splits_ = None
        self.graph_fit_info_ = {}
        self.used_identity_fallback_ = False
        self.feature_means_ = None
        self.n_iter_ = None
        self.d_level_ = None
        self.d_dep_ = None
        self.d_total_ = None
        self.dep_share_ = None

    def _impute_missing(self, X):
        """Replace missing values with the training column means.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Data that may contain NaN.

        Returns
        -------
        X : ndarray of shape (n_samples, n_features)
            A copy of the data with NaN replaced, or the input unchanged if
            ``impute_missing=False``.
        """
        # Nothing to do when not imputing
        if not self.impute_missing:
            return X

        # This happens only if impute_missing was switched on after fitting
        if self.feature_means_ is None:
            raise ValueError(
                "No training column means are stored because the model was fit "
                "with impute_missing=False. Refit with impute_missing=True."
            )

        # Work on a copy, so the caller's array is not changed
        X = X.copy()
        # True where a value is missing
        nan_mask = np.isnan(X)
        # Only if anything is missing
        if nan_mask.any():
            # np.where(mask) returns the (row, column) indices of the missing values;
            # [1] keeps the column of each
            col_idx = np.where(nan_mask)[1]
            # Fill each missing value with the training mean of its column
            X[nan_mask] = self.feature_means_[col_idx]
        return X

    def _fit_preprocessing(self, X):
        """Learn the imputation means and the scaler, and prepare the data.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Training data.

        Returns
        -------
        X_scaled : ndarray of shape (n_samples, n_features)
            The data with missing values filled in (if ``impute_missing``)
            and standardized (if ``scale_data``).
        """
        # When imputing, learn each column's mean from the training data, ignoring
        # NaN
        if self.impute_missing:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                means = np.nanmean(X, axis=0)
            if np.isnan(means).any():
                raise ValueError(
                    "Cannot impute features that are entirely missing (all NaN)."
                )
            self.feature_means_ = means
        # Fill in missing values, then fit the scaler and standardize
        return self._fit_scaler(self._impute_missing(X))

    def _fit_scaler(self, X):
        """Fit the scaler on the training data and return the scaled data.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Training data.

        Returns
        -------
        X_scaled : ndarray of shape (n_samples, n_features)
            Standardized data, or the input unchanged if ``scale_data=False``.
        """
        # One scaler is shared by all classes, so every class is described on
        # the same scale
        if self.scale_data:
            # A new scaler
            self.global_scaler_ = StandardScaler()
            # fit learns each column's mean and standard deviation; transform
            # standardizes the columns
            return self.global_scaler_.fit_transform(X)
        # if no scaling, then scaler is None, and return the original X
        self.global_scaler_ = None
        return X

    def _apply_scaler(self, X):
        """Standardize new data with the scaler learned in :meth:`fit`.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            New data.

        Returns
        -------
        X_scaled : ndarray of shape (n_samples, n_features)
            Standardized data, or the input unchanged if ``scale_data=False``.
        """
        if self.scale_data:
            # This happens only if scale_data was switched on after fitting
            if self.global_scaler_ is None:
                raise ValueError(
                    "No scaler is stored because the model was fit with "
                    "scale_data=False. Refit with scale_data=True."
                )
            # transform, not fit_transform, so nothing is re-learned
            return self.global_scaler_.transform(X)
        # if no scaling, return original X.
        return X

    def _fit_graph(self, emp_cov, alpha, *, alpha_diag=None, _warnings=None):
        """Fit the graphical lasso once at a given off-diagonal and diagonal penalty.

        Each estimated variance is the sample variance plus ``alpha_diag``
        (defaulting to ``alpha``), so items with no variance in a class still
        get a bounded precision entry while allowing all graphs to share the
        same diagonal shift. The off-diagonal ``l1`` penalty is ``alpha``.

        Parameters
        ----------
        emp_cov : ndarray of shape (n_features, n_features)
            Sample covariance matrix of the standardized data for one graph.
        alpha : float
            Off-diagonal ``l1`` penalty.
        alpha_diag : float or None, default=None
            Diagonal shift added to ``emp_cov``. If None, defaults to ``alpha``.
        _warnings : list or None, default=None
            Optional list to collect captured solver warnings instead of
            re-emitting them immediately.

        Returns
        -------
        precision : ndarray of shape (n_features, n_features) or None
            The estimated precision matrix, or None if the solver failed or
            returned a matrix that is not positive definite.
        n_iter : int
            Number of solver iterations, or 0 on failure.
        """
        # scikit-learn's solver leaves the diagonal unpenalized. Adding
        # diag_penalty to the diagonal of the covariance keeps each estimated
        # variance at sample variance + diag_penalty while applying alpha only
        # to off-diagonal precision entries.
        diag_penalty = alpha if alpha_diag is None else alpha_diag
        penalized_cov = emp_cov + diag_penalty * np.eye(emp_cov.shape[0])
        # With one item there is no connection to estimate, and scikit-learn's
        # solver rejects a 1 x 1 matrix. The solution is then exact: the
        # inverse of the penalized variance
        # One item (a 1 x 1 matrix)
        if emp_cov.shape[0] == 1:
            if not (np.isfinite(penalized_cov).all() and penalized_cov[0, 0] > 0):
                return None, 0
            # The precision is 1 / (variance + alpha), with 0 solver iterations
            return 1.0 / penalized_cov, 0
        # Try the solver; an error jumps to the except branch
        try:
            with warnings.catch_warnings(record=True) as caught:
                # Capture solver warnings (e.g., ConvergenceWarning) so retry
                # attempts can discard them and accepted fits can surface them
                warnings.simplefilter("always")
                # graphical_lasso returns (covariance, precision, n_iter); _ discards
                # the covariance
                _, precision, n_iter = graphical_lasso(
                    penalized_cov,
                    # the penalty on the off-diagonal entries
                    alpha=alpha,
                    # the iteration limit
                    max_iter=self.max_iter,
                    # also return the number of iterations used
                    return_n_iter=True,
                )
        # Any solver error counts as a failed fit; _fit_all_graphs then raises
        # the penalty
        except Exception:  # noqa: BLE001
            return None, 0
        if not np.isfinite(precision).all():
            return None, 0
        # Symmetrize before checking positive definiteness with Cholesky
        precision = 0.5 * (precision + precision.T)
        try:
            np.linalg.cholesky(precision)
        except np.linalg.LinAlgError:
            return None, 0
        if _warnings is not None:
            _warnings.extend(caught)
        else:
            for w in caught:
                warnings.warn(w.message, w.category)
        # If successful, return the matrix and the solver's iteration count
        return precision, int(n_iter)

    def _fit_all_graphs(self, graph_data, alpha, *, retry_on_failure=True):
        """Fit every graph with a shared diagonal shift and scaled off-diagonal penalty.

        All graphs receive the same diagonal shift ``alpha`` so regularized
        item variances stay on a common scale, while each graph's off-diagonal
        ``l1`` penalty scales as ``alpha * sqrt(n_bar / n_g)`` (where ``n_bar``
        is the mean class size and ``n_g`` is the graph's sample count). If any
        graph fails and ``retry_on_failure`` is True, the base penalty ``alpha``
        is raised and every graph is refit together. A larger penalty shrinks
        the estimates more strongly, which makes the solver more stable. If
        graphs still fail at the last penalty tried, those graphs are replaced
        by the identity matrix and the failure is recorded.

        Parameters
        ----------
        graph_data : dict
            Standardized data for each graph, keyed by graph name.
        alpha : float
            Starting base/diagonal penalty.
        retry_on_failure : bool, default=True
            Whether to retry at progressively larger penalties when a graph
            fails. Set to False during penalty search, which discards any
            penalty that cannot be fit as given.

        Returns
        -------
        precisions : dict
            Precision matrix of each graph, keyed by graph name.
        fit_infos : dict
            Diagnostics of each graph, keyed by graph name: the method used,
            the shared base/diagonal penalty used, the scaled off-diagonal
            penalty used, whether the identity fallback was used, the sample
            size, the number of features, and the number of solver iterations.
        alpha_used : float
            The shared base/diagonal penalty every graph was fit at.
        """
        # The covariances do not depend on the penalty, so compute them once
        # rather than on every attempt
        # Sample covariance of each graph's data, keyed by graph name
        covariances = {name: empirical_covariance(X) for name, X in graph_data.items()}
        n_total = graph_data["pooled_background"].shape[0]
        n_classes = max(1, len(graph_data) - 1)
        n_bar = n_total / n_classes
        max_attempts = _MAX_GRAPH_ATTEMPTS if retry_on_failure else 1
        # Index of the last attempt (attempts are numbered from 0)
        last_attempt = max_attempts - 1
        # Scale step proportionally when unscaled data requires alpha > 1
        step = _ALPHA_STEP * max(1.0, float(alpha))
        attempt_warnings = []
        # Up to max_attempts attempts
        for attempt in range(max_attempts):
            # This attempt's penalty: the starting penalty plus step for each
            # earlier attempt
            alpha_used = alpha + attempt * step
            # Results of this attempt
            fits = {}
            # Names of the graphs that failed in this attempt
            failed = []
            attempt_warnings = []
            # Each graph in turn
            for name, emp_cov in covariances.items():
                # Shared diagonal shift alpha_used; off-diagonal l1 penalty scaled
                # by the sample-size noise factor sqrt(n_bar / n_g)
                n_g = graph_data[name].shape[0]
                alpha_off = alpha_used * np.sqrt(n_bar / n_g)
                # Fit the graph once; precision is None if it failed
                precision, n_iter = self._fit_graph(
                    emp_cov, alpha_off, alpha_diag=alpha_used, _warnings=attempt_warnings
                )
                # Store the result under the graph's name
                fits[name] = (precision, n_iter)
                # Check whether this graph failed
                if precision is None:
                    failed.append(name)
                    if not retry_on_failure:
                        self.used_identity_fallback_ = True
                        return {}, {}, alpha_used
                    # Fitting the remaining graphs at this penalty is wasted
                    # work, because all of them are refit at the next one,
                    # so stop this attempt early, unless it is the last one
                    if attempt < last_attempt:
                        break
            # Finish if every graph succeeded or no attempts are left.
            if not failed or attempt == last_attempt:
                break
            # Report the retry only if verbose
            if self.verbose:
                print(
                    f"  Graphical lasso failed at alpha = {alpha_used:.4f} "
                    f"({', '.join(failed)}); refitting all graphs at alpha = "
                    f"{alpha_used + step:.4f}."
                )

        # Surface solver warnings only from the accepted attempt
        for w in attempt_warnings:
            warnings.warn(w.message, w.category)

        # Warn the user whenever the shared penalty had to be changed.
        # The penalty used differs from the starting one only if a retry happened
        if alpha_used != alpha:
            warnings.warn(
                f"The graphical lasso failed at alpha = {alpha:.4g}; all graphs "
                f"were refit at alpha = {alpha_used:.4g}.",
                UserWarning,
            )

        # Final precision matrices, keyed by graph name
        precisions = {}
        # Diagnostics, keyed by graph name
        fit_infos = {}
        # Each graph's result from the last attempt
        for name, (precision, n_iter) in fits.items():
            # Rows and columns of that graph's data
            n_samples, n_features = graph_data[name].shape
            # True if this graph failed in the last attempt
            fell_back = precision is None
            # Last resort: the identity matrix, which treats the items as
            # independent. It keeps fitting going but is not a real estimate,
            # so it is recorded and prediction warns about it
            if fell_back:
                # Identity matrix: 1 on the diagonal, 0 elsewhere
                precision = np.eye(n_features)
                # Record that a fallback happened
                self.used_identity_fallback_ = True
                if self.verbose:
                    print(
                        f"  -> Warning: {name} was ill-conditioned; "
                        "using identity fallback."
                    )
            # Store the matrix
            precisions[name] = precision
            # Store the diagnostics, which get_fit_report returns
            fit_infos[name] = {
                "graph_name": name,
                "method": "IdentityFallback" if fell_back else "GraphicalLasso",
                "alpha_used": None if fell_back else alpha_used,
                "alpha_offdiag": (
                    None if fell_back else alpha_used * np.sqrt(n_bar / n_samples)
                ),
                "identity_fallback_used": fell_back,
                "n_samples": n_samples,
                "n_features": n_features,
                "n_iter": n_iter,
            }
        # The matrices, their diagnostics, and the penalty used
        return precisions, fit_infos, alpha_used

    def _search_penalty(self, X, X_scaled, y, groups, weights=None, scorer=None):
        """Choose the shared penalty by cross-validated class-conditional likelihood.

        Sets ``alphas_``, ``n_splits_`` and ``alpha_cv_results_``. A penalty
        that failed in any fold is not considered: each fold standardizes its
        own training rows, so the folds' scores are on different scales and a
        mean over some folds is not comparable with a mean over all of them.
        Ties go to the smallest penalty. :class:`DisCoCV` runs the same search
        with ``weights`` and ``scorer``, to score the structure weights on the
        same fits.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Training data as passed to :meth:`fit`, before imputation and
            scaling, because each fold imputes and scales its own rows.
        X_scaled : ndarray of shape (n_samples, n_features)
            The same data imputed and scaled, used to set the grid.
        y : ndarray of shape (n_samples,)
            Class labels.
        groups : ndarray of shape (n_samples,) or None
            Group label of each row, kept together within folds.
        weights : ndarray of shape (n_weights,) or None, default=None
            Structure weights at which to also score each fit with ``scorer``.
        scorer : callable or None, default=None
            A scikit-learn scorer, used with ``weights``.

        Returns
        -------
        alpha : float
            The chosen penalty, or the largest penalty on the grid, with a
            warning, if every penalty failed in some fold.
        weight_scores : ndarray of shape (n_splits, n_weights)
            Held-out ``scorer`` value of each weight in each fold at the
            chosen penalty, NaN where it failed. Empty when ``weights`` is
            None.
        """
        # The candidate penalties. An integer alphas builds that many log-spaced
        # values with _penalty_range; a list must hold positive numbers
        self.alphas_ = _grid(
            self.alphas,
            "alphas",
            2,
            # how to build n penalties
            lambda n: _penalty_range(X_scaled, y, n),
            # which given penalties are valid
            lambda grid: np.isfinite(grid) & (grid > 0),
            "positive finite numbers",
        )
        # The folds of the search, as a list of (train, test) row indices
        splits = _make_splits(self.cv, X, y, groups)
        # Record the number of folds
        self.n_splits_ = len(splits)
        # One job per fold and penalty
        # Run _score_fold for every (fold, penalty) pair, in parallel if n_jobs
        # allows. results is a list of (log-likelihood, weight scores) pairs, ordered
        # fold by fold and, within each fold, penalty by penalty
        results = Parallel(n_jobs=self.n_jobs)(
            # delayed(f)(arguments) records the call so that Parallel can run it
            delayed(_score_fold)(self, X, y, train, test, alpha, weights, scorer)
            for train, test in splits
            for alpha in self.alphas_
        )
        # Shape of the results table: one row per fold, one column per penalty
        shape = (len(splits), len(self.alphas_))
        # Collect the log-likelihoods into that table
        log_likelihoods = np.reshape([ll for ll, _ in results], shape)
        # Number of structure weights scored (0 when DisCo searches on its own)
        n_weights = 0 if weights is None else len(weights)
        # Collect the weight scores into a three-way table: fold x penalty x weight
        weight_scores = np.reshape([s for _, s in results], (*shape, n_weights))

        # In the format of scikit-learn's GraphicalLassoCV
        # Average over the folds and choose the penalty with the highest mean.
        # ignore_failed=False: a penalty that failed in any fold is not chosen
        self.alpha_cv_results_, best = _summarize_search(
            log_likelihoods, "alphas", self.alphas_, "penalty", ignore_failed=False
        )
        if self.verbose:
            print(
                f"  Penalty chosen by CV likelihood: alpha = {self.alphas_[best]:.4f}"
            )
        # The chosen penalty and, for DisCoCV, each fold's weight scores at that
        # penalty
        return float(self.alphas_[best]), weight_scores[:, best]

    def _class_conditional_log_likelihood(self, X, y):
        """Return the log-density of each row under its own class's graph.

        Each row is scored under the mean and precision matrix of the class in
        ``y``, ignoring the structure weight and the priors. This is the score
        of the penalty search.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            New data, before imputation and scaling.
        y : array-like of shape (n_samples,)
            Class label of each row; every label must be in ``classes_``.

        Returns
        -------
        log_density : ndarray of shape (n_samples,)

        Raises
        ------
        ValueError
            If a label in ``y`` is not in ``classes_``.
        """
        # Check, impute and standardize X as the training data was
        X_scaled = self._prepare_new_data(X)
        # Labels as an array
        y = np.asarray(y)
        # Labels in y that the model has not seen
        unknown = np.setdiff1d(y, self.classes_)
        if unknown.size:
            raise ValueError(f"Labels not seen during fit: {unknown.tolist()}.")
        # One log-density per row, filled in below
        log_density = np.empty(X_scaled.shape[0])
        # For each class
        for c in self.classes_:
            # True for the rows of this class
            rows = y == c
            # Log-density of those rows under the class's mean and precision matrix
            log_density[rows] = self._gaussian_log_likelihood(
                X_scaled[rows], self.means_[c], self.precisions_[c]
            )
        return log_density

    def _gaussian_log_likelihood(self, X, mean, precision):
        """Return the multivariate normal log-density of each row of X.

        For a row x, the log-density is::

            0.5 * (log det P - (x - mean)' P (x - mean) - p * log(2 * pi))

        where P is the precision matrix and p the number of features. The
        log-determinant term rewards stronger dependency structure; the
        quadratic (Mahalanobis) term penalizes distance from the mean,
        measured with that structure. The two are combined in one number, so
        when class means differ, classification partly relies on the means.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Standardized data.
        mean : ndarray of shape (n_features,)
            Mean vector.
        precision : ndarray of shape (n_features, n_features)
            Positive definite precision matrix.

        Returns
        -------
        log_density : ndarray of shape (n_samples,)
            One value per row.

        Raises
        ------
        ValueError
            If ``precision`` is not positive definite.
        """
        # Number of items
        p = X.shape[1]

        # Verify positive definiteness and compute log|det(P)| via Cholesky
        precision = 0.5 * (precision + precision.T)
        try:
            chol = np.linalg.cholesky(precision)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Precision matrix is not positive definite.") from exc
        logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))

        # Subtract the mean from every row
        X_centered = X - mean

        # Get the quadratic term
        # For each row x, (x - mean)' P (x - mean): X_centered @ precision multiplies
        # every row by P, and multiplying element by element with X_centered and
        # summing each row completes the product
        quad = np.sum((X_centered @ precision) * X_centered, axis=1)

        # Combine the terms into the log-density for each row
        return 0.5 * (logdet - quad - p * np.log(2.0 * np.pi))

    def _class_log_posteriors(self, X):
        """Return the unnormalized log-posterior score of each class.

        Entry (i, k) is the log-density of row i under class k plus the log
        prior of class k. The structure weight w sets the precision matrix
        used for class k to ``(1 - w) * P0 + w * P_k``. The log-determinant is
        taken of that same matrix, so each score is a proper normal log-density
        at every w.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Standardized data.

        Returns
        -------
        log_post : ndarray of shape (n_samples, n_classes)
            Scores, with columns ordered as ``classes_``.
        """
        # The current weight, checked to lie in [0, 1]
        w = self._checked_structure_weight()
        # One row per observation, one column per class
        log_post = np.zeros((X.shape[0], len(self.classes_)))

        # idx is the column number and c the class label
        for idx, c in enumerate(self.classes_):
            # Shrink the class's precision matrix toward the background one.
            # The mixture is positive definite because both matrices are. At
            # w = 1 it is the class matrix, so it is not formed
            if w == 1.0:
                precision = self.precisions_[c]
            else:
                # Weighted average of the background and class precision matrices
                precision = (1.0 - w) * self.pooled_precision_ + w * self.precisions_[c]
            # Column idx: the log-density of every row under class c
            log_post[:, idx] = self._gaussian_log_likelihood(
                X,
                self.means_[c],
                precision,
                # plus the log prior of class c
            ) + np.log(self.priors_[c])

        return log_post

    def fit(self, X, y, groups=None):
        """Fit one Gaussian graphical model per class.

        Estimates each class's prior, mean vector, and sparse precision
        matrix, and a shared background precision matrix, all at one shared
        graphical-lasso penalty, chosen first by cross-validation when
        ``alpha="auto"``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, one row per respondent and one column per item.
        y : array-like of shape (n_samples,)
            Class labels. There must be at least two classes, each with at
            least two samples.
        groups : array-like of shape (n_samples,) or None, default=None
            Group label of each row, such as a respondent identifier when one
            respondent contributes several rows. Rows of one group are kept in
            the same fold of the penalty search. Unused when ``alpha`` is a
            number.

        Returns
        -------
        self : DisCo
            The fitted model.

        Raises
        ------
        ValueError
            If ``alpha`` is neither "auto" nor positive, if ``alphas`` is
            invalid, if ``max_iter`` is not a positive integer, if
            ``structure_weight`` is outside [0, 1], if y has fewer than two
            classes, or if a class has fewer than two samples.
        """
        self._fit_impl(X, y, groups=groups, retry_on_failure=True)
        div = self.channel_divergence()
        self.d_level_ = div["d_level"]
        self.d_dep_ = div["d_dep"]
        self.d_total_ = div["d_total"]
        self.dep_share_ = div["dep_share"]
        return self

    def _fit_impl(self, X, y, groups=None, *, retry_on_failure=True):
        """Internal implementation of :meth:`fit`."""
        # Check the parameters first
        self._check_params()
        self._checked_structure_weight()

        # Clear anything learned in case there is a previous fit
        self._reset_state()

        # Check X and y and convert them to NumPy arrays
        X, y = self._validate_training_data(X, y)

        # Fill in missing values (if imputing) and standardize (if scaling)
        X_scaled = self._fit_preprocessing(X)

        # The starting penalty; _fit_all_graphs raises it if a graph fails.
        # The search gets the data as passed, because each fold imputes and
        # scales its own training rows
        # Search for the penalty; the second returned value (the weight scores) is
        # not needed here
        if self.alpha == "auto":
            self.alpha_, _ = self._search_penalty(X, X_scaled, y, groups)
        else:
            # A fixed penalty, used as given
            self.alpha_ = float(self.alpha)

        # Total number of training rows, used for the priors
        n_total = X_scaled.shape[0]

        # Each row minus its own class mean, collected across classes. The
        # background graph is fit to these pooled deviations, so it reflects
        # the dependency structure the classes share rather than the
        # differences between their means.
        # Deviations of each class's rows from their class mean
        residuals = []
        # Data of each graph, keyed by graph name
        graph_data = {}
        # Graph name of each class, e.g., "class_0"
        graph_names = {c: f"class_{c}" for c in self.classes_}

        # For each class
        for c in self.classes_:
            # This class's rows of the standardized data
            X_c = X_scaled[y == c]

            # Prior: the class's share of the training rows
            self.priors_[c] = X_c.shape[0] / n_total

            # Mean of each item in this class
            self.means_[c] = np.mean(X_c, axis=0)

            # Store the class's data for its graph
            graph_data[graph_names[c]] = X_c

            # Add this class's rows, minus the class mean, to the list
            residuals.append(X_c - self.means_[c])

        # The background graph is estimated even when structure_weight is 1,
        # where it is unused, so the weight can be changed after fitting.
        # Stack the deviations of all classes into one array
        pooled_residuals = np.vstack(residuals)
        # The data of the background graph
        graph_data["pooled_background"] = pooled_residuals

        # Fit every graph at one shared penalty. alpha_ is updated to the
        # penalty actually used, which is higher if any graph failed.
        # Fit all graphs; returns the precision matrices, the diagnostics, and the
        # penalty used
        precisions, fit_infos, self.alpha_ = self._fit_all_graphs(
            graph_data, self.alpha_, retry_on_failure=retry_on_failure
        )
        if not retry_on_failure and self.used_identity_fallback_:
            return self

        # Store each class's results under its class label.
        for c in self.classes_:
            # Store the precision matrix.
            self.precisions_[c] = precisions[graph_names[c]]
            # Save the fitting diagnostics.
            self.graph_fit_info_[c] = fit_infos[graph_names[c]]
            # Log-determinant of the class's precision matrix
            chol = np.linalg.cholesky(self.precisions_[c])
            self.logdets_[c] = 2.0 * float(np.sum(np.log(np.diag(chol))))

        # Store the background precision matrix.
        self.pooled_precision_ = precisions["pooled_background"]
        # Save the background graph's diagnostics.
        self.pooled_graph_info_ = fit_infos["pooled_background"]

        # scikit-learn convention for estimators with a max_iter setting
        # Diagnostics of every graph
        all_info = [*self.graph_fit_info_.values(), self.pooled_graph_info_]
        # The largest iteration count over all graphs
        self.n_iter_ = max(info["n_iter"] for info in all_info)

        # Return the model itself, so calls can be chained.
        return self

    def _warn_if_identity_fallback(self):
        """Warn if any graph was replaced by the identity matrix."""
        # Only if a fallback happened
        if self.used_identity_fallback_:
            # Diagnostics of every graph, the background graph included
            infos = [*self.graph_fit_info_.values(), self.pooled_graph_info_]
            # Names of the graphs that fell back
            bad = [i["graph_name"] for i in infos if i["identity_fallback_used"]]
            # Warn, naming them
            warnings.warn(
                f"These graphs used an identity-matrix fallback "
                f"({', '.join(bad)}); "
                "predictions involving them may be untrustworthy.",
                UserWarning,
            )

    def _prepare_new_data(self, X):
        """Check new data and prepare it as the training data was prepared.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            New data.

        Returns
        -------
        X_scaled : ndarray of shape (n_samples, n_features)
            The data with missing values replaced by the training column
            means (if ``impute_missing``) and standardized with the training
            scaler (if ``scale_data``).
        """
        # Raise an error if the model has not been fit
        check_is_fitted(self)
        # reset=False checks X against the training columns instead of
        # recording new ones
        X = validate_data(
            self,
            X,
            dtype=np.float64,
            reset=False,
            ensure_all_finite=self._finite_rule(),
        )
        # Fill in missing values with the training means, then standardize with the
        # training scaler
        return self._apply_scaler(self._impute_missing(X))

    def _joint_log_likelihood(self, X):
        """Validate new data and return the unnormalized class scores.

        The scores differ from the log class probabilities only by a constant
        within each row, so they rank the classes the same way. scikit-learn's
        own generative classifiers use this method name for the same quantity.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            New data.

        Returns
        -------
        log_post : ndarray of shape (n_samples, n_classes)
            Scores, with columns ordered as ``classes_``.
        """
        # Check and prepare the new data
        X_scaled = self._prepare_new_data(X)
        # Warn if any graph is an identity-matrix fallback
        self._warn_if_identity_fallback()
        # Class scores: the log-density under each class plus its log prior
        return self._class_log_posteriors(X_scaled)

    def get_fit_report(self):
        """Return the fitting diagnostics for each class graph.

        Useful for sensitivity analyses and sanity checks.

        Returns
        -------
        report : dict
            For each class label, a dict with the estimation method, the
            penalty used, whether the identity fallback was used, the sample
            size, the number of features, and the number of solver iterations.
        """
        # Error if not fitted
        check_is_fitted(self)
        # The diagnostics recorded in fit
        return self.graph_fit_info_

    def _blended_precisions(self, w):
        """Return symmetrized blended precision matrices ``Theta_c(w)``."""
        if w == 1.0:
            return {c: _symmetrize(self.precisions_[c]) for c in self.classes_}
        pool = _symmetrize(self.pooled_precision_)
        if w == 0.0:
            return {c: pool for c in self.classes_}
        return {
            c: _symmetrize((1.0 - w) * pool + w * self.precisions_[c])
            for c in self.classes_
        }

    def _resolve_structure_weight(self, structure_weight):
        """Validate an optional override structure weight in ``[0, 1]``."""
        if structure_weight is None:
            return self._checked_structure_weight()
        if (
            isinstance(structure_weight, bool)
            or not isinstance(structure_weight, numbers.Real)
            or not np.isfinite(structure_weight)
            or not 0.0 <= float(structure_weight) <= 1.0
        ):
            raise ValueError(
                f"structure_weight must be a finite number in [0, 1]; got {structure_weight!r}."
            )
        return float(structure_weight)

    def channel_divergence(self, structure_weight=None):
        """Compute exact dual-channel Jeffreys divergence decomposition.

        Decomposes the symmetric Jeffreys divergence between each pair of
        fitted Gaussian graphical models ``P_c = N(mu_c, Theta_c(w)^{-1})``
        into non-negative level (``d_level``; ``D_mu``) and dependency
        (``d_dep``; ``D_Theta``) components measured in nats, along with the
        dependency share ``dep_share = d_dep / (d_level + d_dep)``
        (``eta_Theta``) and percentage ``pct_dep = 100 * dep_share`` (``%_dep``).

        Parameters
        ----------
        structure_weight : float or None, default=None
            Optional override in ``[0, 1]``. If None, uses the fitted
            ``self.structure_weight``.

        Returns
        -------
        result : dict
            Dictionary with keys ``"d_level"``, ``"d_dep"``, ``"d_total"``,
            ``"dep_share"``, ``"pct_dep"``, ``"structure_weight"``, and
            ``"pairwise"`` (mapping each unordered class pair ``(c_a, c_b)``
            to its component dict).
        """
        check_is_fitted(self)
        w = self._resolve_structure_weight(structure_weight)
        precs = self._blended_precisions(w)
        cache = {c: _prec_inv_and_logdet(precs[c]) for c in self.classes_}

        pairwise = {}
        d_levels = []
        d_deps = []
        for ca, cb in combinations(self.classes_, 2):
            sig_a, ld_a = cache[ca]
            sig_b, ld_b = cache[cb]
            dl, dd = _jeffreys_divergence_pair(
                self.means_[ca],
                precs[ca],
                sig_a,
                ld_a,
                self.means_[cb],
                precs[cb],
                sig_b,
                ld_b,
            )
            dt = dl + dd
            sh = _share(dd, dt)
            pairwise[(ca, cb)] = {
                "d_level": dl,
                "d_dep": dd,
                "d_total": dt,
                "dep_share": sh,
                "pct_dep": 100.0 * sh,
            }
            d_levels.append(dl)
            d_deps.append(dd)

        d_level = float(np.mean(d_levels))
        d_dep = float(np.mean(d_deps))
        d_total = d_level + d_dep
        dep_share = _share(d_dep, d_total)
        return {
            "d_level": d_level,
            "d_dep": d_dep,
            "d_total": d_total,
            "dep_share": dep_share,
            "pct_dep": 100.0 * dep_share,
            "structure_weight": w,
            "pairwise": pairwise,
        }

    def decompose_log_odds(self, X, classes=None, structure_weight=None):
        """Decompose respondent-level log-odds into level, dependency, and prior terms.

        For a pair of classes ``(c0, c1)``, splits
        ``log P(c1 | x) - log P(c0 | x)`` identically into:

        - ``level``: linear mean-difference term evaluated under the midpoint
          precision ``0.5 * (Theta_0(w) + Theta_1(w))``,
        - ``dep``: quadratic/log-determinant term that vanishes identically
          whenever ``Theta_0(w) == Theta_1(w)``,
        - ``prior``: constant log prior ratio ``log(pi_1 / pi_0)``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Response matrix.
        classes : tuple of two class labels or None, default=None
            Pair ``(c0, c1)`` defining the log-odds ``log P(c1|x) - log P(c0|x)``.
            Required when there are more than two classes; defaults to
            ``(classes_[0], classes_[1])`` for binary models.
        structure_weight : float or None, default=None
            Optional override in ``[0, 1]``. If None, uses
            ``self.structure_weight``.

        Returns
        -------
        result : dict
            Dictionary with keys ``"level"``, ``"dep"``, ``"prior"``,
            ``"total"`` (each an ndarray of shape ``(n_samples,)``),
            ``"classes"`` (``(c0, c1)``), and ``"structure_weight"``.
        """
        check_is_fitted(self)
        X_scaled = self._prepare_new_data(X)
        if classes is None:
            if len(self.classes_) != 2:
                raise ValueError(
                    "classes=(c0, c1) must be specified when the model has more than two classes."
                )
            c0, c1 = self.classes_[0], self.classes_[1]
        else:
            if len(classes) != 2:
                raise ValueError("classes must be a pair (c0, c1) of two distinct class labels.")
            c0, c1 = classes
            if c0 == c1:
                raise ValueError("classes must contain two distinct class labels.")
            if c0 not in self.means_ or c1 not in self.means_:
                raise ValueError(
                    f"classes {classes!r} must both be in fitted classes_ {self.classes_.tolist()}."
                )

        w = self._resolve_structure_weight(structure_weight)
        precs = self._blended_precisions(w)
        th0, th1 = precs[c0], precs[c1]
        _, ld0 = _prec_inv_and_logdet(th0)
        _, ld1 = _prec_inv_and_logdet(th1)
        mu0, mu1 = self.means_[c0], self.means_[c1]

        th_bar = 0.5 * (th0 + th1)
        mu_bar = 0.5 * (mu0 + mu1)
        d0 = X_scaled - mu0
        d1 = X_scaled - mu1

        level = (X_scaled - mu_bar) @ (th_bar @ (mu1 - mu0))
        dep = 0.5 * (
            (ld1 - ld0)
            - np.sum(d1 * (d1 @ (th1 - th_bar)), axis=1)
            + np.sum(d0 * (d0 @ (th0 - th_bar)), axis=1)
        )
        prior_val = float(np.log(self.priors_[c1]) - np.log(self.priors_[c0]))
        prior = np.full(X_scaled.shape[0], prior_val, dtype=float)
        return {
            "level": level,
            "dep": dep,
            "prior": prior,
            "total": level + dep + prior,
            "classes": (c0, c1),
            "structure_weight": w,
        }


class DisCoCV(_BaseDisCo):
    """DisCo with the penalty and the structure weight chosen by cross-validation.

    The two are chosen in turn, on the same folds. The penalty is chosen as
    :class:`DisCo` chooses it: every graph is fit to each fold's training rows
    at each candidate penalty, every held-out row is scored under the mean and
    graph of its own class, and the penalty with the highest mean held-out
    log-likelihood is used. The structure weight is then chosen by held-out
    classification performance (AUROC by default) at that penalty. The graphs
    do not depend on the weight, so the fits made for the penalty search are
    rescored at every weight and no further fits are needed. :class:`DisCo`
    is finally refit to all the training data at the chosen pair. Each search
    fit is cut short at 10% of ``max_iter``, as in scikit-learn's
    GraphicalLassoCV; the final refit gets the full ``max_iter``.

    Parameters
    ----------
    alphas : int or array-like of shape (n_alphas,), default=10
        Candidate base penalties, each positive. Each graph uses ``alpha`` as
        a shared diagonal shift and ``alpha * sqrt(n_bar / n_g)`` as its
        off-diagonal ``l1`` penalty. An integer (at least 2) gives that many
        penalties spaced evenly on a log scale, from 1% of the largest useful
        base penalty up to it; at or above it every graph has no connections.

    structure_weights : int or array-like of shape (n_weights,), default=30
        Candidate structure weights, each in [0, 1]. An integer gives that
        many weights spaced evenly from 0 to 1. The weights are searched in
        increasing order.

    cv : int, cross-validation splitter or iterable, default=5
        Folds for both searches. An integer gives that many stratified folds,
        or, when ``groups`` is passed to :meth:`fit`, stratified folds that
        keep each group's rows together. A splitter or an iterable of
        (train, test) index arrays is used as given; ``groups`` is passed to
        the splitter's ``split`` method.

    scoring : str or None, default=None
        Name of a scikit-learn scorer for the structure weight, such as
        ``"accuracy"`` or ``"neg_log_loss"``. None uses the area under the ROC
        curve: ``"roc_auc"`` for two classes and ``"roc_auc_ovr"`` (macro
        one-vs-rest) for more.

    max_iter : int, default=200
        Maximum number of iterations of the graphical-lasso solver in the
        final refit. Search fits get 10% of it.

    scale_data : bool, default=True
        If True, standardize each column before fitting, using the mean and
        standard deviation of the training data.

    impute_missing : bool, default=False
        If True, replace missing values (NaN) with the training column means.
        If False, missing values raise an error.

    n_jobs : int or None, default=None
        Number of parallel jobs for the search. Each penalty in each fold is
        one job. None means 1 unless in a ``joblib.parallel_backend``
        context; -1 uses all processors.

    verbose : bool, default=False
        If True, print the chosen penalty and structure weight.

    Attributes
    ----------
    best_estimator_ : DisCo
        The model refit to all the training data at the chosen pair.

    alpha_ : float
        Chosen penalty. ``best_estimator_.alpha_`` can be larger if a graph
        could not be estimated at this value.

    structure_weight_ : float
        Chosen structure weight.

    best_params_ : dict
        The chosen pair, as ``{"alpha": alpha_, "structure_weight":
        structure_weight_}``.

    best_score_ : float
        Mean held-out score of the chosen structure weight.

    best_index_ : int
        Index of the chosen weight in the arrays of ``cv_results_``.

    cv_results_ : dict of ndarrays
        Structure-weight search results at the chosen penalty, in the format
        of scikit-learn's ``GridSearchCV``, one entry per weight:
        ``"param_structure_weight"``, ``"split{k}_test_score"`` for each fold
        k, ``"mean_test_score"``, ``"std_test_score"`` and
        ``"rank_test_score"``. A score is NaN where the scoring failed; means
        and standard deviations are taken over the folds where it did not.
        It can be passed to ``pandas.DataFrame``.

    alpha_cv_results_ : dict of ndarrays
        Penalty search results, as in scikit-learn's GraphicalLassoCV:
        ``"alphas"``, ``"split{k}_test_score"`` (mean held-out
        class-conditional log-likelihood in fold k), ``"mean_test_score"`` and
        ``"std_test_score"``. The mean is NaN for a penalty whose fit failed in
        any fold; such a penalty is not chosen.

    alphas_ : ndarray of shape (n_alphas,)
        Penalties searched, in increasing order.

    structure_weights_ : ndarray of shape (n_weights,)
        Structure weights searched, in increasing order.

    n_splits_ : int
        Number of cross-validation folds.

    classes_ : ndarray of shape (n_classes,)
        Class labels, sorted.

    n_iter_ : int
        Largest number of graphical-lasso iterations used by any graph of the
        refit model.

    d_level_ : float
        Symmetric Jeffreys divergence (in nats; ``D_mu`` / ``D_level``)
        attributable to class-mean differences in ``best_estimator_``, averaged
        over unordered class pairs.

    d_dep_ : float
        Symmetric Jeffreys divergence (in nats; ``D_Theta`` / ``D_dep``)
        attributable to precision-matrix differences in ``best_estimator_``,
        averaged over unordered class pairs.

    d_total_ : float
        Total symmetric Jeffreys divergence, ``d_level_ + d_dep_``.

    dep_share_ : float
        Share of total divergence attributable to the dependency channel
        (``eta_Theta``), ``d_dep_ / (d_level_ + d_dep_)`` in ``[0, 1]``
        (0 if ``d_total_ == 0``; percentage ``%_dep = 100 * dep_share_``).

    n_features_in_ : int
        Number of features seen during fit.

    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during fit. Defined only when X has feature
        names that are all strings.

    See Also
    --------
    DisCo : The classifier with the penalty chosen by cross-validated
        likelihood and a fixed structure weight.

    Examples
    --------
    >>> import numpy as np
    >>> from disco import DisCoCV
    >>> rng = np.random.default_rng(0)
    >>> X = rng.normal(size=(200, 5))
    >>> y = np.repeat([0, 1], 100)
    >>> X[y == 1, 0] += 1.0
    >>> model = DisCoCV(alphas=3, structure_weights=5, cv=3).fit(X, y)
    >>> sorted(model.best_params_)
    ['alpha', 'structure_weight']
    >>> model.predict_proba(X[:2]).shape
    (2, 2)
    """

    def __init__(
        self,
        *,
        alphas=10,
        structure_weights=30,
        cv=5,
        scoring=None,
        max_iter=200,
        scale_data=True,
        impute_missing=False,
        n_jobs=None,
        verbose=False,
    ):
        # Store the settings as given (the same rule as DisCo.__init__)
        self.alphas = alphas
        self.structure_weights = structure_weights
        self.cv = cv
        self.scoring = scoring
        self.max_iter = max_iter
        self.scale_data = scale_data
        self.impute_missing = impute_missing
        self.n_jobs = n_jobs
        self.verbose = verbose

    def _make_disco(self, **params):
        """Return an unfitted DisCo that shares this model's settings."""
        # A DisCo with this model's settings; **params adds or overrides settings
        # (e.g., alpha, structure_weight)
        return DisCo(
            alphas=self.alphas,
            cv=self.cv,
            max_iter=self.max_iter,
            scale_data=self.scale_data,
            impute_missing=self.impute_missing,
            n_jobs=self.n_jobs,
            **params,
        )

    def fit(self, X, y, groups=None):
        """Choose the penalty, then the structure weight, then refit DisCo.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, one row per respondent and one column per item.
        y : array-like of shape (n_samples,)
            Class labels. There must be at least two classes, each with at
            least two samples.
        groups : array-like of shape (n_samples,) or None, default=None
            Group label of each row, such as a respondent identifier when one
            respondent contributes several rows. Rows of one group are kept in
            the same fold.

        Returns
        -------
        self : DisCoCV
            The fitted model.

        Raises
        ------
        ValueError
            If a grid or ``max_iter`` is invalid, if y has fewer than two
            classes, or if a class has fewer than two samples. If every penalty failed in some fold, the largest penalty
            on the grid is used, and if no structure weight could be scored,
            the largest weight, each with a warning.
        """
        # Validate the settings before the slow search, so a bad one fails at
        # once
        # An unfitted DisCo with the same settings; it runs the penalty search
        search = self._make_disco()
        # Check its alpha and max_iter settings
        search._check_params()
        # The candidate weights. An integer gives that many evenly spaced from 0 to
        # 1; a list must hold numbers in [0, 1]
        structure_weights = _grid(
            self.structure_weights,
            "structure_weights",
            1,
            lambda n: np.linspace(0.0, 1.0, n),
            lambda grid: (grid >= 0) & (grid <= 1),
            "numbers in [0, 1]",
        )
        # Keep the data as passed (e.g., a DataFrame with column names) for the final
        # refit
        X_in = X
        # Check X and y and set classes_ (the same checks as DisCo)
        X, y = self._validate_training_data(X, y)
        # Default scorer: AUROC, or its one-vs-rest version for more than two classes
        if self.scoring is None:
            scoring = "roc_auc" if len(self.classes_) == 2 else "roc_auc_ovr"
        else:
            # Otherwise the scorer the user named
            scoring = self.scoring
        scorer = get_scorer(scoring)
        X_scaled = search._fit_preprocessing(X)

        self.structure_weights_ = structure_weights

        # 1. The penalty, by DisCo's own search. Each of its fits is also
        # scored at every structure weight
        # Run DisCo's penalty search; it returns the chosen penalty and each fold's
        # weight scores at that penalty
        self.alpha_, weight_scores = search._search_penalty(
            # the data as passed, for the folds
            X,
            # the data imputed and scaled, for the penalty grid
            X_scaled,
            y,
            groups,
            # the weights to score on each fit
            self.structure_weights_,
            # the scoring function
            scorer,
        )
        # Copy the search results from the search model onto this model
        self.alphas_ = search.alphas_
        self.alpha_cv_results_ = search.alpha_cv_results_
        self.n_splits_ = search.n_splits_

        # 2. The structure weight, by held-out score at that penalty, in the
        # format of scikit-learn's GridSearchCV
        # Average each weight's score over the folds and choose the best.
        # ignore_failed=True: each weight is averaged over the folds where it could
        # be scored
        self.cv_results_, self.best_index_ = _summarize_search(
            weight_scores,
            "param_structure_weight",
            self.structure_weights_,
            "structure weight",
            ignore_failed=True,
        )
        # Mean score of each weight
        mean = self.cv_results_["mean_test_score"]
        # Rank 1 is best; weights with no score rank last
        # rankdata ranks the negated means, so the highest mean gets rank 1. NaN is
        # replaced by -inf first, so unscored weights rank last; method="min" gives
        # tied weights the same rank
        self.cv_results_["rank_test_score"] = rankdata(
            -np.nan_to_num(mean, nan=-np.inf), method="min"
        ).astype(np.int32)
        # The chosen weight
        self.structure_weight_ = float(self.structure_weights_[self.best_index_])
        # Its mean held-out score
        self.best_score_ = float(mean[self.best_index_])
        # Both choices, in the form scikit-learn's searches report them
        self.best_params_ = {
            "alpha": self.alpha_,
            "structure_weight": self.structure_weight_,
        }
        if self.verbose:
            print(
                f"  Chosen by CV: alpha = {self.alpha_:.4f} (likelihood), "
                f"structure_weight = {self.structure_weight_:.3f} "
                f"({scoring} = {self.best_score_:.3f})"
            )

        # Refit on the data as passed, so DataFrame column names are kept
        # Refit DisCo to all training data at the chosen penalty and weight
        self.best_estimator_ = self._make_disco(
            alpha=self.alpha_, structure_weight=self.structure_weight_
        ).fit(X_in, y)
        # Iteration count of the refit model
        self.n_iter_ = self.best_estimator_.n_iter_
        self.d_level_ = self.best_estimator_.d_level_
        self.d_dep_ = self.best_estimator_.d_dep_
        self.d_total_ = self.best_estimator_.d_total_
        self.dep_share_ = self.best_estimator_.dep_share_
        return self

    def channel_divergence(self, structure_weight=None):
        """Compute exact dual-channel Jeffreys divergence decomposition on ``best_estimator_``."""
        check_is_fitted(self)
        return self.best_estimator_.channel_divergence(structure_weight=structure_weight)

    def decompose_log_odds(self, X, classes=None, structure_weight=None):
        """Decompose respondent-level log-odds on ``best_estimator_``."""
        check_is_fitted(self)
        return self.best_estimator_.decompose_log_odds(
            X, classes=classes, structure_weight=structure_weight
        )

    def _joint_log_likelihood(self, X):
        """Return the unnormalized class scores of the refit model."""
        # Error if not fitted
        check_is_fitted(self)
        # The refit DisCo's class scores; predict, predict_proba and
        # predict_log_proba in the base class work from these
        return self.best_estimator_._joint_log_likelihood(X)
