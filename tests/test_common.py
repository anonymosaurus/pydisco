"""scikit-learn's common estimator checks (the same tests the
scikit-learn-contrib project template runs)."""

from sklearn.utils.estimator_checks import parametrize_with_checks

from disco import DisCo, DisCoCV


@parametrize_with_checks(
    [
        DisCo(),
        DisCo(impute_missing=True),
        DisCoCV(alphas=3, structure_weights=3, cv=2),
    ]
)
def test_sklearn_compatible_estimator(estimator, check):
    check(estimator)
