"""DisCo: Discriminant Analysis of Conditional Dependence.

A scikit-learn compatible classifier for detecting distorted survey
responses. DisCo fits one sparse Gaussian graphical model (a mean vector and
a sparse precision matrix) per response process and assigns each respondent
to the process whose dependency structure best explains their responses.

:class:`DisCo` chooses the graphical-lasso penalty by cross-validated
class-conditional likelihood (or takes it as given) and fits the model at a
fixed structure weight.

:class:`DisCoCV` also chooses the structure weight, by cross-validated AUROC at
that penalty, and refits DisCo at the chosen pair.
"""

from .core import DisCo, DisCoCV

__all__ = ["DisCo", "DisCoCV"]
__version__ = "0.3.0"
