import rpy2.robjects as ro
from .tidystats.base import summary_text
from .tidystats.bridge import ensure_r_input

__all__ = ["get_summary", "make_rfunc"]


def get_summary(r_model):
    """What R prints for a model's `summary() <https://www.rdocumentation.org/packages/base/topics/summary>`_, as a multi-line string, from ``tidystats.summary_text()``

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model

    Returns:
        str: R's printed summary, in full
    """
    return summary_text(r_model)


def make_rfunc(r_code):
    """Make a function from an R code string useable with a python object.

    Args:
        r_code (str): R code that defines a function

    Returns:
        Callable: the R function, wrapped to convert Python inputs to R

    Example:

        >>> from pymer4 import load_dataset
        >>> from pymer4.models import lm
        >>> from pymer4.rfuncs import make_rfunc
        >>> # Make a function that returns the coefficients of a model
        >>> coefficients = make_rfunc('''
        ... function(model) {
        ...     coef(model)
        ... }
        ... ''')
        >>> # Use the function by passing in a model's .r_model attribute
        >>> ols = lm("mpg ~ hp + wt", data=load_dataset("mtcars"))
        >>> ols.fit()
        pymer4.models.lm(fitted=True, formula=mpg ~ hp + wt)
        >>> list(coefficients(ols.r_model).names)
        ['(Intercept)', 'hp', 'wt']
    """

    func = ro.r(r_code)
    return ensure_r_input(func)
