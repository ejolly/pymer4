import rpy2.robjects as ro
from .tidystats.bridge import ensure_r_input

__all__ = ["get_summary", "make_rfunc"]


def get_summary(r_model):
    """Get an R-style summary print out from a model as a multi-line string

    Args:
        r_model (R model): R model object

    Returns:
        str: the R summary output, starting at the coefficients (or convergence criterion) line
    """
    make_summary = make_rfunc("""
    function(model) {
    output <- capture.output(summary(model))
    return(output)
    }
    """)
    out = make_summary(r_model)
    cleaned = []
    skip_lines = True
    for line in out:
        line_str = str(line)
        if line_str.startswith("Coef") or "criterion at convergence" in line_str:
            skip_lines = False
        if not skip_lines:
            cleaned.append(line_str)
    return "\n".join(cleaned)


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
