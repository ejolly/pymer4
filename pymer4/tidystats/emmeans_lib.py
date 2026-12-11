from rpy2.robjects.packages import importr
import rpy2.robjects as ro
from .tibble import as_tibble
from .bridge import ensure_r_input, ensure_py_output

__all__ = [
    "contrast_coefs",
    "joint_tests",
    "emmeans",
    "emtrends",
    "grid_levels",
    "has_transformation",
    "ref_grid",
]

lib_emmeans = importr("emmeans")


@ensure_py_output
@ensure_r_input
def joint_tests(model, **kwargs):
    """Compute ANOVA-style F-tests using `emmeans::joint_tests <https://www.rdocumentation.org/packages/emmeans/versions/1.3.5.1/topics/joint_tests>`_

    Args:
        model (R model): `lm`, `glm`, `lmer` model
        **kwargs: passed to ``emmeans::joint_tests()``

    Returns:
        DataFrame: F-statistics table of main effects/interactions
    """
    return as_tibble(lib_emmeans.joint_tests(model, **kwargs))


@ensure_py_output
@ensure_r_input
def emmeans(model, specs, contrasts: str | dict | None = None, **kwargs):
    """This function combines functionality from `emmeans::emmeans <https://www.rdocumentation.org/packages/emmeans/versions/1.3.5.1/topics/emmeans>`_  and `emmeans::contrast <https://www.rdocumentation.org/packages/emmeans/versions/1.3.5.1/topics/contrast>`_, by first generating a grid and then optionally computing contrasts over it if ``contrasts`` is not None.

    Args:
        model (R model): `lm`, `glm`, `lmer` model
        specs (str): name of predictor
        contrasts (str | 'pairwise' | 'poly' | dict | None, optional): how to specify comparison within `specs`. Defaults to None.
        **kwargs: passed to ``emmeans::emmeans()`` and ``emmeans::contrast()``, e.g. ``by`` (str/list) additional predictors to subset by, or ``interaction`` (str | dict) contrasts between levels of ``by``

    Returns:
        DataFrame: Table of marginal effects and/or means
    """

    emm_grid = lib_emmeans.emmeans(model, spec=specs, **kwargs)

    if contrasts is None:
        return as_tibble(emm_grid)
    else:
        # By is already set by the grid above
        _ = kwargs.pop("by", None)
        interaction = kwargs.pop("interaction", None)
        if interaction is None:
            return as_tibble(lib_emmeans.contrast(emm_grid, contrasts, **kwargs))
        else:
            # We make multiple calls to contrast because the recursive nature of interaction kwarg, doesn't seem to be supported by rpy2
            marginals = lib_emmeans.contrast(emm_grid, contrasts, **kwargs)
            return as_tibble(
                lib_emmeans.contrast(
                    marginals, method=interaction, by=ro.NULL, **kwargs
                )
            )


@ensure_py_output
@ensure_r_input
def emtrends(model, contrasts: str | dict | None = None, **kwargs):
    """This function combines functionality from `emmeans::emtrends <https://www.rdocumentation.org/packages/emmeans/versions/1.3.5.1/topics/emtrends>`_ and `emmeans::contrast <https://www.rdocumentation.org/packages/emmeans/versions/1.3.5.1/topics/contrast>`_, by first generating a grid and then optionally computing contrasts over it if ``contrasts`` is not None.

    Args:
        model (R model): `lm`, `glm`, `lmer` model
        contrasts (str | 'pairwise' | 'poly' | dict | None, optional): how to specify comparison within `specs`. Defaults to None.
        **kwargs: passed to ``emmeans::emtrends()`` and ``emmeans::contrast()``, e.g. ``var`` (str) the predictor whose slopes are estimated, ``specs`` (str) predictor to compute slopes at each level of, ``by`` (str/list) additional predictors to subset by, or ``interaction`` (str | dict) contrasts between levels of ``by``

    Returns:
        DataFrame: Table of marginal effects and/or means
    """

    emm_grid = lib_emmeans.emtrends(model, **kwargs)

    if contrasts is None:
        return as_tibble(emm_grid)
    else:
        # By is already set by the grid above
        _ = kwargs.pop("by", None)
        interaction = kwargs.pop("interaction", None)
        if interaction is None:
            return as_tibble(lib_emmeans.contrast(emm_grid, contrasts, **kwargs))
        else:
            # We make multiple calls to contrast because the recursive nature of interaction kwarg, doesn't seem to be supported by rpy2
            marginals = lib_emmeans.contrast(emm_grid, contrasts, **kwargs)
            return as_tibble(
                lib_emmeans.contrast(
                    marginals, method=interaction, by=ro.NULL, **kwargs
                )
            )


@ensure_py_output
@ensure_r_input
def ref_grid(model, *args, **kwargs):
    """Create a reference grid of model predictions. Uses `emmeans::ref_grid <https://www.rdocumentation.org/packages/emmeans/versions/1.3.5.1/topics/ref_grid>`_ and `emmeans::summary_emmGrid <https://www.rdocumentation.org/packages/emmeans/versions/1.3.5.1/topics/summary_emmGrid>`_.

    Args:
        model (R model): `lm`, `glm`, `lmer`, or `glmer` model
        *args: passed to ``emmeans::ref_grid()``
        **kwargs: passed to ``emmeans::ref_grid()``, e.g. ``at`` (dict) predictor values to predict at

    Returns:
        DataFrame: predictions at each combination of predictor values in the grid
    """
    ref = lib_emmeans.ref_grid(model, *args, **kwargs)
    grid_summary = lib_emmeans.summary_emmGrid(ref)
    return grid_summary


@ensure_r_input
def has_transformation(model):
    """Whether a model's predictions can be converted to the units of ``y``: it has a link function, such as logit, or a transformed outcome in its formula, such as ``log(y)``. Read from the grid `emmeans::ref_grid() <https://rvlenth.github.io/emmeans/reference/ref_grid.html>`_ makes, which is what ``type="response"`` acts on.

    Args:
        model (R model): `lm`, `glm`, `lmer`, or `glmer` model

    Returns:
        bool: True if there is something to convert
    """
    # Only the scale is read, so skip R's slow degrees of freedom for mixed models
    grid = lib_emmeans.ref_grid(model, **{"lmer.df": "asymptotic"})
    return "tran" in grid.slots["misc"].names


@ensure_r_input
def grid_levels(model):
    """The values each predictor takes in the grid `emmeans::ref_grid() <https://rvlenth.github.io/emmeans/reference/ref_grid.html>`_ makes: every level of a factor, and the mean of a continuous predictor (or both of its values, if it has only two). Predictors are named as in the data, e.g. ``cyl`` for ``factor(cyl)``.

    Args:
        model (R model): `lm`, `glm`, `lmer`, or `glmer` model

    Returns:
        dict: predictor names and their lists of values
    """
    # Only the values are read, so skip R's slow degrees of freedom for mixed models
    grid = lib_emmeans.ref_grid(model, **{"lmer.df": "asymptotic"})
    levels = grid.slots["levels"]
    return {name: list(values) for name, values in zip(levels.names, levels)}


def contrast_coefs(method: str, levels: list):
    """The weights one of emmeans' `contrast methods <https://rvlenth.github.io/emmeans/reference/contrast-methods.html>`_ gives each level of a factor, e.g. from ``pairwise.emmc()``.

    Args:
        method (str): name of the contrast method, e.g. "pairwise", "consec" or "poly"
        levels (list): names of the factor's levels

    Returns:
        dict: each contrast's label and its weights, one per level
    """
    emmc = lib_emmeans.__dict__.get(f"{method}_emmc")
    if emmc is None:
        raise ValueError(f"emmeans has no contrast method named {method!r}")
    coefs = emmc(ro.StrVector(levels))
    return {label: list(weights) for label, weights in zip(coefs.names, coefs)}
