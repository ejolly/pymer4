import numpy as np
from .bridge import importr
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
lib_base = importr("base")
lib_stats = importr("stats")

# Arguments ref_grid() has used by the time emmeans() gets its grid; emtrends() drops
# the same ones
_GRID_ARGUMENTS = (
    "cov.reduce",
    "mult.levs",
    "vcov.",
    "data",
    "regrid",
    "tran",
    "wt.nuis",
)


def _split_at(r_model, at):
    """Split ``at`` into values ``ref_grid()`` can take and levels of factors made in the formula, e.g. ``cyl`` in ``factor(cyl)``.

    For those factors ``ref_grid(at=)`` reorders and rounds the levels, after which ``emtrends()`` returns wrong slopes and ``emmeans()`` can lose or mislabel levels.

    Returns:
        tuple: two dicts of predictor names and their values
    """
    if at is None or at is ro.NULL or len(at) == 0:
        return {}, {}
    frame = lib_stats.model_frame(r_model)
    # Plain columns need no parsing, and names with spaces would not parse
    columns_in_formula = set(lib_base.all_vars(lib_stats.formula(r_model)))
    made_in_formula = set()
    for variable, values in zip(frame.names, frame):
        if variable in columns_in_formula:
            continue
        if lib_base.is_factor(values)[0]:
            columns = set(lib_base.all_vars(lib_base.parse(text=variable)))
            made_in_formula |= columns - {variable}
    at = dict(zip(at.names, at))
    levels = {name: at.pop(name) for name in list(at) if name in made_in_formula}
    return at, levels


def _without_grid_arguments(kwargs):
    """The arguments that still apply once the grid is made"""
    used = {"at", *_GRID_ARGUMENTS}
    return {name: value for name, value in kwargs.items() if name not in used}


def _keep_levels(grid, levels):
    """Only the rows of an emmeans grid with these ``levels`` (dict), in their order, with the first variable fastest as R lists them"""
    names = grid.slots["levels"].names
    kept = dict(zip(names, grid.slots["levels"]))
    # With counterfactuals, R's at= also keeps these levels of the rows' actual values
    levels = {
        **levels,
        **{
            f"actual_{name}": levels[name]
            for name in levels
            if f"actual_{name}" in kept
        },
    }
    # A grid has one row per combination of levels, so its row numbers fill an array
    # with one dimension per variable
    sizes = [len(values) for values in kept.values()]
    row_numbers = lib_base.array(
        lib_base.seq_len(int(np.prod(sizes))), dim=ro.IntVector(sizes)
    )
    positions = [ro.IntVector(range(1, size + 1)) for size in sizes]
    for i, name in enumerate(names):
        if name in levels:
            # Match to the grid's own values, so "6" finds 6
            matches = lib_base.match(levels[name], kept[name])
            unknown = [
                str(level)
                for level, found in zip(levels[name], lib_base.is_na(matches))
                if found
            ]
            if unknown:
                # As R raises for at= on a factor column
                plural = "s" if len(unknown) > 1 else ""
                raise ValueError(
                    f"factor {name} has new level{plural} {', '.join(unknown)}"
                )
            positions[i] = matches
            kept[name] = kept[name].rx(positions[i])
    rows = lib_base.as_vector(row_numbers.rx(*positions))
    grid = ro.baseenv["["](grid, rows)

    # emmeans() reads the order of text levels from the column, as R's at= sets it
    table = grid.slots["grid"]
    for name in levels.keys() & kept.keys():
        if lib_base.is_factor(table.rx2(name))[0]:
            table.rx2[name] = lib_base.factor(
                table.rx2(name), levels=lib_base.unique(kept[name])
            )
    grid.slots["grid"] = table
    grid.slots["levels"] = ro.ListVector(kept)
    return grid


@ensure_py_output
@ensure_r_input
def joint_tests(r_model, **kwargs):
    """Compute ANOVA-style F-tests using `emmeans::joint_tests <https://www.rdocumentation.org/packages/emmeans/versions/1.3.5.1/topics/joint_tests>`_

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer` model
        **kwargs: passed to ``emmeans::joint_tests()``

    Returns:
        DataFrame: F-statistics table of main effects/interactions
    """
    return as_tibble(lib_emmeans.joint_tests(r_model, **kwargs))


def _check_interaction_has_contrasts(contrasts, interaction):
    """Raise if ``interaction`` is asked for without ``contrasts``; R's emmeans() and emtrends() ignore it without an error"""
    # @ensure_r_input has turned a None into R's NULL
    no_contrasts = contrasts is None or contrasts is ro.NULL
    no_interaction = (
        interaction is None or interaction is ro.NULL or interaction is False
    )
    if no_contrasts and not no_interaction:
        raise ValueError(
            'interaction compares contrasts, so it needs contrasts, e.g. contrasts="pairwise"'
        )


@ensure_py_output
@ensure_r_input
def emmeans(r_model, specs, contrasts: str | dict | None = None, **kwargs):
    """This function combines functionality from `emmeans::emmeans <https://www.rdocumentation.org/packages/emmeans/versions/1.3.5.1/topics/emmeans>`_  and `emmeans::contrast <https://www.rdocumentation.org/packages/emmeans/versions/1.3.5.1/topics/contrast>`_, by first generating a grid and then optionally computing contrasts over it if ``contrasts`` is not None.

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer` model
        specs (str): name of predictor
        contrasts (str | 'pairwise' | 'poly' | dict | None, optional): how to specify comparison within `specs`. Defaults to None.
        **kwargs: passed to ``emmeans::emmeans()`` and ``emmeans::contrast()``, e.g. ``by`` (str/list) additional predictors to subset by, or ``interaction`` (str | dict) how to compare each contrast across the levels of ``by``, all combinations of them when ``by`` lists several predictors, as ``contrast(contrasts, interaction, by = "contrast")`` in R

    Returns:
        DataFrame: Table of marginal effects and/or means

    Raises:
        ValueError: if ``interaction`` is given without ``contrasts``
    """
    _check_interaction_has_contrasts(contrasts, kwargs.get("interaction"))

    at, levels = _split_at(r_model, kwargs.get("at"))
    if levels:
        kwargs["at"] = ro.ListVector(at)
        by = kwargs.pop("by", ro.NULL)
        if "nuisance" in kwargs and "weights" in kwargs:
            # As emmeans() does: nuisance factors are averaged with the same weights
            kwargs.setdefault("wt.nuis", kwargs["weights"])
        grid = _keep_levels(lib_emmeans.ref_grid(r_model, **kwargs), levels)
        kwargs = _without_grid_arguments(kwargs)
        emm_grid = lib_emmeans.emmeans(grid, specs, by=by, **kwargs)
    else:
        emm_grid = lib_emmeans.emmeans(r_model, spec=specs, **kwargs)

    if contrasts is None:
        return as_tibble(emm_grid)
    else:
        # By is already set by the grid above
        _ = kwargs.pop("by", None)
        interaction = kwargs.pop("interaction", None)
        if interaction is None:
            return as_tibble(lib_emmeans.contrast(emm_grid, contrasts, **kwargs))
        else:
            # Compare each contrast across the cells of by, as R's
            # contrast(contrast(...), interaction, by = "contrast") does
            marginals = lib_emmeans.contrast(emm_grid, contrasts, **kwargs)
            return as_tibble(
                lib_emmeans.contrast(
                    marginals, method=interaction, by="contrast", **kwargs
                )
            )


@ensure_py_output
@ensure_r_input
def emtrends(r_model, contrasts: str | dict | None = None, **kwargs):
    """This function combines functionality from `emmeans::emtrends <https://www.rdocumentation.org/packages/emmeans/versions/1.3.5.1/topics/emtrends>`_ and `emmeans::contrast <https://www.rdocumentation.org/packages/emmeans/versions/1.3.5.1/topics/contrast>`_, by first generating a grid and then optionally computing contrasts over it if ``contrasts`` is not None.

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer` model
        contrasts (str | 'pairwise' | 'poly' | dict | None, optional): how to specify comparison within `specs`. Defaults to None.
        **kwargs: passed to ``emmeans::emtrends()`` and ``emmeans::contrast()``, e.g. ``var`` (str) the predictor whose slopes are estimated, ``specs`` (str) predictor to compute slopes at each level of, ``by`` (str/list) additional predictors to subset by, or ``interaction`` (str | dict) how to compare each contrast across the levels of ``by``, all combinations of them when ``by`` lists several predictors, as ``contrast(contrasts, interaction, by = "contrast")`` in R

    Returns:
        DataFrame: Table of marginal effects and/or means

    Raises:
        ValueError: if ``interaction`` is given without ``contrasts``
    """
    _check_interaction_has_contrasts(contrasts, kwargs.get("interaction"))

    at, levels = _split_at(r_model, kwargs.get("at"))
    if levels:
        kwargs["at"] = ro.ListVector(at)
        specs, by = kwargs.pop("specs"), kwargs.pop("by", ro.NULL)
        # Without specs, emtrends() gives the slope at every point of the grid
        grid = _keep_levels(lib_emmeans.emtrends(r_model, **kwargs), levels)
        kwargs = _without_grid_arguments(kwargs)
        del kwargs["var"]
        if "degree" in grid.slots["levels"].names:
            # With max.degree, emtrends() gives slopes of each degree separately
            by = lib_base.c(by, "degree")
        emm_grid = lib_emmeans.emmeans(grid, specs, by=by, **kwargs)
    else:
        emm_grid = lib_emmeans.emtrends(r_model, **kwargs)

    if contrasts is None:
        return as_tibble(emm_grid)
    else:
        # By is already set by the grid above
        _ = kwargs.pop("by", None)
        interaction = kwargs.pop("interaction", None)
        if interaction is None:
            return as_tibble(lib_emmeans.contrast(emm_grid, contrasts, **kwargs))
        else:
            # Compare each contrast across the cells of by, as R's
            # contrast(contrast(...), interaction, by = "contrast") does
            marginals = lib_emmeans.contrast(emm_grid, contrasts, **kwargs)
            return as_tibble(
                lib_emmeans.contrast(
                    marginals, method=interaction, by="contrast", **kwargs
                )
            )


@ensure_py_output
@ensure_r_input
def ref_grid(r_model, *args, **kwargs):
    """Create a reference grid of model predictions. Uses `emmeans::ref_grid <https://www.rdocumentation.org/packages/emmeans/versions/1.3.5.1/topics/ref_grid>`_ and `emmeans::summary_emmGrid <https://www.rdocumentation.org/packages/emmeans/versions/1.3.5.1/topics/summary_emmGrid>`_.

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model
        *args: passed to ``emmeans::ref_grid()``
        **kwargs: passed to ``emmeans::ref_grid()``, e.g. ``at`` (dict) predictor values to predict at

    Returns:
        DataFrame: predictions at each combination of predictor values in the grid
    """
    at, levels = _split_at(r_model, kwargs.get("at"))
    if levels:
        kwargs["at"] = ro.ListVector(at)
    ref = lib_emmeans.ref_grid(r_model, *args, **kwargs)
    if levels:
        ref = _keep_levels(ref, levels)
    grid_summary = lib_emmeans.summary_emmGrid(ref)
    return grid_summary


@ensure_r_input
def has_transformation(r_model):
    """Whether a model's predictions can be converted to the units of ``y``: it has a link function, such as logit, or a transformed outcome in its formula, such as ``log(y)``. The answer comes from the grid that `emmeans::ref_grid() <https://rvlenth.github.io/emmeans/reference/ref_grid.html>`_ makes, which is what ``type="response"`` converts.

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model

    Returns:
        bool: True if there is something to convert
    """
    # Only the scale is read, so skip R's slow degrees of freedom for mixed models
    grid = lib_emmeans.ref_grid(r_model, **{"lmer.df": "asymptotic"})
    return "tran" in grid.slots["misc"].names


@ensure_r_input
def grid_levels(r_model):
    """The values each predictor takes in the grid `emmeans::ref_grid() <https://rvlenth.github.io/emmeans/reference/ref_grid.html>`_ makes: every level of a factor, and the mean of a continuous predictor (or both of its values, if it has only two). Predictors are named as in the data, e.g. ``cyl`` for ``factor(cyl)``.

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model

    Returns:
        dict: predictor names and their lists of values
    """
    # Only the values are read, so skip R's slow degrees of freedom for mixed models
    grid = lib_emmeans.ref_grid(r_model, **{"lmer.df": "asymptotic"})
    levels = grid.slots["levels"]
    return {name: list(values) for name, values in zip(levels.names, levels)}


def _r_contrast_method(method: str) -> str:
    """R's name of one of emmeans' contrast methods, e.g. "trt.vs.ctrl" for "trt_vs_ctrl", from rpy2's table of the names it translated

    Raises:
        ValueError: if emmeans has no contrast method of that name
    """
    r_name = lib_emmeans._rpy2r.get(f"{method}_emmc")
    if r_name is None:
        raise ValueError(f"emmeans has no contrast method named {method!r}")
    return r_name.removesuffix(".emmc")


def contrast_coefs(method: str, levels: list):
    """The weight of each factor level in the contrasts made by one of emmeans' `contrast methods <https://rvlenth.github.io/emmeans/reference/contrast-methods.html>`_, e.g. from ``pairwise.emmc()``.

    Args:
        method (str): name of the contrast method, e.g. "pairwise", "consec" or "poly"
        levels (list): names of the factor's levels

    Returns:
        dict: each contrast's label and its weights, one per level

    Raises:
        ValueError: if emmeans has no contrast method of that name
    """
    _r_contrast_method(method)  # raises for a method emmeans doesn't have
    coefs = lib_emmeans.__dict__[f"{method}_emmc"](ro.StrVector(levels))
    return {label: list(weights) for label, weights in zip(coefs.names, coefs)}
