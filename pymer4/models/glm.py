from .lm import lm
from .base import requires_fit
from polars import DataFrame
from .. import plots
from ..tidystats.stats import glm as glm_
from ..tidystats.tables import summary_glm_table
from rpy2.robjects.packages import importr

lib_stats = importr("stats")


class glm(lm):
    """Generalized linear model estimated via MLE. Inherits from lm.

    This class implements generalized linear models using Maximum Likelihood Estimation.
    It extends the base linear model class to handle different response distributions
    and link functions.

    The formula can transform continuous predictors: `center(x) <https://easystats.github.io/datawizard/reference/center.html>`_ subtracts the mean, `standardize(x) <https://easystats.github.io/datawizard/reference/standardize.html>`_ z-scores, `normalize(x) <https://easystats.github.io/datawizard/reference/normalize.html>`_ maps to 0-1 and `rescale(x, to = c(0, 10)) <https://easystats.github.io/datawizard/reference/rescale.html>`_ maps to a given range. R applies the mean, SD or range of the training data to new data, so ``.predict()``, ``.empredict()`` and ``.emmeans(at=...)`` take raw values.

    Do not use `ranktransform() <https://easystats.github.io/datawizard/reference/ranktransform.html>`_ or center within groups in the formula: R recomputes both from the new data, so predictions are wrong but no error is raised. Add a column with ``pymer4.expressions`` instead, e.g. ``rank("x")`` or ``center("x").over("g")``, and pass new values on that column's scale.

    Do not put ``center()``, ``standardize()``, ``normalize()`` or ``rescale()`` inside another call either, e.g. ``I(center(x)^2)``: R then recomputes the mean, SD or range from the new data, so predictions are wrong but no error is raised. Use ``poly(x, 2)`` for a quadratic. Another call inside them works, e.g. ``center(log(x))``.

    Args:
        formula (str): R-style formula specifying the model
        data (DataFrame): Input data for the model; column names may not start with '.', which marks the columns ``fit()`` adds from R
        family (str): Response distribution family (e.g. "gaussian", "binomial"). Defaults to "gaussian"
        link (str): Link function to use. Defaults to "default" which uses the canonical link for each family
        **kwargs: passed to ``model`` (e.g. ``weights``) and then to ``glm()`` in R

    Examples:
        >>> model = glm("y ~ center(x)", data=data, family="binomial")
        >>> model.fit()
        >>> model.empredict({"x": [1, 2]})  # raw values of x
    """

    _conf_methods = ("wald", "profile", "boot")

    def __init__(self, formula, data, family="gaussian", link="default", **kwargs):
        super().__init__(formula, data, family=family, link=link, **kwargs)
        self._r_func = glm_
        self._summary_func = summary_glm_table

    def fit(
        self,
        summary=False,
        conf_method="wald",
        nboot=1000,
        save_boots=True,
        parallel="multicore",
        ncpus=4,
        conf_type="perc",
        seed=None,
        verbose=True,
    ):
        """Fit a GLM using ``glm()`` in R.

        Args:
            summary (bool, optional): Whether to return the model summary. Defaults to False
            conf_method (str, optional): ``"wald"`` for R's `confint.default() <https://www.rdocumentation.org/packages/stats/topics/confint>`_ (normal intervals), ``"profile"`` for R's ``confint()`` (profile likelihood, as ``broom::tidy(conf.int = TRUE)``), or ``"boot"`` for bootstrap intervals. Defaults to "wald"
            nboot (int, optional): Number of bootstrap samples. Defaults to 1000
            save_boots (bool, optional): Whether to save bootstrap samples. Defaults to True
            parallel (str, optional): Parallelization for bootstrapping: "no", "multicore", or "snow". Defaults to "multicore"
            ncpus (int, optional): Number of cores to use for parallelization. Defaults to 4
            conf_type (str, optional): Bootstrap interval type from `boot::boot.ci() <https://www.rdocumentation.org/packages/boot/topics/boot.ci>`_: ``"perc"``, ``"basic"``, ``"norm"``, or ``"bca"``. Defaults to "perc"
            seed (int, optional): seed for R's random number generator (``set.seed()``) before bootstrapping, for reproducible intervals. Defaults to None
            verbose (bool, optional): whether to print R's messages and warnings from fitting. Defaults to True

        Returns:
            glm | GT: the fitted model itself, so calls can be chained, or the summary table if ``summary=True``
        """

        super().fit(
            conf_method=conf_method,
            nboot=nboot,
            save_boots=save_boots,
            parallel=parallel,
            ncpus=ncpus,
            conf_type=conf_type,
            seed=seed,
            verbose=verbose,
        )
        if summary:
            return self.summary()
        return self

    @requires_fit
    def summary(self, pretty=True, decimals=3, exponentiate=False):
        """Print a nicely formatted summary table that contains ``.result_fit``

        Args:
            pretty (bool): return a ``great_tables`` table; otherwise print R's summary. Defaults to True
            decimals (int): number of decimal places to round to; p-values are rounded to ``decimals + 1`` places. Defaults to 3
            exponentiate (bool): show fixed effects exponentiated by `broom::tidy(exponentiate = TRUE) <https://broom.tidymodels.org/reference/tidy.glm.html>`_, e.g. odds ratios for logistic models, without the SE column, which R leaves on the link scale. A bootstrap fit's bootstrap intervals are exponentiated too. Requires ``pretty=True``. Defaults to False. For a polars table of exponentiated estimates to compute with, use ``tidystats.fixed_effects(model, exponentiate=True)``

        Raises:
            ValueError: if ``exponentiate=True`` and ``pretty=False``, because R's ``summary()`` printout has no exponentiated form
        """
        if exponentiate and not pretty:
            raise ValueError(
                "exponentiate applies to the summary table; use pretty=True"
            )
        if pretty:
            return self._summary_func(
                self, exponentiate=exponentiate, decimals=decimals
            )
        return super().summary(pretty=False)

    @requires_fit
    def plot_fit(self, exponentiate=False, **kwargs):
        """Forest plot of ``.result_fit``: each term's estimate and confidence interval, with a line at 0 (``plots.fit()``).

        Args:
            exponentiate (bool): plot the estimates and intervals ``.summary(exponentiate=True)`` shows, e.g. odds ratios for logistic models, on a log axis with a line at 1. Defaults to False
            **kwargs: ``sns.FacetGrid`` arguments (``height``, ``aspect``, ...), point styles (``color``, ``marker``, ...), ``interval_kws`` and ``ref_kws``

        Returns:
            FacetGrid: the plot
        """
        if not exponentiate:
            return plots.fit(self.result_fit, **kwargs)
        self._route_r_output()
        return plots.fit(self._result_fit_odds(), null=1, log_scale=True, **kwargs)

    def predict(self, data: DataFrame, type_predict="response", **kwargs):
        """Make predictions from the model accounting for the link function.

        Args:
            data (DataFrame): Data to make predictions on
            type_predict (str, optional): Type of prediction to compute ("response" or "link"). Defaults to "response"
            **kwargs: Additional keyword arguments passed to predict function

        Returns:
            ndarray: Predicted values
        """
        return super().predict(data, type=type_predict, **kwargs)
