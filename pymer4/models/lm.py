from .base import model
from ..tidystats.stats import lm as lm_
from ..tidystats.tables import summary_lm_table
from ..tidystats.stats import boot_lm
from ..tidystats.base import set_seed


class lm(model):
    """Linear model for Ordinary Least Squares (OLS) regression.

    This class implements a linear regression model using OLS estimation. It inherits from the base model
    class and provides additional functionality specific to linear regression, including bootstrapping
    confidence intervals and summary statistics.

    The formula can transform continuous predictors: `center(x) <https://easystats.github.io/datawizard/reference/center.html>`_ subtracts the mean, `standardize(x) <https://easystats.github.io/datawizard/reference/standardize.html>`_ z-scores, `normalize(x) <https://easystats.github.io/datawizard/reference/normalize.html>`_ maps to 0-1 and `rescale(x, to = c(0, 10)) <https://easystats.github.io/datawizard/reference/rescale.html>`_ maps to a given range. R applies the mean, SD or range of the training data to new data, so ``.predict()``, ``.empredict()`` and ``.emmeans(at=...)`` take raw values.

    Do not use `ranktransform() <https://easystats.github.io/datawizard/reference/ranktransform.html>`_ or center within groups in the formula: R recomputes both from the new data, so predictions are wrong but no error is raised. Add a column with ``pymer4.expressions`` instead, e.g. ``rank("x")`` or ``center("x").over("g")``, and pass new values on that column's scale.

    Do not put ``center()``, ``standardize()``, ``normalize()`` or ``rescale()`` inside another call either, e.g. ``I(center(x)^2)``: R then recomputes the mean, SD or range from the new data, so predictions are wrong but no error is raised. Use ``poly(x, 2)`` for a quadratic. Another call inside them works, e.g. ``center(log(x))``.

    Args:
        formula (str): R-style formula specifying the model.
        data (DataFrame): Input data for the model; column names may not start with '.', which marks the columns ``fit()`` adds from R
        **kwargs: passed to ``model`` (e.g. ``weights``) and then to ``lm()`` in R.

    Examples:
        >>> model = lm("y ~ center(x)", data=data)
        >>> model.fit()
        >>> model.empredict({"x": [1, 2]})  # raw values of x
    """

    _conf_methods = ("wald", "boot")

    def __init__(self, formula, data, **kwargs):
        """Initialize the linear model.

        Args:
            formula (str): R-style formula specifying the model.
            data (DataFrame): Input data for the model; column names may not start with '.', which marks the columns ``fit()`` adds from R
            **kwargs: passed to ``model`` (e.g. ``weights``) and then to ``lm()`` in R.
        """
        super().__init__(formula, data, **kwargs)
        self._r_func = lm_
        self._summary_func = summary_lm_table

    def _bootstrap(
        self,
        nboot,
        save_boots,
        parallel="multicore",
        ncpus=4,
        conf_type="perc",
    ):
        """Bootstrap confidence intervals of the coefficients by resampling the rows used in the fit, with ``pymer4.tidystats.stats.boot_lm()``.

        Args:
            nboot (int): Number of bootstrap samples
            save_boots (bool): Whether to save bootstrap samples to ``.result_boots``
            parallel (str, optional): Parallelization for bootstrapping: "no", "multicore", or "snow". Defaults to "multicore"
            ncpus (int, optional): Number of cores to use for parallelization. Defaults to 4
            conf_type (str, optional): Interval type: ``"perc"``, ``"basic"``, ``"norm"``, or ``"bca"``. Defaults to "perc"
        """
        cis, boots = boot_lm(
            self.r_model,
            nboot=nboot,
            parallel=parallel,
            ncpus=ncpus,
            conf_method=conf_type,
        )
        # match by term: rows R cannot estimate (aliased terms) have no bootstrap interval
        cis = self.result_fit.select("term").join(
            cis, on="term", how="left", maintain_order="left"
        )
        self.result_fit = self.result_fit.with_columns(
            conf_low=cis["conf_low"].fill_nan(None),
            conf_high=cis["conf_high"].fill_nan(None),
        )
        if save_boots:
            self.result_boots = boots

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
        """Fit a model using ``lm()`` in R.

        Args:
            summary (bool, optional): Whether to return the model summary. Defaults to False.
            conf_method (str, optional): ``"wald"`` for R's `confint() <https://www.rdocumentation.org/packages/stats/topics/confint>`_ (t intervals, as ``broom::tidy(conf.int = TRUE)``) or ``"boot"`` for bootstrap intervals. Defaults to "wald"
            nboot (int, optional): Number of bootstrap samples. Defaults to 1000.
            save_boots (bool, optional): Whether to save bootstrap samples. Defaults to True.
            parallel (str, optional): Parallelization for bootstrapping: "no", "multicore", or "snow". Defaults to "multicore"
            ncpus (int, optional): Number of cores to use for parallelization. Defaults to 4
            conf_type (str, optional): Bootstrap interval type from `boot::boot.ci() <https://www.rdocumentation.org/packages/boot/topics/boot.ci>`_: ``"perc"``, ``"basic"``, ``"norm"``, or ``"bca"``. Defaults to "perc"
            seed (int, optional): seed for R's random number generator (``set.seed()``) before bootstrapping, for reproducible intervals. Defaults to None
            verbose (bool, optional): whether to print R's messages and warnings from fitting. Defaults to True

        Returns:
            lm | GT: the fitted model itself, so calls can be chained, or the summary table if ``summary=True``

        Examples:
            >>> lm("mpg ~ cyl", data).set_factors("cyl").fit().params
        """
        if conf_method not in self._conf_methods:
            raise ValueError(
                f"conf_method must be one of {self._conf_methods}, not '{conf_method}'"
            )
        super().fit(
            conf_method=conf_method,
            nboot=nboot,
            save_boots=save_boots,
            verbose=verbose,
        )
        if conf_method == "boot":
            self.fitted = False  # until the bootstrap finishes
            if seed is not None:
                set_seed(seed)
            self._bootstrap(
                nboot,
                save_boots,
                parallel=parallel,
                ncpus=ncpus,
                conf_type=conf_type,
            )
            self.fitted = True
        if summary:
            return self.summary()
        return self
