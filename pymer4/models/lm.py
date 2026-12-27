from .base import enable_logging, model
from ..tidystats.stats import lm as lm_
from ..tidystats.tables import summary_lm_table
from ..tidystats.boot_lib import boot_lm
from ..tidystats.base import set_seed


class lm(model):
    """Linear model, fit by ordinary least squares with R's `lm() <https://www.rdocumentation.org/packages/stats/topics/lm>`_.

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

        Raises:
            ValueError: if ``family`` or ``link`` is given; use ``glm``
        """
        # glm extends lm and passes its family and link through here
        if type(self) is lm and ("family" in kwargs or "link" in kwargs):
            raise ValueError(
                "family= and link= are not arguments for lm, which fits a gaussian "
                "model with the identity link; use glm, e.g. glm(formula, data, family='binomial')"
            )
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
        conf_level=0.95,
    ):
        """Bootstrap confidence intervals of the coefficients by resampling the rows used in the fit, with ``pymer4.tidystats.boot_lib.boot_lm()``.

        Args:
            nboot (int): Number of bootstrap samples
            save_boots (bool): Whether to save bootstrap samples to ``.result_boots``
            parallel (str, optional): Parallelization for bootstrapping: "no", "multicore", or "snow". Defaults to "multicore"
            ncpus (int, optional): Number of cores to use for parallelization. Defaults to 4
            conf_type (str, optional): Interval type: ``"perc"``, ``"basic"``, ``"norm"``, or ``"bca"``. Defaults to "perc"
            conf_level (float, optional): confidence level of the intervals. Defaults to 0.95
        """
        cis, boots = boot_lm(
            self.r_model,
            nboot=nboot,
            parallel=parallel,
            ncpus=ncpus,
            conf_level=conf_level,
            conf_type=conf_type,
        )
        # match by term: rows R cannot estimate (aliased terms) have no bootstrap interval
        cis = self.result_fit.select("term").join(
            cis, on="term", how="left", maintain_order="left"
        )
        self._result_fit = self.result_fit.with_columns(
            conf_low=cis["conf_low"].fill_nan(None),
            conf_high=cis["conf_high"].fill_nan(None),
        )
        self._result_boots_summary = cis
        if save_boots:
            self._result_boots = boots

    @enable_logging
    def fit(
        self,
        summary=False,
        conf_method="wald",
        nboot=1000,
        save_boots=True,
        parallel="multicore",
        ncpus=4,
        conf_type="perc",
        conf_level=0.95,
        seed=None,
        verbose=True,
    ):
        """Fit a model using R's `stats::lm() <https://www.rdocumentation.org/packages/stats/topics/lm>`_.

        Args:
            summary (bool, optional): Whether to return the model summary. Defaults to False.
            conf_method (str, optional): ``"wald"`` for R's `confint() <https://www.rdocumentation.org/packages/stats/topics/confint>`_ (t intervals, as ``broom::tidy(conf.int = TRUE)``) or ``"boot"`` for bootstrap intervals. Defaults to "wald"
            nboot (int, optional): Number of bootstrap samples. Defaults to 1000.
            save_boots (bool, optional): Whether to save bootstrap samples. Defaults to True.
            parallel (str, optional): Parallelization for bootstrapping: "no", "multicore", or "snow". Defaults to "multicore"
            ncpus (int, optional): Number of cores to use for parallelization. Defaults to 4
            conf_type (str, optional): Bootstrap interval type from `boot::boot.ci() <https://www.rdocumentation.org/packages/boot/topics/boot.ci>`_: ``"perc"``, ``"basic"``, ``"norm"``, or ``"bca"``. Defaults to "perc"
            conf_level (float, optional): confidence level of the intervals, Wald and bootstrap alike. Defaults to 0.95
            seed (int, optional): seed for R's random number generator (``set.seed()``) before bootstrapping, for reproducible intervals. Defaults to None
            verbose (bool, optional): whether to print R's messages and warnings from fitting. Defaults to True

        Returns:
            lm | GT: the fitted model itself, so calls can be chained, or the summary table if ``summary=True``

        Raises:
            ValueError: if ``conf_method`` is not one of the values above, or if a call in the formula discards levels or contrasts set with ``.set_factors()`` or ``.set_contrasts()``

        Examples:
            >>> lm("mpg ~ cyl", data).set_factors("cyl").fit().params
        """
        if conf_method not in self._conf_methods:
            raise ValueError(
                f"conf_method must be one of {self._conf_methods} for {type(self).__name__} models, not {conf_method!r}"
            )
        super().fit(
            conf_method=conf_method,
            nboot=nboot,
            save_boots=save_boots,
            conf_level=conf_level,
            verbose=verbose,
        )
        if conf_method == "boot":
            self._fitted = False  # until the bootstrap finishes
            if seed is not None:
                set_seed(seed)
            self._bootstrap(
                nboot,
                save_boots,
                parallel=parallel,
                ncpus=ncpus,
                conf_type=conf_type,
                conf_level=conf_level,
            )
            self._fitted = True
        if summary:
            return self.summary()
        return self
