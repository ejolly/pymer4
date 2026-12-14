from .lmer import lmer
from .base import enable_logging, requires_fit
from ..tidystats.lmerTest import glmer as glmer_
from ..tidystats.tables import summary_glmm_table
from polars import DataFrame
from rpy2.robjects.packages import importr

lib_stats = importr("stats")


class glmer(lmer):
    """Generalized linear mixed effects model estimated via Maximum Likelihood. Inherits from ``lmer``.

    This class implements generalized linear mixed effects models using `lme4::glmer() <https://www.rdocumentation.org/packages/lme4/topics/glmer>`_. It extends the linear mixed effects model class to handle different response distributions and link functions while accounting for random effects.

    The likelihood is approximated using the Laplace approximation by default. Pass ``nAGQ`` greater than 1 to use adaptive Gauss-Hermite quadrature instead, e.g. ``glmer(..., nAGQ=10)``. Like ``lme4``, this is only supported for models with a single scalar random effect (e.g. a single random intercept). Any additional keyword arguments are passed to ``lme4::glmer()``.

    The formula can transform continuous predictors, in random slopes too: `center(x) <https://easystats.github.io/datawizard/reference/center.html>`_ subtracts the mean, `standardize(x) <https://easystats.github.io/datawizard/reference/standardize.html>`_ z-scores, `normalize(x) <https://easystats.github.io/datawizard/reference/normalize.html>`_ maps to 0-1 and `rescale(x, to = c(0, 10)) <https://easystats.github.io/datawizard/reference/rescale.html>`_ maps to a given range. R applies the mean, SD or range of the training data to new data, so ``.predict()``, ``.empredict()`` and ``.emmeans(at=...)`` take raw values.

    Do not use `ranktransform() <https://easystats.github.io/datawizard/reference/ranktransform.html>`_ or center within groups in the formula: R recomputes both from the new data, so predictions are wrong but no error is raised. Add a column with ``pymer4.expressions`` instead, e.g. ``rank("x")`` or ``center("x").over("g")``, and pass new values on that column's scale.

    Do not put ``center()``, ``standardize()``, ``normalize()`` or ``rescale()`` inside another call either, e.g. ``I(center(x)^2)``: R then recomputes the mean, SD or range from the new data, so predictions are wrong but no error is raised. Use ``poly(x, 2)`` for a quadratic. Another call inside them works, e.g. ``center(log(x))``.

    Args:
        formula (str): R-style formula specifying the model, including random effects
        data (DataFrame): Input data for the model; column names may not start with '.', which marks the columns ``fit()`` adds from R. Store group IDs as whole numbers or text: R can label a float such as 100000.0 ``1e+05``
        family (str): Response distribution family (e.g. "gaussian", "binomial"). Defaults to "gaussian"
        link (str): Link function to use. Defaults to "default" which uses the canonical link for each family
        **kwargs: passed to ``lme4::glmer()``. Use ``control`` (dict) for optimizer settings, either a dict passed to `lme4::glmerControl() <https://www.rdocumentation.org/packages/lme4/topics/lmerControl>`_, e.g. ``{"optimizer": "bobyqa", "optCtrl": {"maxfun": 1e5}}``, or the output of ``tidystats.glmer_control()``. Set them here; ``.fit()`` does not accept ``control``

    Examples:
        >>> model = glmer("y ~ center(x) + (center(x) | g)", data=data, family="binomial")
        >>> model.fit()
        >>> model.empredict({"x": [1, 2]})  # raw values of x
    """

    def __init__(self, formula, data, family="gaussian", link="default", **kwargs):
        super().__init__(formula, data, family=family, link=link, **kwargs)
        self._r_func = glmer_
        self._summary_func = summary_glmm_table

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
        bootMer_kwargs={},
        seed=None,
        **kwargs,
    ):
        """Fit a generalized linear mixed effects model using ``glmer()`` in R.

        Args:
            summary (bool, optional): Whether to return the model summary. Defaults to False
            conf_method (str, optional): Method for confidence intervals of fixed effects. Defaults to ``"wald"``. One of:

                - ``"wald"`` or ``"normal"``: Wald intervals using a normal distribution
                - ``"residual"``: Wald intervals using a t-distribution with residual degrees of freedom
                - ``"ml1"`` or ``"betwithin"``: Wald intervals using a t-distribution with degrees of freedom from the "m-l-1" or between-within heuristics
                - ``"profile"``: profile-likelihood intervals
                - ``"boot"``: bootstrapped intervals using `lme4::bootMer() <https://www.rdocumentation.org/packages/lme4/topics/bootMer>`_, which performs a *parametric* bootstrap by default. p-values are still calculated using ``"wald"``

                All values except ``"boot"`` are passed to the ``ci_method`` argument of `parameters::model_parameters() <https://easystats.github.io/parameters/reference/model_parameters.merMod.html>`_. Satterthwaite degrees of freedom are only defined for linear mixed models (``lmer``).
            nboot (int, optional): Number of bootstrap samples when ``conf_method="boot"``. Defaults to 1000
            save_boots (bool, optional): Whether to save bootstrap samples to ``.result_boots``. Defaults to True
            parallel (str, optional): Parallelization for bootstrapping. Defaults to "multicore"
            ncpus (int, optional): Number of cores to use for parallelization. Defaults to 4
            conf_type (str, optional): How to calculate bootstrapped confidence intervals from the bootstrap distribution: ``"perc"``, ``"bca"``, ``"norm"``, or ``"basic"``. Defaults to "perc"
            bootMer_kwargs (dict, optional): Additional arguments passed to ``lme4::bootMer()``, e.g. ``{"use_u": True}`` to keep random effects fixed at their estimates and only resample responses. Defaults to {}
            seed (int, optional): seed for R's random number generator (``set.seed()``) before bootstrapping, for reproducible intervals. Defaults to None
            **kwargs: Additional arguments passed to ``parameters::model_parameters()``

        Returns:
            glmer | GT: the fitted model itself, so calls can be chained, or the summary table if ``summary=True``
        """
        super().fit(
            conf_method=conf_method,
            nboot=nboot,
            save_boots=save_boots,
            parallel=parallel,
            ncpus=ncpus,
            conf_type=conf_type,
            bootMer_kwargs=bootMer_kwargs,
            seed=seed,
            **kwargs,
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
            exponentiate (bool): show fixed effects exponentiated by `parameters::model_parameters(exponentiate = TRUE) <https://easystats.github.io/parameters/reference/model_parameters.html>`_, e.g. odds ratios for logistic models. A bootstrap fit's bootstrap intervals are exponentiated too. Requires ``pretty=True``. Defaults to False. For a polars table of exponentiated estimates to compute with, use ``tidystats.model_params(model.r_model, exponentiate=True)`` (add ``effects="fixed"``)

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

    def predict(self, data: DataFrame, use_rfx=True, type_predict="response", **kwargs):
        """Make predictions using new data accounting for the link function.

        Args:
            data (DataFrame): Input data for predictions
            use_rfx (bool, optional): Whether to include random effects in predictions. Defaults to True. Equivalent to ``re.form = NULL`` in R if True, ``re.form = NA`` if False
            type_predict (str, optional): Type of prediction to compute ("response" or "link"). Defaults to "response"
            **kwargs: Additional arguments passed to predict function

        Returns:
            ndarray: Predicted values
        """
        return super().predict(data, use_rfx=use_rfx, type=type_predict, **kwargs)
