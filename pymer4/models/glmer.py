from .lmer import lmer
from .base import _ExponentiableMixin, enable_logging, model, requires_fit
from ..tidystats.lme4 import glmer as glmer_
from ..tidystats.tables import summary_glmm_table
from polars import DataFrame


class glmer(_ExponentiableMixin, lmer):
    """Generalized linear mixed model, fit by maximum likelihood with `lme4::glmer() <https://www.rdocumentation.org/packages/lme4/topics/glmer>`_.

    Args:
        formula (str): R-style formula specifying the model, including random effects
        data (DataFrame): Input data for the model; column names may not start with '.', which marks the columns ``fit()`` adds from R. Store group IDs as whole numbers or text: R can label a float such as 100000.0 ``1e+05``
        family (str): name of an R family function, e.g. "binomial", "poisson", "Gamma" or "inverse_gaussian"; R's "inverse.gaussian" is accepted too; required. For a gaussian model with the identity link, use ``lmer``
        link (str): Link function to use. Defaults to "default" which uses the canonical link for each family
        **kwargs: passed to ``lme4::glmer()``, e.g. ``nAGQ=10`` for adaptive Gauss-Hermite quadrature instead of the Laplace approximation (single random intercept only). Use ``control`` (dict) for optimizer settings, either a dict passed to `lme4::glmerControl() <https://www.rdocumentation.org/packages/lme4/topics/lmerControl>`_, e.g. ``{"optimizer": "bobyqa", "optCtrl": {"maxfun": 1e5}}``, or the output of ``tidystats.glmer_control()``. Set them here; ``.fit()`` does not accept ``control``

    Examples:
        >>> model = glmer("y ~ center(x) + (center(x) | g)", data=data, family="binomial")
        >>> model.fit()
        >>> model.empredict({"x": [1, 2]})  # raw values of x
    """

    # broom.mixed's intervals, plus "boot", which pymer4 implements with lme4::bootMer()
    _conf_methods = ("wald", "profile", "boot")

    # glmer fits by maximum likelihood, so it has neither lmer's REML attribute
    # nor the REML in lmer's repr
    __repr__ = model.__repr__

    @property
    def REML(self):
        """Not available: reading it raises an ``AttributeError``, because ``glmer`` models are fit by maximum likelihood, so ``hasattr(model, "REML")`` is False"""
        raise AttributeError(
            "'glmer' models are fit by maximum likelihood and have no REML"
        )

    def __init__(self, formula, data, family, link="default", **kwargs):
        if family is None:
            raise ValueError(
                "glmer needs a family, e.g. family='binomial'; for a gaussian model with the identity link use lmer"
            )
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
        conf_level=0.95,
        bootMer_kwargs=None,
        seed=None,
        profile_varying=False,
        verbose=True,
        **kwargs,
    ):
        """Fit a generalized linear mixed effects model using R's `lme4::glmer() <https://www.rdocumentation.org/packages/lme4/topics/glmer>`_.

        Args:
            summary (bool, optional): Whether to return the model summary. Defaults to False
            conf_method (str, optional): Method for confidence intervals of fixed effects. Defaults to ``"wald"``. One of:

                - ``"wald"``: lme4's Wald intervals from the normal distribution, from `broom.mixed::tidy(conf.int = TRUE) <https://www.rdocumentation.org/packages/broom.mixed/topics/lme4_tidiers>`_
                - ``"profile"``: lme4's profile-likelihood intervals (`confint.merMod(method = "profile") <https://www.rdocumentation.org/packages/lme4/topics/confint.merMod>`_)
                - ``"boot"``: bootstrapped intervals using `lme4::bootMer() <https://www.rdocumentation.org/packages/lme4/topics/bootMer>`_, which performs a *parametric* bootstrap by default

                lme4 computes p-values from the normal distribution (z tests), also for families with a dispersion parameter such as Gamma.
            nboot (int, optional): Number of bootstrap samples when ``conf_method="boot"``. Defaults to 1000
            save_boots (bool, optional): Whether to save bootstrap samples to ``.result_boots``. Defaults to True
            parallel (str, optional): Parallelization for bootstrapping. Defaults to "multicore"
            ncpus (int, optional): Number of cores to use for parallelization. Defaults to 4
            conf_type (str, optional): How to calculate bootstrapped confidence intervals from the bootstrap distribution: ``"perc"``, ``"norm"``, or ``"basic"``. Defaults to "perc"
            conf_level (float, optional): confidence level of the intervals, Wald, profile and bootstrap alike. Random-effect standard deviations and correlations get intervals from the bootstrap, and from the profile with ``profile_varying=True``. Defaults to 0.95
            bootMer_kwargs (dict, optional): Additional arguments passed to ``lme4::bootMer()``, e.g. ``{"use_u": True}`` to keep random effects fixed at their estimates and only resample responses. Defaults to None
            seed (int, optional): seed for R's random number generator (``set.seed()``) before bootstrapping, for reproducible intervals. Defaults to None
            profile_varying (bool, optional): with ``conf_method="profile"``, whether to also profile the random-effect standard deviations and correlations, which gives ``.ranef_var`` and the summary table their intervals and takes much longer than the fixed effects alone. Defaults to False
            verbose (bool, optional): whether to print R's messages and warnings from fitting. Defaults to True

        Returns:
            glmer | GT: the fitted model itself, so calls can be chained, or the summary table if ``summary=True``

        Raises:
            TypeError: if ``control`` or another unknown argument is passed; set ``control`` when creating the model
            ValueError: if ``conf_method`` is not one of the values above, if ``profile_varying=True`` is given without ``conf_method="profile"``, or if a call in the formula discards levels or contrasts set with ``.set_factors()`` or ``.set_contrasts()``
        """
        return super().fit(
            summary=summary,
            conf_method=conf_method,
            nboot=nboot,
            save_boots=save_boots,
            parallel=parallel,
            ncpus=ncpus,
            conf_type=conf_type,
            conf_level=conf_level,
            bootMer_kwargs=bootMer_kwargs,
            seed=seed,
            profile_varying=profile_varying,
            verbose=verbose,
            **kwargs,
        )

    @requires_fit
    def summary(self, pretty=True, decimals=3, exponentiate=False):
        """A formatted summary table of ``.result_fit`` and the model's fit statistics, made with the ``great_tables`` package

        Args:
            pretty (bool): return a ``great_tables`` table; otherwise print R's `summary.merMod() <https://www.rdocumentation.org/packages/lme4/topics/summary>`_. Defaults to True
            decimals (int): number of decimal places to round to; p-values are rounded to ``decimals + 1`` significant figures. Defaults to 3
            exponentiate (bool): show fixed effects exponentiated by `broom.mixed::tidy(exponentiate = TRUE) <https://www.rdocumentation.org/packages/broom.mixed/topics/lme4_tidiers>`_, e.g. odds ratios for logistic models, without the SE column, which R leaves on the link scale. The estimate column is headed with the name R's ``parameters`` package gives them (``tidystats.coefficient_name()``), e.g. "Odds Ratio" or "IRR". A bootstrap fit's bootstrap intervals are exponentiated too. Requires ``pretty=True``. Defaults to False. For a polars table of exponentiated estimates to compute with, use ``tidystats.fixed_effects(model, exponentiate=True)``

        Returns:
            GT | None: summary table if ``pretty=True``

        Raises:
            ValueError: if the model is not fitted, or if ``exponentiate=True`` and ``pretty=False``, because R's ``summary()`` printout has no exponentiated form
        """
        return self._summary_exponentiable(pretty, decimals, exponentiate)

    def predict(self, data: DataFrame, use_rfx=True, type="response", **kwargs):
        """Make predictions using new data with `lme4::predict.merMod() <https://www.rdocumentation.org/packages/lme4/topics/predict.merMod>`_.

        Args:
            data (DataFrame): Input data for predictions
            use_rfx (bool, optional): Whether to include random effects in predictions. Defaults to True. Equivalent to ``re.form = NULL`` in R if True, ``re.form = NA`` if False; a ``re_form`` passed in ``kwargs`` is used instead
            type (str, optional): scale of the predictions: "response", e.g. probabilities, or "link", e.g. log-odds. Defaults to "response"
            **kwargs: passed to ``predict.merMod()``, e.g. ``re_form`` or ``se_fit=True``

        Returns:
            ndarray | DataFrame: predicted values; with ``se_fit=True``, a table of R's ``as.data.frame()`` of the result, with columns ``fit`` and ``se_fit``

        Raises:
            TypeError: if ``type_predict`` is passed instead of ``type``
            ValueError: if the model is not fitted
        """
        if "type_predict" in kwargs:
            # R would ignore it without an error and predict on the response scale
            raise TypeError("predict() takes type, not type_predict")
        return super().predict(data, use_rfx=use_rfx, type=type, **kwargs)
