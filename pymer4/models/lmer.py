from .base import enable_logging, requires_fit, model
from ..tidystats.broom import random_effects, tidy
from .. import plots
from ..tidystats.lmerTest import (
    ranef,
    lmer as lmer_,
    bootMer,
    lmer_control,
    glmer_control,
)
from ..tidystats.multimodel import coef
from ..tidystats.stats import sigma
from ..tidystats.base import set_seed
from ..tidystats.easystats import get_param_names, is_converged
from ..tidystats.tables import FAMILIES_WITHOUT_DISPERSION, summary_lmm_table
from polars import DataFrame, Float64, col, concat, lit
from rpy2.rinterface_lib.embedded import RRuntimeError
from rpy2.robjects import NULL, NA_Real

# conf_method values for each model type: broom.mixed's intervals, plus "boot",
# which pymer4 implements itself using lme4::bootMer()
LMM_CONF_METHODS = ("satterthwaite", "profile", "wald", "boot")
GLMM_CONF_METHODS = ("wald", "profile", "boot")


class lmer(model):
    """Linear mixed effects model estimated via ML/REML. Inherits from ``model``.

    This class implements linear mixed effects models using Maximum Likelihood or
    Restricted Maximum Likelihood estimation. It extends the base linear model class
    to handle random effects and nested data structures.

    Other keyword arguments go to ``lme4::lmer()``, e.g. ``REML=False``.

    The formula can transform continuous predictors, in random slopes too: `center(x) <https://easystats.github.io/datawizard/reference/center.html>`_ subtracts the mean, `standardize(x) <https://easystats.github.io/datawizard/reference/standardize.html>`_ z-scores, `normalize(x) <https://easystats.github.io/datawizard/reference/normalize.html>`_ maps to 0-1 and `rescale(x, to = c(0, 10)) <https://easystats.github.io/datawizard/reference/rescale.html>`_ maps to a given range. R applies the mean, SD or range of the training data to new data, so ``.predict()``, ``.empredict()`` and ``.emmeans(at=...)`` take raw values.

    Do not use `ranktransform() <https://easystats.github.io/datawizard/reference/ranktransform.html>`_ or center within groups in the formula: R recomputes both from the new data, so predictions are wrong but no error is raised. Add a column with ``pymer4.expressions`` instead, e.g. ``rank("x")`` or ``center("x").over("g")``, and pass new values on that column's scale.

    Do not put ``center()``, ``standardize()``, ``normalize()`` or ``rescale()`` inside another call either, e.g. ``I(center(x)^2)``: R then recomputes the mean, SD or range from the new data, so predictions are wrong but no error is raised. Use ``poly(x, 2)`` for a quadratic. Another call inside them works, e.g. ``center(log(x))``.

    Args:
        formula (str): R-style formula specifying the model, including random effects
        data (DataFrame): Input data for the model; column names may not start with '.', which marks the columns ``fit()`` adds from R. Store group IDs as whole numbers or text: R can label a float such as 100000.0 ``1e+05``
        **kwargs: passed to ``lme4::lmer()``. Use ``control`` (dict) for optimizer settings, either a dict passed to `lme4::lmerControl() <https://www.rdocumentation.org/packages/lme4/topics/lmerControl>`_, e.g. ``{"optimizer": "Nelder_Mead", "optCtrl": {"FtolAbs": 1e-8}}``, or the output of ``tidystats.lmer_control()``. Set them here; ``.fit()`` does not accept ``control``

    Examples:
        >>> model = lmer("y ~ center(x) + (center(x) | g)", data=data)
        >>> model.fit()
        >>> model.empredict({"x": [1, 2]})  # raw values of x
    """

    _is_mixed = True

    # Dotted names: these travel through R's ``...``, where rpy2 does not translate ``_``
    _emmeans_options = {"lmer.df": "satterthwaite", "lmerTest.limit": float("inf")}

    def __init__(self, formula, data, **kwargs):
        """Initialize the linear mixed effects model.

        Args:
            formula (str): R-style formula specifying the model, including random effects
            data (DataFrame): Input data for the model; column names may not start with '.', which marks the columns ``fit()`` adds from R
            **kwargs: passed to ``lme4::lmer()``, e.g. ``REML=False`` or ``control``
        """
        super().__init__(formula, data, **kwargs)
        self._r_func = lmer_
        self._summary_func = summary_lmm_table
        #: Each group's coefficients, fixed plus random effects, from R's ``coef()``; set by ``.fit()``
        self.varying_params = None
        self.ranef = None
        self.ranef_var = None
        #: lme4's message about convergence and singular fits from the last ``.fit()``
        self.convergence_status = None
        self._REML = self._init_kwargs.get("REML", True)

    @property
    def fixef(self):
        """The fixed effects, as R's `lme4::fixef() <https://www.rdocumentation.org/packages/lme4/topics/fixef>`_ returns them; alias for ``.params``. Each group's coefficients are ``.varying_params``"""
        return self.params

    @property
    def varying_offsets(self):
        """Each group's random effects: deviations from the fixed effects, from ``lme4::ranef()``"""
        return self.ranef

    @property
    def varying_spread_corr(self):
        """Random-effect standard deviations and correlations, and the residual standard deviation, from ``broom.mixed::tidy()``. Interval columns appear only when R gives intervals, e.g. after ``.fit(conf_method="boot")``"""
        return self.ranef_var

    def _initialize(self):
        """Build the R control object from a dict of options, then set up the R model.

        lme4 accepts a plain list of control options for ``lmer()`` but not ``glmer()``, so build it with ``lmerControl()`` or ``glmerControl()`` for both.
        """
        # Models saved before 0.9.3 have no _init_kwargs; super() raises for them
        control = getattr(self, "_init_kwargs", {}).get("control")
        if isinstance(control, dict):
            make_control = lmer_control if self.family is None else glmer_control
            self._init_kwargs["control"] = make_control(**control)
        super()._initialize()

    def _handle_rfx(self):
        """Sets `.ranef_var` using ``broom.mixed::tidy()`` and ``lme4::ranef()`` and ``lme4::coef()`` to get random effects and BLUPs."""

        # GLMMs that estimate a dispersion parameter (e.g. Gamma) need special
        # handling: lme4 >= 2.0 leaves their residual SD out of VarCorr(), which makes
        # broom.mixed <= 0.2.9.7 drop it, and error or duplicate rows when
        # conf_int=True. These models have no random-effect CIs to report anyway
        # (Wald gives NA and lme4 can't profile them), so skip CIs and add the
        # residual SD from sigma() if it's missing.
        has_dispersion = self.family not in (None, *FAMILIES_WITHOUT_DISPERSION)
        has_cis = not has_dispersion
        n_messages = len(self.r_console)
        try:
            self.ranef_var = tidy(self.r_model, effects="ran_pars", conf_int=has_cis)
        except RRuntimeError:
            # broom.mixed fails on CIs for structures such as diag(x | g), which have
            # fewer parameters than rows in its table
            has_cis = False
            n_with_error = len(self.r_console)
            self.ranef_var = tidy(self.r_model, effects="ran_pars")
            self.r_console[n_messages:n_with_error] = [
                "pymer4: broom.mixed cannot calculate confidence intervals for these "
                "random effects; only .fit(conf_method='boot') gives them\n"
            ]
        self.ranef_var = self.ranef_var.drop("effect", strict=False)
        if not has_cis:
            self.ranef_var = self.ranef_var.with_columns(
                conf_low=lit(None, Float64), conf_high=lit(None, Float64)
            )
        if has_dispersion and "Residual" not in self.ranef_var["group"].to_list():
            residual = DataFrame(
                {
                    "group": ["Residual"],
                    "term": ["sd__Observation"],
                    "estimate": [sigma(self.r_model)],
                    "conf_low": [None],
                    "conf_high": [None],
                },
                schema=self.ranef_var.schema,
            )
            self.ranef_var = concat([self.ranef_var, residual])
        # Leave out interval columns R left empty, as after a default fit
        intervals = ["conf_low", "conf_high"]
        if all(self.ranef_var[name].is_null().all() for name in intervals):
            self.ranef_var = self.ranef_var.drop(intervals)
        self.ranef = ranef(self.r_model)
        self.varying_params = coef(self.r_model)

        # Ensure multiple rfx are returned as a dict
        if isinstance(self.varying_params, list):
            fixed_names, random_names = get_param_names(self.r_model)
            self.varying_params = dict(zip(random_names.keys(), self.varying_params))
            self.ranef = dict(zip(random_names.keys(), self.ranef))

    def _bootstrap(
        self,
        nboot,
        save_boots,
        conf_method="perc",
        parallel="multicore",
        ncpus=4,
        conf_level=0.95,
        **kwargs,
    ):
        """Get bootstrapped estimates of model parameters using `lme4's confint.merMod <https://www.rdocumentation.org/packages/lme4/versions/1.1-36/topics/confint.merMod>`_. Unlike with `lm()`, we don't use `easystats` functions because they don't return the full bootstrap distribution for rfx, only ffx. We use `tidy` to summarize the bootstrap distributions and can therefore can use all the `conf_method` that it supports (e.g. `"perc"`, `"bca"`, `"norm"`, `"basic"`).

        Args:
            conf_method (str, optional): Type of bootstrap confidence intervals. Defaults to "perc"
            nboot (int, optional): Number of bootstrap samples. Defaults to 1000
            parallel (str, optional): Parallelization method. Defaults to "multicore"
            ncpus (int, optional): Number of CPUs to use. Defaults to 4
            conf_level (float, optional): Confidence level for intervals. Defaults to 0.95
            save_boots (bool, optional): Whether to save bootstrap samples. Defaults to True
            **kwargs: Additional arguments passed to confint

        Returns:
            tuple: (fix_cis, rfx_cis) - Fixed effects CIs and random effects CIs as polars DataFrames
        """
        cis, boots = bootMer(
            self.r_model,
            nsim=nboot,
            conf_level=conf_level,
            conf_method=conf_method,
            parallel=parallel,
            ncpus=ncpus,
            save_boots=save_boots,
            **kwargs,
        )
        self.cis = cis

        # Fixed CIs
        fixed_names = self.params["term"].to_list()
        fixed_lower = (
            cis.filter(col("term").is_in(fixed_names)).select("conf_low").to_series()
        )
        fixed_upper = (
            cis.filter(col("term").is_in(fixed_names)).select("conf_high").to_series()
        )
        self.result_fit = self.result_fit.with_columns(
            conf_low=fixed_lower,
            conf_high=fixed_upper,
        )

        # Drop fixed-effect rows and split out term col to term and group cols
        ranef_cis = (
            cis.filter(~col("term").is_in(fixed_names))
            .with_columns(
                col("term")
                .str.split_exact("___", 1)
                .struct.rename_fields(["term", "group"])
                .struct.unnest()
            )
            .select("group", "term", "conf_low", "conf_high")
        )
        self.ranef_var = self.ranef_var.drop(
            "conf_low", "conf_high", strict=False
        ).join(ranef_cis, on=["term", "group"])

        if save_boots:
            self.result_boots = boots

    @enable_logging
    def fit(
        self,
        summary=False,
        conf_method="satterthwaite",
        nboot=1000,
        save_boots=True,
        parallel="multicore",
        ncpus=4,
        conf_type="perc",
        bootMer_kwargs={},
        seed=None,
        verbose=True,
        **kwargs,
    ):
        """Fit a linear mixed effects model using ``lmer()`` in R with Satterthwaite degrees of freedom and p-values calculated using ``lmerTest``.

        Args:
            summary (bool, optional): Whether to return the model summary. Defaults to False
            conf_method (str, optional): Method for confidence intervals and degrees of freedom of fixed effects. Defaults to ``"satterthwaite"``. One of:

                - ``"satterthwaite"``: Satterthwaite t intervals (``lmerTest``), from `broom.mixed::tidy(conf.int = TRUE) <https://www.rdocumentation.org/packages/broom.mixed/topics/lme4_tidiers>`_
                - ``"wald"``: lme4's Wald intervals from the normal distribution (`confint.merMod(method = "Wald") <https://www.rdocumentation.org/packages/lme4/topics/confint.merMod>`_)
                - ``"profile"``: lme4's profile-likelihood intervals (``confint.merMod(method = "profile")``)
                - ``"boot"``: bootstrapped intervals using `lme4::bootMer() <https://www.rdocumentation.org/packages/lme4/topics/bootMer>`_, which performs a *parametric* bootstrap by default

                Degrees of freedom and p-values are always Satterthwaite.
            nboot (int, optional): Number of bootstrap samples when ``conf_method="boot"``. Defaults to 1000
            save_boots (bool, optional): Whether to save bootstrap samples to ``.result_boots``. Defaults to True
            parallel (str, optional): Parallelization for bootstrapping. Defaults to "multicore"
            ncpus (int, optional): Number of cores to use for parallelization. Defaults to 4
            conf_type (str, optional): How to calculate bootstrapped confidence intervals from the bootstrap distribution: ``"perc"``, ``"bca"``, ``"norm"``, or ``"basic"``. Defaults to "perc"
            bootMer_kwargs (dict, optional): Additional arguments passed to ``lme4::bootMer()``, e.g. ``{"type": "semiparametric", "use_u": True}`` for a semiparametric bootstrap that resamples residuals. Defaults to {}
            seed (int, optional): seed for R's random number generator (``set.seed()``) before bootstrapping, for reproducible intervals. Defaults to None
            verbose (bool, optional): whether to print R's messages and warnings from fitting. Defaults to True

        Returns:
            lmer | GT: the fitted model itself, so calls can be chained, or the summary table if ``summary=True``

        Raises:
            TypeError: if ``control`` or another unknown argument is passed; set ``control`` when creating the model
            ValueError: if ``conf_method`` is not supported for this model type
        """

        if "control" in kwargs:
            raise TypeError(
                f"Set control options when creating the model, e.g. {type(self).__name__}(formula, data, control={{'optimizer': 'bobyqa'}}), not in .fit()"
            )
        if kwargs:
            raise TypeError(
                f"fit() got an unexpected keyword argument {next(iter(kwargs))!r}"
            )

        valid_conf_methods = (
            LMM_CONF_METHODS if self.family is None else GLMM_CONF_METHODS
        )
        if conf_method not in valid_conf_methods:
            raise ValueError(
                f"conf_method must be one of {valid_conf_methods} for {type(self).__name__} models, not {conf_method!r}"
            )

        # Fixed effects from broom.mixed; a bootstrap fit replaces their intervals below
        if conf_method == "boot":
            if self.family is None:
                default_conf_method = "satterthwaite"
            else:
                default_conf_method = "wald"
        super().fit(
            conf_method=conf_method if conf_method != "boot" else default_conf_method,
            verbose=verbose,
        )
        self.fitted = False  # until the steps below finish

        # Store the conf_method in the fit_kwargs since we overwrite it in the super call
        self._fit_kwargs["conf_method"] = conf_method
        self._fit_kwargs["nboot"] = nboot
        self._fit_kwargs["boot_type"] = bootMer_kwargs.get("type", "parametric")

        # Get random effects
        self._handle_rfx()

        if conf_method == "boot":
            if seed is not None:
                set_seed(seed)
            self._bootstrap(
                nboot=nboot,
                save_boots=save_boots,
                conf_method=conf_type,
                parallel=parallel,
                ncpus=ncpus,
                **bootMer_kwargs,
            )

        # Handle convergence & singularity warnings
        did_converge, message = is_converged(self.r_model)
        self.convergence_status = message
        if not did_converge:
            self.r_console.append(message)

        self.fitted = True
        if summary:
            return self.summary()
        return self

    @enable_logging
    def jointtest(
        self,
        summary=False,
        auto_ss_3=True,
        jointtest_kwargs={},
        anova_kwargs={},
    ):
        """Calculate a Type-III ANOVA table for the model using ``joint_tests()`` in R.

        Args:
            summary (bool): whether to return the ANOVA summary. Defaults to False
            auto_ss_3 (bool): whether to automatically use balanced contrasts when calculating the result via `joint_tests()`. When False, will use the contrasts specified with `set_contrasts()` which defaults to `"contr.treatment"` and R's `anova()` function; Default is True. R's `anova()` tests the terms of `lm`, `glm` and `glmer` models in the order they are written (Type I) and those of `lmer` models with Type III tests by default. It gives no p-values for `glmer`
            jointtest_kwargs (dict): additional arguments to pass to `joint_tests()`, e.g. ``{"by": "g"}``; Satterthwaite degrees of freedom are used unless ``lmer.df`` or ``mode`` is given
            anova_kwargs (dict): additional arguments to pass to `anova()`

        Returns:
            DataFrame | GT: the ANOVA table, also stored in ``.result_anova`` and ``.result_jointtest``, or the formatted summary table if ``summary=True``
        """
        defaults = dict(self._emmeans_options)
        # mode is emmeans' other name for lmer.df, which wins if R gets both
        if "mode" in jointtest_kwargs:
            del defaults["lmer.df"]
        return super().jointtest(
            summary=summary,
            auto_ss_3=auto_ss_3,
            jointtest_kwargs={**defaults, **jointtest_kwargs},
            anova_kwargs=anova_kwargs,
        )

    @enable_logging
    @requires_fit
    def emmeans(
        self,
        marginal_var,
        by=None,
        p_adjust="auto",
        type="response",
        normalize=False,
        infer=None,
        weights="equal",
        **kwargs,
    ):
        """Estimate the mean of the outcome at each level of a factor, and optionally contrasts between those means, with `emmeans::emmeans() <https://rvlenth.github.io/emmeans/reference/emmeans.html>`_. Other factors are averaged over, as ``weights`` sets, and other continuous predictors are held at their plain means, whatever the weights. A numeric predictor with only two values, such as 0 and 1, is averaged over like a factor.

        A continuous predictor also gets a mean, not a slope: the estimated outcome at that predictor's mean (or at both of its values, if it has only two), or at the values given in ``at``. Use ``.emtrends()`` for slopes, or ``.explore()`` to ask for either with a formula, e.g. ``"x ~ group"``.

        Use the column name, ``x``, for a term such as ``center(x)`` or ``factor(x)``.

        Args:
            marginal_var (str | list): name of predictor(s) to compute means for
            by (str | list | None, optional): predictor(s) to compute separate means for
            p_adjust (str): p-value and confidence interval adjustment for multiple comparisons, passed to emmeans as ``adjust``. One of: auto, none, tukey, bonf, sidak, fdr, holm, dunnet, mvt (monte-carlo multi-variate T, aka exact tukey/dunnet). Default 'auto' uses emmeans' default for the request: no adjustment for means, Tukey for one set of pairwise comparisons, and each contrast method's own default otherwise
            type (str): compute means and contrasts on the 'response' or 'link' scale; Default 'response'
            normalize (bool): normalize numerical contrasts to generate orthogonal polynomial similar to R; preferable for contrasts across more than 2 factor levels; Default False
            infer (bool | list | None, optional): ``infer`` in `emmeans::summary.emmGrid() <https://rvlenth.github.io/emmeans/reference/summary.emmGrid.html>`_: whether to show intervals and tests (t or z statistics and p-values). ``True`` shows both, ``False`` neither, and a pair sets each, e.g. ``[False, True]`` for tests only. Default None shows intervals for means, and both for contrasts
            weights (str): how levels of the factors that are averaged over count. 'equal' counts every level the same; 'proportional' counts each by how common it is in the data; 'cells' by how common it is within each group, so differences in the groups' makeup become part of the comparison. A model's own ``weights`` count toward how common a level is. When ``at`` keeps only some levels, R counts only the rows at those levels. Default 'equal'. See the `Weights section of emmeans::emmeans() <https://rvlenth.github.io/emmeans/reference/emmeans.html#weights>`_ for other options
            **kwargs: passed to ``model.emmeans()``, e.g. ``contrasts`` (str | 'pairwise' | 'poly' | dict) to compare the levels of ``marginal_var``, or ``at`` (dict) predictor values to compute means at, as they are in the data: raw values of ``x`` for ``center(x)`` in the formula. For a factor made in the formula, e.g. ``factor(cyl)``, ``at`` keeps those rows of R's full grid, so R does not find factors that are nested within the kept levels, as it does for a declared factor; with nesting, the means can differ. Satterthwaite degrees of freedom are always used. R ignores a name in ``at`` that is not a predictor, and a misspelled argument, without an error.

        Returns:
            DataFrame: Table of means or contrasts; also stored in ``.effects``, replacing any earlier ``.emmeans()``, ``.emtrends()``, ``.explore()`` or ``.empredict()`` result
        """

        return super().emmeans(
            marginal_var,
            by,
            p_adjust=p_adjust,
            type=type,
            normalize=normalize,
            infer=infer,
            weights=weights,
            **self._emmeans_options,
            **kwargs,
        )

    @enable_logging
    @requires_fit
    def emtrends(
        self,
        var,
        by=None,
        p_adjust="auto",
        type="response",
        normalize=False,
        infer=None,
        weights="equal",
        **kwargs,
    ):
        """Estimate the slope of a continuous predictor, overall or at each level of a factor, and optionally contrasts between those slopes, with `emmeans::emtrends() <https://rvlenth.github.io/emmeans/reference/emtrends.html>`_. Use ``.emmeans()`` for means, or ``.explore()`` to ask for either with a formula, e.g. ``"x ~ group"``.

        Use the column name, ``x``, for a term such as ``center(x)`` or ``standardize(x)``; slopes are per raw unit of ``x``.

        Slopes are in the units of ``y`` by default, e.g. change in probability for a logistic model, or change in ``y`` when the formula has ``log(y)``. With ``type="link"`` they are on the scale the model was fit on, e.g. change in log-odds or in ``log(y)``. The two are the same for other models. R's own default is the link scale, and it ignores ``type``; pymer4 passes ``regrid="response"`` for you. To test slopes of an ``lmer`` with ``log(y)``, use ``type="link"``: in the units of ``y``, R gives each slope the lowest degrees of freedom among the predictions it is computed from, which can be far fewer.

        When the two scales differ, a slope in the units of ``y`` changes along the curve, so it describes one point: the mean of ``x``, or the value given in ``at``.

        Other factors are averaged over, as ``weights`` sets, and other continuous predictors are held at their plain means, whatever the weights.

        Args:
            var (str): name of the continuous predictor
            by (str | list | None, optional): predictor(s) to compute separate slopes for, which ``contrasts`` then compares: R's ``specs``, not its ``by``, unlike ``.emmeans()``, whose ``by`` keeps groups apart. Defaults to None, which gives one slope averaged over the levels of every factor. To compare slope differences across a second factor, use ``.explore()``, e.g. ``.explore("x ~ g + h[1 - 0]")`` for how each group's slope changes from ``h`` = 0 to 1
            p_adjust (str): p-value and confidence interval adjustment for multiple comparisons, passed to emmeans as ``adjust``. One of: auto, none, tukey, bonf, sidak, fdr, holm, dunnet, mvt (monte-carlo multi-variate T, aka exact tukey/dunnet). Default 'auto' uses emmeans' default for the request: no adjustment for slopes, Tukey for one set of pairwise comparisons, and each contrast method's own default otherwise
            type (str): 'response' for slopes in the units of ``y`` or 'link' for the scale the model was fit on; Default 'response'
            normalize (bool): normalize numerical contrasts to generate orthogonal polynomial similar to R; preferable for contrasts across more than 2 factor levels; Default False
            infer (bool | list | None, optional): ``infer`` in `emmeans::summary.emmGrid() <https://rvlenth.github.io/emmeans/reference/summary.emmGrid.html>`_: whether to show intervals and tests (t or z statistics and p-values). ``True`` shows both, ``False`` neither, and a pair sets each, e.g. ``[False, True]`` for tests only. Default None shows intervals for slopes, and both for contrasts
            weights (str): how levels of the factors that are averaged over count. 'equal' counts every level the same; 'proportional' counts each by how common it is in the data; 'cells' by how common it is within each group, so differences in the groups' makeup become part of the comparison. A model's own ``weights`` count toward how common a level is. When ``at`` keeps only some levels, R counts only the rows at those levels. Default 'equal'. See the `Weights section of emmeans::emmeans() <https://rvlenth.github.io/emmeans/reference/emmeans.html#weights>`_ for other options
            **kwargs: passed to ``model.emtrends()``, e.g. ``contrasts`` (str | 'pairwise' | 'poly' | dict) to compare slopes between the levels of ``by``, or ``at`` (dict) predictor values to compute slopes at, as they are in the data: raw values of ``x`` for ``center(x)`` in the formula; Satterthwaite degrees of freedom are always used. R ignores a name in ``at`` that is not a predictor, and a misspelled argument, without an error.

        Returns:
            DataFrame: Table of slopes or contrasts; also stored in ``.effects``, replacing any earlier ``.emmeans()``, ``.emtrends()``, ``.explore()`` or ``.empredict()`` result
        """

        return super().emtrends(
            var,
            by,
            p_adjust=p_adjust,
            type=type,
            normalize=normalize,
            infer=infer,
            weights=weights,
            **self._emmeans_options,
            **kwargs,
        )

    def predict(self, data: DataFrame, use_rfx=True, **kwargs):
        """Make predictions using new data.

        Args:
            data (DataFrame): Input data for predictions
            use_rfx (bool, optional): Whether to include random effects in predictions. Defaults to True. Equivalent to ``re.form = NULL`` in R if True, ``re.form = NA`` if False
            **kwargs: Additional arguments passed to predict function

        Returns:
            ndarray: Predicted values
        """
        re_form = NULL if use_rfx else NA_Real
        return super().predict(data, re_form=re_form, **kwargs)

    @requires_fit
    def simulate(self, nsim: int = 1, use_rfx=True, **kwargs):
        """Simulate values from the fitted model.

        Args:
            nsim (int, optional): Number of simulations to run. Defaults to 1
            use_rfx (bool, optional): Whether to include random effects in simulations. Defaults to True.
                Equivalent to ``re.form = NULL`` in R if True, ``re.form = NA`` if False
            **kwargs: Additional arguments passed to simulate function

        Returns:
            DataFrame: Simulated values with the same number of rows as the original data
                and columns equal to nsim
        """
        re_form = NULL if use_rfx else NA_Real
        return super().simulate(nsim, re_form=re_form, **kwargs)

    @requires_fit
    def plot_varying(self, which="offsets", **kwargs):
        """Caterpillar plot of each group's random effects (``plots.varying()`` of ``tidystats.random_effects()``): one panel per grouping factor and term, titled ``"group | term"`` and two to a row, levels sorted by estimate.

        Args:
            which (str, optional): ``"offsets"`` for each group's deviation from the fixed effects (``.varying_offsets``), with R's confidence intervals and a line at 0; ``"params"`` for each group's coefficients (``.varying_params``), with a line at the term's fixed effect, when the term is also a fixed effect. R gives no intervals for coefficients, so they are drawn as points. Defaults to "offsets"
            **kwargs: ``sns.FacetGrid`` arguments (``height``, ``aspect``, ...), point styles (``color``, ``marker``, ...), ``interval_kws`` and ``ref_kws``

        Returns:
            FacetGrid: the plot

        Raises:
            ValueError: if ``which`` is not ``"offsets"`` or ``"params"``
        """
        if which not in ("offsets", "params"):
            raise ValueError(f"which must be 'offsets' or 'params', not {which!r}")
        self._route_r_output()
        if which == "offsets":
            return plots.varying(random_effects(self), **kwargs)
        fixed = dict(zip(self.result_fit["term"], self.result_fit["estimate"]))
        table = random_effects(self, effects="ran_coefs")
        return plots.varying(table, null=fixed, **kwargs)
