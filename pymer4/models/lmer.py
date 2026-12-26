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
    """Linear mixed model, fit with `lme4::lmer() <https://www.rdocumentation.org/packages/lme4/topics/lmer>`_ and tested with ``lmerTest``'s Satterthwaite degrees of freedom.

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

    def _clear_results(self):
        """Clear the results of the last fit, as ``model._clear_results()`` does, and also the random effects, their variances and the convergence message"""
        super()._clear_results()
        self.varying_params = None
        self.ranef = None
        self.ranef_var = None
        self.convergence_status = None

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
            self.ranef_var = tidy(
                self.r_model,
                effects="ran_pars",
                conf_int=has_cis,
                conf_level=self._fit_kwargs["conf_level"],
            )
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
        conf_type="perc",
        parallel="multicore",
        ncpus=4,
        conf_level=0.95,
        **kwargs,
    ):
        """Bootstrap the fixed effects and the random-effect standard deviations and correlations with ``tidystats.bootMer()`` (`lme4::bootMer() <https://www.rdocumentation.org/packages/lme4/topics/bootMer>`_, summarized with `broom::tidy() <https://broom.tidymodels.org/reference/tidy.boot.html>`_), and replace the intervals in ``.result_fit`` and ``.ranef_var`` with the bootstrap intervals.

        Args:
            nboot (int): Number of bootstrap samples
            save_boots (bool): Whether to save bootstrap samples to ``.result_boots``
            conf_type (str, optional): Interval type: ``"perc"``, ``"norm"``, or ``"basic"``. Defaults to "perc"
            parallel (str, optional): Parallelization method. Defaults to "multicore"
            ncpus (int, optional): Number of CPUs to use. Defaults to 4
            conf_level (float, optional): Confidence level for intervals. Defaults to 0.95
            **kwargs: passed to ``lme4::bootMer()``, e.g. ``type`` or ``use_u``
        """
        cis, boots = bootMer(
            self.r_model,
            nboot=nboot,
            conf_level=conf_level,
            conf_type=conf_type,
            parallel=parallel,
            ncpus=ncpus,
            save_boots=save_boots,
            **kwargs,
        )
        self.result_boots_summary = cis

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
        conf_level=0.95,
        bootMer_kwargs=None,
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
            conf_type (str, optional): How to calculate bootstrapped confidence intervals from the bootstrap distribution: ``"perc"``, ``"norm"``, or ``"basic"``. Defaults to "perc"
            conf_level (float, optional): confidence level of the intervals, Satterthwaite, Wald, profile and bootstrap alike. Random-effect standard deviations and correlations get intervals only from the bootstrap. Defaults to 0.95
            bootMer_kwargs (dict, optional): Additional arguments passed to ``lme4::bootMer()``, e.g. ``{"type": "semiparametric", "use_u": True}`` for a semiparametric bootstrap that resamples residuals. Defaults to None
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
            conf_level=conf_level,
            verbose=verbose,
        )
        self.fitted = False  # until the steps below finish

        # Store the conf_method in the fit_kwargs since we overwrite it in the super call
        self._fit_kwargs["conf_method"] = conf_method
        self._fit_kwargs["nboot"] = nboot
        bootMer_kwargs = bootMer_kwargs or {}
        self._fit_kwargs["boot_type"] = bootMer_kwargs.get("type", "parametric")

        # Get random effects
        self._handle_rfx()

        if conf_method == "boot":
            if seed is not None:
                set_seed(seed)
            self._bootstrap(
                nboot=nboot,
                save_boots=save_boots,
                conf_type=conf_type,
                parallel=parallel,
                ncpus=ncpus,
                conf_level=conf_level,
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
    @requires_fit
    def jointtest(
        self,
        summary=False,
        auto_ss_3=True,
        jointtest_kwargs=None,
        anova_kwargs=None,
    ):
        """ANOVA table of the model's terms: Type III tests from `emmeans::joint_tests() <https://rvlenth.github.io/emmeans/reference/joint_tests.html>`_ with ``auto_ss_3=True``, or R's `stats::anova() <https://www.rdocumentation.org/packages/stats/topics/anova>`_ with ``auto_ss_3=False``.

        Args:
            summary (bool): whether to return the ANOVA summary. Defaults to False
            auto_ss_3 (bool): whether to test each term with ``joint_tests()``, which gives Type III tests whatever contrasts the factors have. When False, R's ``anova()`` tests the terms with the contrasts set with ``set_contrasts()`` (``"contr.treatment"`` by default): those of ``lmer`` models with Type III tests, and those of ``glmer`` models in the order they are written (Type I), without p-values. Defaults to True
            jointtest_kwargs (dict, optional): additional arguments to pass to ``joint_tests()``, e.g. ``{"by": "g"}``; Satterthwaite degrees of freedom are used unless ``lmer.df`` or ``mode`` is given. Defaults to None
            anova_kwargs (dict, optional): additional arguments to pass to ``anova()``. Defaults to None
            verbose (bool, optional): whether to print R's messages and warnings. Defaults to True

        Returns:
            DataFrame | GT: the ANOVA table, also stored in ``.result_anova`` and ``.result_jointtest``, or the formatted summary table if ``summary=True``

        Raises:
            ValueError: if the model is not fitted, or its factors or contrasts changed since the last ``.fit()``
        """
        return super().jointtest(
            summary=summary,
            auto_ss_3=auto_ss_3,
            jointtest_kwargs=self._with_emmeans_options(jointtest_kwargs or {}),
            anova_kwargs=anova_kwargs,
        )

    def predict(self, data: DataFrame, use_rfx=True, **kwargs):
        """Make predictions using new data with `lme4::predict.merMod() <https://www.rdocumentation.org/packages/lme4/topics/predict.merMod>`_.

        Args:
            data (DataFrame): Input data for predictions
            use_rfx (bool, optional): Whether to include random effects in predictions. Defaults to True. Equivalent to ``re.form = NULL`` in R if True, ``re.form = NA`` if False; a ``re_form`` passed in ``kwargs`` is used instead
            **kwargs: passed to ``predict.merMod()``, e.g. ``re_form`` or ``se_fit=True``

        Returns:
            ndarray | DataFrame: predicted values; with ``se_fit=True``, a table of R's ``as.data.frame()`` of the result, with columns ``fit`` and ``se_fit``
        """
        kwargs.setdefault("re_form", NULL if use_rfx else NA_Real)
        return super().predict(data, **kwargs)

    @requires_fit
    def simulate(self, nsim: int = 1, use_rfx=False, **kwargs):
        """Simulate values of the response with `lme4::simulate.merMod() <https://www.rdocumentation.org/packages/lme4/topics/simulate.merMod>`_.

        Args:
            nsim (int, optional): Number of simulations to run. Defaults to 1
            use_rfx (bool, optional): Whether to keep the fitted random effects (``re.form = NULL`` in R) instead of drawing new ones for each simulation (``re.form = NA``). Defaults to False, R's default; a ``re_form`` passed in ``kwargs`` is used instead
            **kwargs: passed to ``simulate.merMod()``, e.g. ``seed``, ``newdata`` or ``re_form``

        Returns:
            DataFrame: one column per simulation and one row per row R fitted, or per row of ``newdata``
        """
        kwargs.setdefault("re_form", NULL if use_rfx else NA_Real)
        return super().simulate(nsim, **kwargs)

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
