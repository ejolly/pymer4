from .base import enable_logging, requires_fit, model
from ..tidystats.broom import random_effects, tidy
from .. import plots
from ..tidystats.lmerTest import lmer as lmer_
from ..tidystats.lme4 import ranef, bootMer, lmer_control, glmer_control, is_reml
from ..tidystats.multimodel import coef
from ..tidystats.stats import sigma
from ..tidystats.base import set_seed
from ..tidystats.easystats import get_param_names, is_converged
from ..tidystats.tables import FAMILIES_WITHOUT_DISPERSION, summary_lmm_table
from polars import DataFrame, Float64, col, concat, lit
from rpy2.rinterface_lib.embedded import RRuntimeError
from rpy2.robjects import NULL, NA_Real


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

    # broom.mixed's intervals, plus "boot", which pymer4 implements with lme4::bootMer()
    _conf_methods = ("satterthwaite", "profile", "wald", "boot")

    # Dotted names: these travel through R's ``...``, where rpy2 does not translate ``_``
    _emmeans_options = {"lmer.df": "satterthwaite", "lmerTest.limit": float("inf")}

    def __init__(self, formula, data, **kwargs):
        """Initialize the linear mixed effects model.

        Args:
            formula (str): R-style formula specifying the model, including random effects
            data (DataFrame): Input data for the model; column names may not start with '.', which marks the columns ``fit()`` adds from R
            **kwargs: passed to ``lme4::lmer()``, e.g. ``REML=False`` or ``control``

        Raises:
            ValueError: if ``family`` or ``link`` is given; use ``glmer``
        """
        # glmer extends lmer and passes its family and link through here
        if type(self) is lmer and ("family" in kwargs or "link" in kwargs):
            raise ValueError(
                "family= and link= are not arguments for lmer, which fits a gaussian "
                "model with the identity link; use glmer, e.g. glmer(formula, data, family='binomial')"
            )
        super().__init__(formula, data, **kwargs)
        self._r_func = lmer_
        self._summary_func = summary_lmm_table
        self._varying_params = None
        self._ranef = None
        self._ranef_var = None
        self._convergence_status = None

    def __repr__(self):
        """Return a string representation of the model.

        Returns:
            str: class name, fitted status, formula and ``REML``
        """
        return "{}(fitted={}, formula={}, REML={})".format(
            self.__class__.__module__, self.fitted, self.formula, self.REML
        )

    @property
    def REML(self):
        """Whether the model is fit by REML; read-only. Before ``.fit()``, the ``REML`` argument the model was created with (True unless ``REML=False``); after it, what `lme4::isREML() <https://www.rdocumentation.org/packages/lme4/topics/isREML>`_ reports for the fitted model"""
        if self.fitted:
            return is_reml(self.r_model)
        return self._init_kwargs.get("REML", True)

    def _clear_results(self):
        """Clear the results of the last fit, as ``model._clear_results()`` does, and also the random effects, their variances and the convergence message"""
        super()._clear_results()
        self._varying_params = None
        self._ranef = None
        self._ranef_var = None
        self._convergence_status = None

    @property
    def varying_params(self):
        """Each group's coefficients, fixed plus random effects, from R's `coef() <https://www.rdocumentation.org/packages/lme4/topics/merMod-class>`_; a dict keyed by grouping factor when there are several; ``None`` until ``.fit()``"""
        return self._varying_params

    @property
    def ranef(self):
        """Alias for ``.varying_offsets``"""
        return self._ranef

    @property
    def ranef_var(self):
        """Alias for ``.varying_spread_corr``"""
        return self._ranef_var

    @property
    def convergence_status(self):
        """Whether the last ``.fit()`` converged, with the gradient R checked, from `insight::is_converged() <https://easystats.github.io/insight/reference/is_converged.html>`_, e.g. ``"Convergence status: TRUE (gradient: 0.000123)"``; ``None`` until ``.fit()``"""
        return self._convergence_status

    @property
    def fixef(self):
        """The fixed effects, as R's `lme4::fixef() <https://www.rdocumentation.org/packages/lme4/topics/fixef>`_ returns them; alias for ``.params``. Each group's coefficients are ``.varying_params``"""
        return self.params

    @property
    def varying_offsets(self):
        """Each group's random effects: deviations from the fixed effects, from ``lme4::ranef()``; a dict keyed by grouping factor when there are several; ``None`` until ``.fit()``"""
        return self.ranef

    @property
    def varying_spread_corr(self):
        """Random-effect standard deviations and correlations, and the residual standard deviation, from ``broom.mixed::tidy()``. Interval columns appear only when R gives intervals, after ``.fit(conf_method="boot")`` or ``.fit(conf_method="profile", profile_varying=True)``; ``None`` until ``.fit()``"""
        return self.ranef_var

    def _initialize(self):
        """Build the R control object from a dict of options, then set up the R model.

        lme4 accepts a plain list of control options for ``lmer()`` but not ``glmer()``, so build it with ``lmerControl()`` or ``glmerControl()`` for both.
        """
        # Raise for models saved before 0.10.0, some of which have no _init_kwargs
        self._check_version()
        control = self._init_kwargs.get("control")
        if isinstance(control, dict):
            make_control = lmer_control if self.family is None else glmer_control
            self._init_kwargs["control"] = make_control(**control)
        super()._initialize()

    def _handle_rfx(self):
        """Set ``.ranef_var`` (``_random_effect_spreads()``), ``.ranef`` from ``lme4::ranef()`` and ``.varying_params`` from ``coef()``; with several grouping factors the last two are dicts keyed by grouping factor."""
        self._ranef_var = self._random_effect_spreads()
        self._ranef = ranef(self.r_model)
        self._varying_params = coef(self.r_model)

        # Ensure multiple rfx are returned as a dict
        if isinstance(self.varying_params, list):
            _, random_names = get_param_names(self.r_model)
            self._varying_params = dict(zip(random_names.keys(), self.varying_params))
            self._ranef = dict(zip(random_names.keys(), self.ranef))

    def _random_effect_spreads(self):
        """Random-effect standard deviations and correlations, and the residual standard deviation, from ``broom.mixed::tidy(effects = "ran_pars")``, with R's intervals where it gives them.

        Returns:
            DataFrame: one row per parameter, columns ``group``, ``term``, ``estimate``, and ``conf_low`` and ``conf_high`` unless R left them all empty
        """
        # GLMMs that estimate a dispersion parameter (e.g. Gamma) need special
        # handling: lme4 >= 2.0 leaves their residual SD out of VarCorr(), which makes
        # broom.mixed <= 0.2.9.7 drop it, and error or duplicate rows when
        # conf_int=True. These models have no random-effect CIs to report anyway
        # (Wald gives NA and lme4 can't profile them), so skip CIs and add the
        # residual SD from sigma() if it's missing.
        has_dispersion = self.family not in (None, *FAMILIES_WITHOUT_DISPERSION)
        has_cis = not has_dispersion
        # broom.mixed's default, Wald, has no intervals for these parameters;
        # profile_varying=True asks for lme4's profile intervals
        method = {}
        if (
            self._fit_kwargs["conf_method"] == "profile"
            and self._fit_kwargs["profile_varying"]
        ):
            method = {"conf_method": "profile"}
        n_messages = len(self.r_console)
        try:
            spreads = tidy(
                self.r_model,
                effects="ran_pars",
                conf_int=has_cis,
                conf_level=self._fit_kwargs["conf_level"],
                **method,
            )
        except RRuntimeError:
            # broom.mixed fails on CIs for structures such as diag(x | g), which have
            # fewer parameters than rows in its table
            has_cis = False
            n_with_error = len(self.r_console)
            spreads = tidy(self.r_model, effects="ran_pars")
            self.r_console[n_messages:n_with_error] = [
                "pymer4: broom.mixed cannot calculate confidence intervals for these "
                "random effects; .fit(conf_method='boot') gives them\n"
            ]
        spreads = spreads.drop("effect", strict=False)
        if not has_cis:
            spreads = spreads.with_columns(
                conf_low=lit(None, Float64), conf_high=lit(None, Float64)
            )
        if has_dispersion and "Residual" not in spreads["group"].to_list():
            residual = DataFrame(
                {
                    "group": ["Residual"],
                    "term": ["sd__Observation"],
                    "estimate": [sigma(self.r_model)],
                    "conf_low": [None],
                    "conf_high": [None],
                },
                schema=spreads.schema,
            )
            spreads = concat([spreads, residual])
        # Leave out interval columns R left empty, as after a default fit
        intervals = ["conf_low", "conf_high"]
        if all(spreads[name].is_null().all() for name in intervals):
            spreads = spreads.drop(intervals)
        return spreads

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
        self._result_boots_summary = cis

        # Fixed effects: match bootstrap rows to .result_fit by term
        fixed_names = self.result_fit["term"].to_list()
        fixed_cis = self.result_fit.select("term").join(
            cis, on="term", how="left", maintain_order="left"
        )
        self._result_fit = self.result_fit.with_columns(
            conf_low=fixed_cis["conf_low"], conf_high=fixed_cis["conf_high"]
        )

        # Random effects: bootMer() names them "term___group", e.g.
        # "sd__(Intercept)___Subject"; match them to .ranef_var by both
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
        self._ranef_var = self.ranef_var.drop(
            "conf_low", "conf_high", strict=False
        ).join(ranef_cis, on=["term", "group"], maintain_order="left")

        if save_boots:
            self._result_boots = boots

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
        profile_varying=False,
        verbose=True,
        **kwargs,
    ):
        """Fit a linear mixed effects model with R's `lmerTest::lmer() <https://www.rdocumentation.org/packages/lmerTest/topics/lmer>`_, which fits it with ``lme4::lmer()`` and gives Satterthwaite degrees of freedom and p-values.

        Args:
            summary (bool, optional): Whether to return the model summary. Defaults to False
            conf_method (str, optional): Method for confidence intervals and degrees of freedom of fixed effects. Defaults to ``"satterthwaite"``. One of:

                - ``"satterthwaite"``: Satterthwaite t intervals (``lmerTest``), from `broom.mixed::tidy(conf.int = TRUE) <https://www.rdocumentation.org/packages/broom.mixed/topics/lme4_tidiers>`_
                - ``"wald"``: lme4's Wald intervals from the normal distribution (`confint.merMod(method = "Wald") <https://www.rdocumentation.org/packages/lme4/topics/confint.merMod>`_)
                - ``"profile"``: lme4's profile-likelihood intervals (``confint.merMod(method = "profile")``); ``profile_varying=True`` adds them for the random-effect standard deviations and correlations
                - ``"boot"``: bootstrapped intervals using `lme4::bootMer() <https://www.rdocumentation.org/packages/lme4/topics/bootMer>`_, which performs a *parametric* bootstrap by default

                Degrees of freedom and p-values are always Satterthwaite.
            nboot (int, optional): Number of bootstrap samples when ``conf_method="boot"``. Defaults to 1000
            save_boots (bool, optional): Whether to save bootstrap samples to ``.result_boots``. Defaults to True
            parallel (str, optional): Parallelization for bootstrapping. Defaults to "multicore"
            ncpus (int, optional): Number of cores to use for parallelization. Defaults to 4
            conf_type (str, optional): How to calculate bootstrapped confidence intervals from the bootstrap distribution: ``"perc"``, ``"norm"``, or ``"basic"``. Defaults to "perc"
            conf_level (float, optional): confidence level of the intervals, Satterthwaite, Wald, profile and bootstrap alike. Random-effect standard deviations and correlations get intervals from the bootstrap, and from the profile with ``profile_varying=True``. Defaults to 0.95
            bootMer_kwargs (dict, optional): Additional arguments passed to ``lme4::bootMer()``, e.g. ``{"type": "semiparametric", "use_u": True}`` for a semiparametric bootstrap that resamples residuals. Defaults to None
            seed (int, optional): seed for R's random number generator (``set.seed()``) before bootstrapping, for reproducible intervals. Defaults to None
            profile_varying (bool, optional): with ``conf_method="profile"``, whether to also profile the random-effect standard deviations and correlations, which gives ``.ranef_var`` and the summary table their intervals and takes much longer than the fixed effects alone. Defaults to False
            verbose (bool, optional): whether to print R's messages and warnings from fitting. Defaults to True

        Returns:
            lmer | GT: the fitted model itself, so calls can be chained, or the summary table if ``summary=True``

        Raises:
            TypeError: if ``control`` or another unknown argument is passed; set ``control`` when creating the model
            ValueError: if ``conf_method`` is not supported for this model type, if ``profile_varying=True`` is given without ``conf_method="profile"``, or if a call in the formula discards levels or contrasts set with ``.set_factors()`` or ``.set_contrasts()``
        """

        if "control" in kwargs:
            raise TypeError(
                f"Set control options when creating the model, e.g. {type(self).__name__}(formula, data, control={{'optimizer': 'bobyqa'}}), not in .fit()"
            )
        if kwargs:
            raise TypeError(
                f"fit() got an unexpected keyword argument {next(iter(kwargs))!r}"
            )

        if conf_method not in self._conf_methods:
            raise ValueError(
                f"conf_method must be one of {self._conf_methods} for {type(self).__name__} models, not {conf_method!r}"
            )

        if profile_varying and conf_method != "profile":
            raise ValueError(
                f'profile_varying=True needs conf_method="profile", not {conf_method!r}'
            )

        # Fixed effects from broom.mixed. With "boot" they get broom.mixed's
        # default intervals (Satterthwaite for lmer, Wald for glmer), which the
        # bootstrap below replaces
        super().fit(
            conf_method=conf_method,
            nboot=nboot,
            save_boots=save_boots,
            conf_level=conf_level,
            verbose=verbose,
        )
        self._fitted = False  # until the steps below finish

        bootMer_kwargs = bootMer_kwargs or {}
        self._fit_kwargs["boot_type"] = bootMer_kwargs.get("type", "parametric")
        self._fit_kwargs["profile_varying"] = profile_varying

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
        self._convergence_status = message
        if not did_converge:
            self.r_console.append(message)

        self._fitted = True
        if summary:
            return self.summary()
        return self

    @requires_fit
    @enable_logging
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
            **kwargs: passed to ``predict.merMod()``, e.g. ``re_form``, ``se_fit=True``, or ``allow_new_levels=True`` to predict groups not in the data the model was fit to from the fixed effects alone

        Returns:
            ndarray | DataFrame: predicted values; with ``se_fit=True``, a table of R's ``as.data.frame()`` of the result, with columns ``fit`` and ``se_fit``

        Raises:
            ValueError: if the model is not fitted
            RRuntimeError: R's error for a group not in the data the model was fit to, with ``use_rfx=True`` and without ``allow_new_levels=True``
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

        Raises:
            ValueError: if the model is not fitted
        """
        kwargs.setdefault("re_form", NULL if use_rfx else NA_Real)
        return super().simulate(nsim, **kwargs)

    @requires_fit
    def plot_varying(
        self,
        which="offsets",
        scatter_kws=None,
        interval_kws=None,
        ref_kws=None,
        **kwargs,
    ):
        """Caterpillar plot of each group's random effects (``plots.varying()`` of ``tidystats.random_effects()``): one panel per grouping factor and term, titled ``"group | term"`` and two to a row, levels sorted by estimate.

        Args:
            which (str, optional): ``"offsets"`` for each group's deviation from the fixed effects (``.varying_offsets``), with R's confidence intervals and a line at 0; ``"params"`` for each group's coefficients (``.varying_params``), with a line at the term's fixed effect, when the term is also a fixed effect. R gives no intervals for coefficients, so they are drawn as points. Defaults to "offsets"
            scatter_kws (dict, optional): style of the points (`ax.scatter() <https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.scatter.html>`_: ``color``, ``marker``, ``s``, ...); a ``color`` here also colours the intervals
            interval_kws (dict, optional): style of the intervals (``ax.hlines``)
            ref_kws (dict, optional): style of the reference lines
            **kwargs: ``sns.FacetGrid`` arguments (``height``, ``aspect``, ...)

        Returns:
            FacetGrid: the plot

        Raises:
            ValueError: if ``which`` is not ``"offsets"`` or ``"params"``, or if the model is not fitted
            TypeError: if a keyword argument is not one ``sns.FacetGrid`` takes, e.g. ``color=``, which goes in ``scatter_kws``; also for ``data`` and ``hue_kws``, and ``col`` and ``col_order``, which are set to one panel per group and term
        """
        styles = {
            "scatter_kws": scatter_kws,
            "interval_kws": interval_kws,
            "ref_kws": ref_kws,
        }
        if which not in ("offsets", "params"):
            raise ValueError(f"which must be 'offsets' or 'params', not {which!r}")
        self._route_r_output()
        if which == "offsets":
            return plots.varying(random_effects(self), **styles, **kwargs)
        fixed = dict(zip(self.result_fit["term"], self.result_fit["estimate"]))
        table = random_effects(self, effects="ran_coefs")
        return plots.varying(table, null=fixed, **styles, **kwargs)
