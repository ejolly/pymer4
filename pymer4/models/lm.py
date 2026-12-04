from .base import model
from ..tidystats.stats import lm as lm_
from ..tidystats.tables import summary_lm_table
from ..tidystats.stats import boot_lm, dropped_rows
import numpy as np
from polars import col


class lm(model):
    """Linear model for Ordinary Least Squares (OLS) regression.

    This class implements a linear regression model using OLS estimation. It inherits from the base model
    class and provides additional functionality specific to linear regression, including bootstrapping
    confidence intervals and summary statistics.

    Args:
        formula (str): R-style formula specifying the model.
        data (DataFrame): Input data for the model.
        **kwargs: passed to ``model`` (e.g. ``weights``) and then to ``lm()`` in R.

    """

    def __init__(self, formula, data, **kwargs):
        """Initialize the linear model.

        Args:
            formula (str): R-style formula specifying the model.
            data (DataFrame): Input data for the model.
            **kwargs: passed to ``model`` (e.g. ``weights``) and then to ``lm()`` in R.

        Attributes:
            conf_method (str, optional): Method used for confidence interval calculation.
            boot_type (str, optional): Type of bootstrap method used when conf_method is "boot".
            nboot (int, optional): Number of bootstrap samples.
            conf_level (float, optional): Confidence level for intervals.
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
        exponentiate=False,
    ):
        """Bootstrap confidence intervals of the coefficients by resampling the rows used in the fit, with ``pymer4.tidystats.stats.boot_lm()``.

        Args:
            nboot (int): Number of bootstrap samples
            save_boots (bool): Whether to save bootstrap samples to ``.result_boots``
            parallel (str, optional): Parallelization for bootstrapping: "no", "multicore", or "snow". Defaults to "multicore"
            ncpus (int, optional): Number of cores to use for parallelization. Defaults to 4
            conf_type (str, optional): Interval type: ``"perc"``, ``"basic"``, ``"norm"``, or ``"bca"``. Defaults to "perc"
            exponentiate (bool, optional): Whether to exponentiate the intervals, which are computed on the link scale, to match exponentiated estimates. Defaults to False
        """
        # The rows R fitted, without columns that fit() added to .data
        used_rows = np.setdiff1d(
            np.arange(self.data.height), dropped_rows(self.r_model)
        )
        cis, boots = boot_lm(
            self.r_model,
            self.data.select(self._data_cols)[used_rows],
            nboot=nboot,
            parallel=parallel,
            ncpus=ncpus,
            conf_type=conf_type,
        )
        if exponentiate:
            cis = cis.with_columns(col("conf_low", "conf_high").exp())
        # model_parameters() leaves out aliased coefficients, so match by term
        cis = self.result_fit.select("term").join(
            cis, on="term", how="left", maintain_order="left"
        )
        self.result_fit = self.result_fit.with_columns(
            conf_low=cis["conf_low"], conf_high=cis["conf_high"]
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
        **kwargs,
    ):
        """Fit a model using ``lm()`` in R.

        Args:
            summary (bool, optional): Whether to return the model summary. Defaults to False.
            conf_method (str, optional): Method for confidence interval calculation. Defaults to "wald". Alternatively, ``"boot"`` for bootstrap CIs.
            nboot (int, optional): Number of bootstrap samples. Defaults to 1000.
            save_boots (bool, optional): Whether to save bootstrap samples. Defaults to True.
            parallel (str, optional): Parallelization for bootstrapping: "no", "multicore", or "snow". Defaults to "multicore"
            ncpus (int, optional): Number of cores to use for parallelization. Defaults to 4
            conf_type (str, optional): Bootstrap interval type from `boot::boot.ci() <https://www.rdocumentation.org/packages/boot/topics/boot.ci>`_: ``"perc"``, ``"basic"``, ``"norm"``, or ``"bca"``. Defaults to "perc"
            **kwargs: Additional arguments to ``easystats::model_parameters()``

        Returns:
            ``GT``, optional: Model summary if ``summary=True``, otherwise ``None``.
        """
        super().fit(
            conf_method=conf_method,
            nboot=nboot,
            save_boots=save_boots,
            **kwargs,
        )
        if conf_method == "boot":
            self._bootstrap(
                nboot,
                save_boots,
                parallel=parallel,
                ncpus=ncpus,
                conf_type=conf_type,
                exponentiate=self._fit_kwargs["exponentiate"],
            )
        if summary:
            return self.summary()
