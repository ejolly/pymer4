# `pymer4.models.lmer`

:::{admonition} Tutorial
:class: tip
Check out the [LMMs ](../../tutorials/03_lmms.ipynb) and [GLMMs tutorial](../../tutorials/04_glmms.ipynb) for usage examples
:::

## LMMs

**L**inear **M**ixed **M**odels fit using Restricted-Maximum-Likelihood-Estimation (REML) or Maximum-Likelihood-Estimation (MLE)
 
LMMs are also commonly known as linear-mixed-effects (LMEs), multi-level-models (MLMs), hierarchical-linear-models (HLMs), and are particularly useful in situations when observations are non-independent (e.g. repeated-measures designs, hierarchical data, panel-data, time-series, clustered data). To account for this LMMs include *random-effects* parameter estimates that capture cluster-level deviations around fixed effects parameter estimates (e.g. random-intercepts and/or slopes)

```python
from pymer4 import load_dataset
from pymer4.models import lmer, compare

sleep = load_dataset('sleep')

# Random intercept for each Subject
lmm_i = lmer('Reaction ~ Days + (1 | Subject)', data=sleep)

# Random intercept and slope for each Subject
lmm_s = lmer('Reaction ~ Days + (Days | Subject)', data=sleep)

# Compare models with different rfx
compare(lmm_s, lmm_i)

# Switch optimizers or tune their settings if a model fails to converge
lmm_nm = lmer(
    'Reaction ~ Days + (Days | Subject)',
    data=sleep,
    control={'optimizer': 'Nelder_Mead', 'optCtrl': {'FtolAbs': 1e-8}},
)

```

---

```{eval-rst}
.. autoclass:: pymer4.models.lmer.lmer
  :exclude-members: fit

```

## Estimation Methods 

Estimation methods comprise the most common method you will work with on a routine basis for estimating model parameters, omnibus-tests, marginal estimations & comparisons, predictions, and simulations. 

```{eval-rst}
.. autofunction:: pymer4.models.lmer.lmer.fit
.. autofunction:: pymer4.models.lmer.lmer.jointtest
.. autofunction:: pymer4.models.lmer.lmer.anova
.. autofunction:: pymer4.models.lmer.lmer.emmeans
.. autofunction:: pymer4.models.lmer.lmer.emtrends
.. autofunction:: pymer4.models.base.model.empredict
.. autofunction:: pymer4.models.base.model.explore
.. autofunction:: pymer4.models.lmer.lmer.predict
.. autofunction:: pymer4.models.lmer.lmer.simulate
.. autofunction:: pymer4.models.base.model.vif

```

## Summary Methods

Summary methods return nicely formatted outputs of the `.result_*` attributes of a fitted model

```{eval-rst}
.. autofunction:: pymer4.models.base.model.summary
.. autofunction:: pymer4.models.base.model.summary_jointtest
.. autofunction:: pymer4.models.base.model.summary_anova

```

## Plotting Methods

Plots of the tables R computed, drawn with seaborn; see the [plotting tutorial](../../tutorials/07_plotting.ipynb).

```{eval-rst}
.. autofunction:: pymer4.models.base.model.plot_fit
.. autofunction:: pymer4.models.base.model.plot_resid
.. autofunction:: pymer4.models.base.model.plot_explore
.. autofunction:: pymer4.models.lmer.lmer.plot_varying
.. autofunction:: pymer4.models.base.model.plot_vif
.. autofunction:: pymer4.models.base.model.plot_design
.. autofunction:: pymer4.models.base.model.plot_boots

```

## Factor & Contrast Methods

These methods are essential for working with *categorical predictors* (factors) and customizing specific linear hypotheses. To transform continuous predictors (e.g. mean-centering), use functions such as [`center()`](https://easystats.github.io/datawizard/reference/center.html) in the formula, as described for `lmer` above.

```{eval-rst}

.. autofunction:: pymer4.models.base.model.set_factors
.. autofunction:: pymer4.models.base.model.unset_factors
.. autofunction:: pymer4.models.base.model.show_factors
.. autofunction:: pymer4.models.base.model.set_contrasts
.. autofunction:: pymer4.models.base.model.show_contrasts

```

## Auxiliary Methods

Helper methods for more advanced functionality and debugging

```{eval-rst}

.. autofunction:: pymer4.models.base.model.report
.. autofunction:: pymer4.models.base.model.show_logs
.. autofunction:: pymer4.models.base.model.clear_logs

```
