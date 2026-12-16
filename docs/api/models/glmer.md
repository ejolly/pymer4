# `pymer4.models.glmer`

:::{admonition} Tutorial
:class: tip
Check out the [LMMs](../../tutorials/03_lmms.ipynb) and [GLMMs tutorial](../../tutorials/04_glmms.ipynb) for usage examples
:::

## GLMMs

**G**eneralized **L**inear **M**ixed **M**odels fit using Maximum-Likelihood-Estimation (MLE) 
 
GLMMs generalize LMMs like GLMs generalize LMs. They are well suited for non-independent data and non-gaussian outcome variables such as binary outcomes or counts. This includes models like mixed-effects logistic-regression and multi-level poisson models. 

Like LMMs they are particularly useful in situations when observations are non-independent (e.g. repeated-measures designs, hierarchical data, panel-data, time-series, clustered data). To account for this GLMMs estimate additional *random-effects* estimates that reflect how a cluster of observations deviates from fixed effects estimates (e.g. random-intercepts and/or random-slopes)

For models like mixed logistic-regression, `.summary(exponentiate=True)` shows fixed-effect estimates on the odds scale, which are often easier to interpret. The model's tables, random effects included, stay on the link scale. The `'.fitted'` column in `model.data` is R's `augment()` value on the *link* scale, i.e. log-odds for mixed logistic-regression. `model.predict()` defaults to `type_predict = 'response'`, so its predictions are on the *response* scale, i.e. probabilities for mixed logistic-regression.

Models are estimated with [`lme4::glmer()`](https://www.rdocumentation.org/packages/lme4/topics/glmer), which approximates the likelihood using the Laplace approximation by default. For models with a single random intercept you can use adaptive Gauss-Hermite quadrature instead by passing `nAGQ` when creating the model, e.g. `glmer(..., nAGQ=10)`.

Fixed-effects confidence intervals use Wald intervals by default. Use `.fit(conf_method=...)` to choose a different method, such as `'profile'` for profile-likelihood intervals or `'boot'` for a parametric bootstrap via [`lme4::bootMer()`](https://www.rdocumentation.org/packages/lme4/topics/bootMer). See `fit()` below for all options.

```python
from pymer4 import load_dataset
from pymer4.models import glmer

titanic = load_dataset('titanic')

# Logistic regression accounting for repeated observations within pclass
# by estimating a random intercept per level of pclass
log_reg = glmer('survived ~ fare + (1|pclass)', family='binomial', data=titanic)

log_reg.fit()

# See fixed-effect estimates on odds scale
log_reg.summary(exponentiate=True)

# Profile-likelihood confidence intervals
log_reg.fit(conf_method='profile')

# Gauss-Hermite quadrature with 10 points instead of the Laplace approximation
log_reg_agq = glmer('survived ~ fare + (1|pclass)', family='binomial', data=titanic, nAGQ=10)
log_reg_agq.fit()
```

---

```{eval-rst}
.. autoclass:: pymer4.models.glmer.glmer
  :exclude-members: fit, summary

```

## Estimation Methods 

Estimation methods comprise the most common method you will work with on a routine basis for estimating model parameters, omnibus-tests, marginal estimations & comparisons, predictions, and simulations. 

```{eval-rst}
.. autofunction:: pymer4.models.glmer.glmer.fit
.. autofunction:: pymer4.models.lmer.lmer.jointtest
.. autofunction:: pymer4.models.lmer.lmer.anova
.. autofunction:: pymer4.models.lmer.lmer.emmeans
.. autofunction:: pymer4.models.lmer.lmer.emtrends
.. autofunction:: pymer4.models.base.model.empredict
.. autofunction:: pymer4.models.base.model.explore
.. autofunction:: pymer4.models.glmer.glmer.predict
.. autofunction:: pymer4.models.lmer.lmer.simulate
.. autofunction:: pymer4.models.base.model.vif

```

## Summary Methods

Summary methods return nicely formatted outputs of the `.result_*` attributes of a fitted model

```{eval-rst}
.. autofunction:: pymer4.models.glmer.glmer.summary
.. autofunction:: pymer4.models.base.model.summary_jointtest
.. autofunction:: pymer4.models.base.model.summary_anova

```

## Plotting Methods

Plots of the tables R computed, drawn with seaborn; see the [plotting tutorial](../../tutorials/07_plotting.ipynb).

```{eval-rst}
.. autofunction:: pymer4.models.glmer.glmer.plot_fit
.. autofunction:: pymer4.models.base.model.plot_resid
.. autofunction:: pymer4.models.base.model.plot_explore
.. autofunction:: pymer4.models.lmer.lmer.plot_varying
.. autofunction:: pymer4.models.base.model.plot_vif
.. autofunction:: pymer4.models.base.model.plot_design
.. autofunction:: pymer4.models.base.model.plot_boots

```

## Factor & Contrast Methods

These methods are essential for working with *categorical predictors* (factors) and customizing specific linear hypotheses. To transform continuous predictors (e.g. mean-centering), use functions such as [`center()`](https://easystats.github.io/datawizard/reference/center.html) in the formula, as described for `glmer` above.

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
