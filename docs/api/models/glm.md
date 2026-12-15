# `pymer4.models.glm`

:::{admonition} Tutorial
:class: tip
Check out the [linear regression](../../tutorials/01_lm.ipynb) and [GLMs tutorial](../../tutorials/04_glmms.ipynb) for usage examples
:::

## GLM

**G**eneralized **L**inear **M**odels fit using Maximum-Likelihood-Estimation (MLE)

GLMs are useful for estimating models with non-gaussian outcome variables. These include models like logistic regression for binary data and poisson regression for count data that are controlled using the `family` and `link` arguments when initializing a model along with a formula and data. 

For models like logistic regression, `.summary(exponentiate=True)` shows estimates on the odds scale, which are often easier to interpret. The model's tables stay on the link scale. The `'.fitted'` column in `model.data` is R's `augment()` value on the *link* scale, i.e. log-odds for logistic regression. `model.predict()` defaults to `type_predict = 'response'`, so its predictions are on the *response* scale, i.e. probabilities for logistic regression.

```python
from pymer4 import load_dataset
from pymer4.models import glm

titanic = load_dataset('titanic')

# Logistic regression with logit link
log_reg = glm('survived ~ fare', family='binomial', data=titanic)

log_reg.fit()

# See parameter estimates on odds scale
log_reg.summary(exponentiate=True)

# Logistic regression with probit link
probit_reg = glm('survived ~ fare', family='binomial', link='probit', data=titanic)

# Now estimates on the link scale
# which is z-score of p(survived)
probit_reg.fit()

```

---

```{eval-rst}
.. autoclass:: pymer4.models.glm.glm
  :exclude-members: fit

```

## Estimation Methods

Estimation methods comprise the most common method you will work with on a routine basis for estimating model parameters, omnibus-tests, marginal estimations & comparisons, predictions, and simulations. 

```{eval-rst}
.. autofunction:: pymer4.models.glm.glm.fit
.. autofunction:: pymer4.models.base.model.jointtest
.. autofunction:: pymer4.models.base.model.anova
.. autofunction:: pymer4.models.base.model.emmeans
.. autofunction:: pymer4.models.base.model.emtrends
.. autofunction:: pymer4.models.base.model.empredict
.. autofunction:: pymer4.models.base.model.explore
.. autofunction:: pymer4.models.glm.glm.predict
.. autofunction:: pymer4.models.base.model.simulate
.. autofunction:: pymer4.models.base.model.vif

```

## Summary Methods

Summary methods return nicely formatted outputs of the `.result_*` attributes of a fitted model

```{eval-rst}
.. autofunction:: pymer4.models.glm.glm.summary
.. autofunction:: pymer4.models.base.model.summary_jointtest
.. autofunction:: pymer4.models.base.model.summary_anova

```

## Plotting Methods

Plots of the tables R computed, drawn with seaborn; see the [plotting tutorial](../../tutorials/07_plotting.ipynb).

```{eval-rst}
.. autofunction:: pymer4.models.glm.glm.plot_fit
.. autofunction:: pymer4.models.base.model.plot_resid
.. autofunction:: pymer4.models.base.model.plot_explore
.. autofunction:: pymer4.models.base.model.plot_vif
.. autofunction:: pymer4.models.base.model.plot_design
.. autofunction:: pymer4.models.base.model.plot_boots

```

## Factor & Contrast Methods

These methods are essential for working with *categorical predictors* (factors) and customizing specific linear hypotheses. To transform continuous predictors (e.g. mean-centering), use functions such as [`center()`](https://easystats.github.io/datawizard/reference/center.html) in the formula, as described for `glm` above.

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
