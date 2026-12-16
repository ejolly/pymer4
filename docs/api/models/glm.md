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
   :members:
   :inherited-members:
   :autosummary:
   :exclude-members: set_transforms, result_fit_stats, anova, summary_anova
```
