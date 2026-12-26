# `pymer4.models.glm`

:::{admonition} Tutorials
:class: tip
[Generalized linear models](../../tutorials/04_glmms.ipynb) · [Linear regression](../../tutorials/01_lm.ipynb) · [Factors and contrasts](../../tutorials/06_factors_contrasts.ipynb) · [Plotting](../../tutorials/07_plotting.ipynb)
:::

**Generalized linear models** extend linear models to outcomes that are not continuous and normal: logistic regression for yes/no outcomes, poisson regression for counts, gamma regression for positive skewed values. The predictors' weighted sum describes the expected outcome after a *link* function, e.g. the log-odds of a yes. `glm` fits them with R's [`glm()`](https://www.rdocumentation.org/packages/stats/topics/glm); choose the distribution with `family` and, if not the usual one, the link with `link`.

## The model

$$
g(E[y]) = X\beta, \qquad y \sim \text{family}
$$

| Symbol | Meaning | In pymer4 |
|---|---|---|
| $y$ | outcome, from the distribution named by `family`, e.g. `"binomial"`, `"poisson"`, `"Gamma"` | `.family` |
| $g$ | link function, e.g. logit for `"binomial"`, log for `"poisson"` | `.link` |
| $X$ | design matrix: one column per term | `.design_matrix` |
| $\beta$ | coefficients on the link scale, e.g. log-odds | `.params`, with tests and intervals in `.result_fit` |
| $E[y] = g^{-1}(X\beta)$ | expected outcome on the response scale, e.g. a probability | `.predict()` |

## Writing the formula

Formulas are R's, as `glm()` reads them.

| Term | Meaning |
|---|---|
| `x1 + x2` | an effect of each predictor |
| `x1 * x2` | both effects and their interaction, i.e. `x1 + x2 + x1:x2` |
| `x1:x2` | the interaction only |
| `poly(x, 2)` | linear and quadratic terms of `x` |
| `y ~ 0 + x` | no intercept |
| `offset(log(t))` | a term with its coefficient fixed at 1, e.g. exposure time `t` for counts per unit of time |

Categorical predictors are factors: declare them with `.set_factors()` and choose their coding with `.set_contrasts()`, or write `factor(x)` or `C(x, contr.sum)` in the formula. Continuous predictors can be transformed in the formula with `center(x)`, `standardize(x)`, `normalize(x)`, `rescale(x)`, `scale(x)` or `poly(x, 2)`.

For predictions on new data (`.predict()`, `.empredict()`, `.emmeans(at=...)`), pass raw values: R applies the training data's mean, SD or range. R does not do this for ranks, centering within groups, or a transform inside another call such as `I(center(x)^2)`; it recomputes those from the new data. To predict with them, add the column to your data with `pymer4.expressions`, e.g. `rank("x")` or `center("x").over("g")`.

## Estimates and inference

| | |
|---|---|
| Estimation | maximum likelihood |
| Tests | z tests; t tests for families with an estimated dispersion (gaussian, Gamma, quasi) |
| Intervals: `.fit(conf_method=...)` | `"wald"` (default): normal intervals from R's `confint.default()`; `"profile"`: likelihood-profile intervals from `confint()`; `"boot"`: case-resampling bootstrap with [`boot::boot()`](https://www.rdocumentation.org/packages/boot/topics/boot). `conf_level` sets the level (default 0.95) |
| Scale | tables are on the link scale; `.summary(exponentiate=True)` shows odds ratios for a logit link and rate ratios for a log link |
| Means, slopes and contrasts | `.explore()` averages over every row of the data (average marginal effects, from `marginaleffects`); `how="mem"`, `.emmeans()` and `.emtrends()` describe one typical case, from `emmeans`. All are on the response scale by default, e.g. probabilities |
| Comparing models | `compare()`: R's `anova()`, with likelihood-ratio tests for binomial and poisson models and F tests for families with an estimated dispersion |

## Example

Survival of Titanic passengers by fare and sex, with logistic regression. The same formula works in both languages.

::::{tab-set}
:::{tab-item} Python
```python
from pymer4 import load_dataset
from pymer4.models import glm

titanic = load_dataset("titanic")

model = glm("survived ~ fare + sex", family="binomial", data=titanic)
model.fit()

model.summary(exponentiate=True)  # odds ratios

# Average change in the probability of survival per unit of fare
model.explore("fare")

model.plot_fit(exponentiate=True)  # odds ratios with intervals
```
:::

:::{tab-item} R
```r
library(marginaleffects)
titanic <- read.csv("titanic.csv")

model <- glm(survived ~ fare + sex, family = binomial, data = titanic)
summary(model)

exp(cbind(coef(model), confint.default(model)))  # odds ratios

# Average change in the probability of survival per unit of fare
avg_slopes(model, variables = "fare")
```
:::
::::

## Tips

- **Link and response scales.** `.params`, `.result_fit` and the `.fitted` column in `.data` are on the link scale, e.g. log-odds. `.predict()` returns the response scale, e.g. probabilities, unless you pass `type="link"`.
- **Comparing models.** `compare()` lets R choose the test: likelihood-ratio tests for binomial and poisson models, F tests for families with an estimated dispersion (gaussian, Gamma, quasi). Pass `test=` to choose.
- **Other links.** Pass `link`, e.g. `glm(..., family="binomial", link="probit")`; the coefficients are then on that link's scale.

---

```{eval-rst}
.. autoclass:: pymer4.models.glm.glm
   :members:
   :inherited-members:
   :exclude-members: set_transforms, result_fit_stats, result_anova, result_emmeans, anova, summary_anova
```
