# `pymer4.models.lm`

:::{admonition} Tutorials
:class: tip
[Linear regression](../../tutorials/01_lm.ipynb) · [Categorical predictors and ANOVA](../../tutorials/02_categorical.ipynb) · [Factors and contrasts](../../tutorials/06_factors_contrasts.ipynb) · [Plotting](../../tutorials/07_plotting.ipynb)
:::

**Linear models** (linear regression, ANOVA, ANCOVA) describe a continuous outcome as a weighted sum of predictors, with independent errors of constant spread around it. `lm` fits them with R's [`lm()`](https://www.rdocumentation.org/packages/stats/topics/lm).

## The model

$$
y = X\beta + \varepsilon, \qquad \varepsilon \sim N(0, \sigma^2 I)
$$

| Symbol | Meaning | In pymer4 |
|---|---|---|
| $y$ | outcome | left side of the formula |
| $X$ | design matrix: one column per term | `.design_matrix` |
| $\beta$ | coefficients | `.params`, with tests and intervals in `.result_fit` |
| $\varepsilon$ | residuals | `.data[".resid"]` |
| $\sigma$ | residual SD | `Sigma` in `.diagnostics` |

## Writing the formula

Formulas are R's, as `lm()` reads them.

| Term | Meaning |
|---|---|
| `x1 + x2` | an effect of each predictor |
| `x1 * x2` | both effects and their interaction, i.e. `x1 + x2 + x1:x2` |
| `x1:x2` | the interaction only |
| `poly(x, 2)` | linear and quadratic terms of `x` |
| `y ~ 0 + x` | no intercept |

Categorical predictors are factors: declare them with `.set_factors()` and choose their coding with `.set_contrasts()`, or write `factor(x)` or `C(x, contr.sum)` in the formula. Continuous predictors can be transformed in the formula with `center(x)`, `standardize(x)`, `normalize(x)`, `rescale(x)`, `scale(x)` or `poly(x, 2)`.

For predictions on new data (`.predict()`, `.empredict()`, `.emmeans(at=...)`), pass raw values: R applies the training data's mean, SD or range. R does not do this for ranks, centering within groups, or a transform inside another call such as `I(center(x)^2)`; it recomputes those from the new data. To predict with them, add the column to your data with `pymer4.expressions`, e.g. `rank("x")` or `center("x").over("g")`.

## Estimates and inference

| | |
|---|---|
| Estimation | ordinary least squares |
| Tests | t tests with the residual degrees of freedom |
| Intervals: `.fit(conf_method=...)` | `"wald"` (default): t intervals from R's `confint()`; `"boot"`: case-resampling bootstrap with [`boot::boot()`](https://www.rdocumentation.org/packages/boot/topics/boot), with `conf_type` `"perc"` (default), `"basic"`, `"norm"` or `"bca"`. `conf_level` sets the level (default 0.95) |
| ANOVA | `.jointtest()`: an F test of each term, from `emmeans::joint_tests()` |
| Means, slopes and contrasts | `.emmeans()`, `.emtrends()` and `.explore()`, from `emmeans` |
| Comparing models | `compare()`: F tests with R's `anova()` |

## Example

Fuel efficiency of 32 cars by weight and number of cylinders. The same formula works in both languages.

::::{tab-set}
:::{tab-item} Python
```python
from pymer4 import load_dataset
from pymer4.models import lm

mtcars = load_dataset("mtcars")

model = lm("mpg ~ wt + cyl", data=mtcars).set_factors("cyl")
model.fit(summary=True)

model.params       # coefficients
model.jointtest()  # F test of each term

# Mean mpg for each number of cylinders, and their differences
model.emmeans("cyl", contrasts="pairwise")

model.plot_resid() # residual plots
```
:::

:::{tab-item} R
```r
library(emmeans)
data(mtcars)
mtcars$cyl <- factor(mtcars$cyl)

model <- lm(mpg ~ wt + cyl, data = mtcars)
summary(model)

coef(model)         # coefficients
joint_tests(model)  # F test of each term

# Mean mpg for each number of cylinders, and their differences
emmeans(model, pairwise ~ cyl)

par(mfrow = c(2, 2)); plot(model)  # residual plots
```
:::
::::

## Tips

- **Categorical predictors.** By default R codes a factor against its first level, so each coefficient is a difference from that level. `.set_contrasts({"cyl": "contr.sum"})` codes it as deviations from the average, and `.emmeans()` gives the level means whatever the coding.
- **Checking assumptions.** `.plot_resid()` draws R's residual plots, and `.vif()` or `.plot_vif()` checks how correlated the predictors are.
- **Nested models.** `compare(model_small, model_large)` tests whether the added terms improve the fit, with an F test.

---

```{eval-rst}
.. autoclass:: pymer4.models.lm.lm
   :members:
   :inherited-members:
   :exclude-members: set_transforms, result_fit_stats, result_anova, result_emmeans, anova, summary_anova
```
