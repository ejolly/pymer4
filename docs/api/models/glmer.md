# `pymer4.models.glmer`

:::{admonition} Tutorials
:class: tip
[Generalized linear mixed models](../../tutorials/04_glmms.ipynb) · [Linear mixed models](../../tutorials/03_lmms.ipynb) · [Factors and contrasts](../../tutorials/06_factors_contrasts.ipynb) · [Plotting](../../tutorials/07_plotting.ipynb)
:::

**Generalized linear mixed models** combine the two extensions of linear models: outcomes that are not continuous and normal, as in `glm`, measured in groups, as in `lmer`. Examples are yes/no responses on many trials per participant, or counts per classroom. They estimate effects shared by everyone (*fixed effects*) and each group's deviations from them (*random effects*), on the scale of a *link* function, e.g. log-odds. `glmer` fits them with R's [`lme4::glmer()`](https://www.rdocumentation.org/packages/lme4/topics/glmer); choose the distribution with `family`, which is required, and, if not the usual one, the link with `link`.

## The model

$$
g(E[y \mid b]) = X\beta + Zb, \qquad b \sim N(0, \Sigma), \qquad y \sim \text{family}
$$

| Symbol | Meaning | In pymer4 |
|---|---|---|
| $y$ | outcome, from the distribution named by `family`, e.g. `"binomial"`, `"poisson"` | `.family` |
| $g$ | link function, e.g. logit for `"binomial"`, log for `"poisson"` | `.link` |
| $X$ | fixed-effects design matrix: one column per fixed term | `.design_matrix` |
| $\beta$ | fixed effects, on the link scale | `.params`, with tests and intervals in `.result_fit` |
| $Z$ | random-effects design matrix: the terms left of each `\|`, for each group | built by lme4 |
| $b$ | each group's random effects: its deviations from $\beta$ | `.varying_offsets` |
| $\beta + b$ | each group's coefficients | `.varying_params` |
| $\Sigma$ | random-effect SDs and correlations | `.varying_spread_corr` |

## Writing the formula

Formulas are R's, as `lme4` reads them: fixed terms as in `glm`, and random effects as `(terms | group)`.

| Term | Random effects |
|---|---|
| `(1 \| g)` | an intercept for each level of `g` |
| `(x \| g)` | an intercept and a slope of `x` for each level of `g`, and their correlation |
| `(x \|\| g)` | the same without the correlation (for a numeric `x`) |
| `(1 \| subject) + (1 \| item)` | crossed groups: each subject sees each item |
| `(1 \| school/class)` | nested groups: classes within schools |

Categorical predictors are factors: declare them with `.set_factors()` and choose their coding with `.set_contrasts()`, which apply to the fixed and random terms alike, or write `factor(x)` or `C(x, contr.sum)` in the formula. Continuous predictors can be transformed in the formula with `center(x)`, `standardize(x)`, `normalize(x)`, `rescale(x)`, `scale(x)` or `poly(x, 2)`, in random slopes too.

For predictions on new data (`.predict()`, `.empredict()`, `.emmeans(at=...)`), pass raw values: R applies the training data's mean, SD or range. R does not do this for ranks, centering within groups, or a transform inside another call such as `I(center(x)^2)`; it recomputes those from the new data. To predict with them, add the column to your data with `pymer4.expressions`, e.g. `rank("x")` or `center("x").over("g")`.

## Estimates and inference

| | |
|---|---|
| Estimation | maximum likelihood, with the Laplace approximation; `glmer(..., nAGQ=10)` uses adaptive Gauss-Hermite quadrature, for models with a single random intercept |
| Tests | z tests |
| Intervals: `.fit(conf_method=...)` | `"wald"` (default): normal intervals; `"profile"`: likelihood-profile intervals; `"boot"`: parametric bootstrap with [`lme4::bootMer()`](https://www.rdocumentation.org/packages/lme4/topics/bootMer). `conf_level` sets the level (default 0.95) |
| Scale | tables are on the link scale; `.summary(exponentiate=True)` shows fixed effects as odds ratios for a logit link and rate ratios for a log link |
| Means, slopes and contrasts | `.explore()` averages over every row of the data (average marginal effects, from `marginaleffects`); `how="mem"`, `.emmeans()` and `.emtrends()` describe one typical case, from `emmeans`. All are on the response scale by default, e.g. probabilities |
| Comparing models | `compare()`: likelihood-ratio tests with R's `anova()` |

## Example

Survival of Titanic passengers by sex, with a random intercept for each passenger class. The same formula works in both languages.

::::{tab-set}
:::{tab-item} Python
```python
from pymer4 import load_dataset
from pymer4.models import glmer

titanic = load_dataset("titanic")

model = glmer("survived ~ sex + (1 | pclass)", family="binomial", data=titanic)
model.fit()

model.summary(exponentiate=True)  # fixed effects as odds ratios
model.varying_params              # each class's coefficients, in log-odds

# Probability of survival for each sex, averaged over passengers
model.explore("sex")

model.plot_varying()              # each class's random effect with intervals
```
:::

:::{tab-item} R
```r
library(lme4)
library(marginaleffects)
titanic <- read.csv("titanic.csv")

model <- glmer(survived ~ sex + (1 | pclass), family = binomial, data = titanic)
summary(model)

exp(cbind(fixef(model), confint(model, parm = "beta_", method = "Wald")))  # odds ratios
coef(model)$pclass  # each class's coefficients, in log-odds

# Probability of survival for each sex, averaged over passengers
avg_predictions(model, by = "sex")

lattice::dotplot(ranef(model, condVar = TRUE))
```
:::
::::

## Tips

- **Link and response scales.** `.params`, `.result_fit`, the random effects and the `.fitted` column in `.data` are on the link scale, e.g. log-odds. `.predict()` returns the response scale, e.g. probabilities, unless you pass `type="link"`.
- **Convergence.** lme4's convergence message is in `.convergence_status`, and its warnings in `.show_logs()`. To try another optimizer, pass `control` when creating the model, e.g. `glmer(..., control={"optimizer": "bobyqa"})`.
- **Singular fits.** A random-effect SD of 0 or a correlation of ±1 in `.varying_spread_corr` means the data cannot estimate that part of the random effects; a simpler structure, such as `(x || g)`, often fits as well.
- **Few groups.** Random-effect SDs are hard to estimate with only a few groups, such as the 3 passenger classes above.
- **R's log.** `.show_logs()` also lists lme4's warning that "the hat matrix may not make sense for GLMMs", which every fit logs without printing. It is about the `.hat` column in `.data`, which pymer4 does not use.
- **Simulating.** `.simulate()` draws new random effects for each simulation, as R's `simulate()` does; `use_rfx=True` keeps the fitted ones.
- **Group IDs.** Store them as whole numbers or text; R can label a float such as 100000.0 as `1e+05`.

---

```{eval-rst}
.. autoclass:: pymer4.models.glmer.glmer
   :members:
   :inherited-members:
   :exclude-members: set_transforms, result_fit_stats, result_anova, result_emmeans, anova, summary_anova, fixef, ranef, ranef_var
```
