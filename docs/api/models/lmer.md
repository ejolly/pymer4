# `pymer4.models.lmer`

:::{admonition} Tutorials
:class: tip
[Linear mixed models](../../tutorials/03_lmms.ipynb) · [Factors and contrasts](../../tutorials/06_factors_contrasts.ipynb) · [Plotting](../../tutorials/07_plotting.ipynb)
:::

**Linear mixed models** (also called multilevel or hierarchical models) are for a continuous outcome measured in groups: several trials per participant, students within schools, repeated measures over time. Alongside the effects shared by everyone (*fixed effects*), they estimate how each group deviates from them (*random effects*), so observations from the same group are not treated as independent. `lmer` fits them with R's [`lme4::lmer()`](https://www.rdocumentation.org/packages/lme4/topics/lmer) and tests them with [`lmerTest`](https://www.rdocumentation.org/packages/lmerTest/topics/lmerTest-package).

## The model

$$
y = X\beta + Zb + \varepsilon, \qquad b \sim N(0, \Sigma), \qquad \varepsilon \sim N(0, \sigma^2 I)
$$

| Symbol | Meaning | In pymer4 |
|---|---|---|
| $y$ | outcome | left side of the formula |
| $X$ | fixed-effects design matrix: one column per fixed term | `.design_matrix` |
| $\beta$ | fixed effects | `.params`, with tests and intervals in `.result_fit` |
| $Z$ | random-effects design matrix: the terms left of each `\|`, for each group | built by lme4 |
| $b$ | each group's random effects: its deviations from $\beta$ | `.varying_offsets` |
| $\beta + b$ | each group's coefficients | `.varying_params` |
| $\Sigma$, $\sigma$ | random-effect SDs and correlations; residual SD | `.varying_spread_corr` |

## Writing the formula

Formulas are R's, as `lme4` reads them: fixed terms as in `lm`, and random effects as `(terms | group)`.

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
| Estimation | REML by default; `lmer(..., REML=False)` for maximum likelihood; `.REML` says which |
| Tests | t tests with Satterthwaite degrees of freedom, from `lmerTest`, at any sample size |
| Intervals: `.fit(conf_method=...)` | `"satterthwaite"` (default): t intervals with Satterthwaite df; `"wald"`: normal intervals; `"profile"`: likelihood-profile intervals; `"boot"`: parametric bootstrap with [`lme4::bootMer()`](https://www.rdocumentation.org/packages/lme4/topics/bootMer). `conf_level` sets the level (default 0.95) |
| Means, slopes and contrasts | `.emmeans()`, `.emtrends()` and `.explore()`, from `emmeans` with Satterthwaite df |
| Comparing models | `compare()`: likelihood-ratio tests with R's `anova()` |

## Example

Reaction times over 10 days of sleep deprivation, with an intercept and a slope of `Days` for each subject. The same formula works in both languages.

::::{tab-set}
:::{tab-item} Python
```python
from pymer4 import load_dataset, compare
from pymer4.models import lmer

sleep = load_dataset("sleep")

model = lmer("Reaction ~ Days + (Days | Subject)", data=sleep)
model.fit(summary=True)

model.params               # fixed effects
model.varying_params       # each subject's intercept and slope
model.varying_spread_corr  # random-effect SDs and their correlation

model.explore("Days")      # average slope of Days, with a test

# Does each subject need their own slope?
model_i = lmer("Reaction ~ Days + (1 | Subject)", data=sleep).fit()
compare(model_i, model)

model.plot_varying()       # each subject's random effects with intervals
```
:::

:::{tab-item} R
```r
library(lmerTest)  # lme4 plus Satterthwaite tests
library(emmeans)
data(sleepstudy, package = "lme4")

model <- lmer(Reaction ~ Days + (Days | Subject), data = sleepstudy)
summary(model)

fixef(model)           # fixed effects
coef(model)$Subject    # each subject's intercept and slope
VarCorr(model)         # random-effect SDs and their correlation

emtrends(model, ~ 1, var = "Days")  # average slope of Days, with a test

# Does each subject need their own slope?
model_i <- lmer(Reaction ~ Days + (1 | Subject), data = sleepstudy)
anova(model_i, model, refit = FALSE)

lattice::dotplot(ranef(model, condVar = TRUE))
```
:::
::::

## Tips

- **Convergence.** lme4's convergence message is in `.convergence_status`, and its warnings in `.show_logs()`. To try another optimizer, pass `control` when creating the model, e.g. `lmer(..., control={"optimizer": "bobyqa"})`.
- **Singular fits.** A random-effect SD of 0 or a correlation of ±1 in `.varying_spread_corr` means the data cannot estimate that part of the random effects; a simpler structure, such as `(x || g)`, often fits as well.
- **Comparing random effects.** `compare()` compares the REML fits when the models have the same fixed effects, as above, and otherwise refits them with maximum likelihood, as R's `anova()` does. Pass `refit=True` or `False` to choose.
- **Simulating.** `.simulate()` draws new random effects for each simulation, as R's `simulate()` does; `use_rfx=True` keeps the fitted ones.
- **Group IDs.** Store them as whole numbers or text; R can label a float such as 100000.0 as `1e+05`.

---

```{eval-rst}
.. autoclass:: pymer4.models.lmer.lmer
   :members:
   :inherited-members:
   :exclude-members: set_transforms, result_fit_stats, result_anova, result_emmeans, anova, summary_anova, fixef, ranef, ranef_var
```
