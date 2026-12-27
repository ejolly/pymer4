# Coming from R

If you're familiar with R's statistical modeling ecosystem this guide will help you understand the similarities and differences between R's libraries and `pymer4`. 

```{admonition} Note
:class: note
Pymer4 is *not* a reimplementation of R's models — it's a Python interface to the same R functions you know and love. When you fit a model in `pymer4`, it calls R code behind-the-scenes from a variety of different libraries and integrates the output into a user-friendly Pythonic interface.
```

## Quick Reference

| Functionality | R `library::function` used | Python `pymer4` code |
|------|------------|--------|
| Linear models | `stats::lm()` | `pymer4.models.lm` |
| Generalized linear models | `stats::glm()` | `pymer4.models.glm` |
| Mixed models | `lmerTest::lmer()` (extends `lme4::lmer()`) | `pymer4.models.lmer` |
| Generalized mixed models | `lme4::glmer()` | `pymer4.models.glmer` |
| Model summaries | `broom::tidy()`, `broom.mixed::tidy()` | `.summary()`, `.result_fit` |
| Model fit statistics | `broom/broom.mixed::glance()`, `performance::model_performance()` | `.diagnostics` (alias `.result_fit_stats`) |
| Model predictions, residuals, etc | `broom/broom.mixed::augment()` | `.data` gains extra cols after using `.fit()` |
| ANOVA (Type-III) | `emmeans::joint_tests()` | `.jointtest()` (alias `.anova()`) |
| ANOVA (Type-I for `lm`, `glm`, `glmer`) | `stats::anova()`, `broom::tidy()` | `.jointtest(auto_ss_3=False)` |
| Marginal effects estimation and comparison | `emmeans::emmeans()`, `emtrends()`, `contrast()`, `ref_grid()` | `.emmeans()`, `.emtrends()`, `.empredict()` |
| Average marginal effects | `marginaleffects::avg_predictions()`, `avg_slopes()` | `.explore(how="ame")` |

## Side-by-Side Examples

### Factors, Contrasts, Transforms

In R you convert variables to factors, adjust contrasts, or transform variables on the *dataframe.* In `pymer4` you set factors and contrasts with the `.set_*` methods on a *model*, and transform variables in the *formula* with `center()`, `standardize()`, `normalize()` and `rescale()` from R's [`datawizard`](https://easystats.github.io/datawizard/reference/index.html) package. Other R calls in the formula, such as `factor(cyl)` or `scale(wt)`, also work as they do in R.

::::{tab-set}
:::{tab-item} R
```r
# Load data
library(datawizard)
data(mtcars)

# Convert variables to factors
mtcars$cyl <- as.factor(mtcars$cyl)

# Fit model with a centered predictor
model <- lm(mpg ~ center(wt) * cyl, data = mtcars)

# Change the default contrasts and refit
contrasts(mtcars$cyl) <- contr.sum(3)
model <- lm(mpg ~ center(wt) * cyl, data = mtcars)
```
:::
:::{tab-item} Python
```python
# Load data
from pymer4 import load_dataset
from pymer4.models import lm
mtcars = load_dataset('mtcars')

# Create model with a centered predictor
model = lm("mpg ~ center(wt) * cyl", data=mtcars)

# Convert variable to factor
model.set_factors("cyl") 

# Fit model
model.fit()

# Change the default contrasts and refit
model.set_contrasts({'cyl': 'contr.sum'})
model.fit()
```
:::
::::

### Summarizing model fit

In R you use *functions* from different packages (e.g. `broom::tidy()`) to summarize or extract information from a model. In `pymer4` these are *automatically calculated* and stored as model *attributes* accessible with `.attribute_name`.  

::::{tab-set}
:::{tab-item} R
```r
# Load packages
library(broom)
library(performance)
library(emmeans)

# Fit model
model <- lm(mpg ~ wt * cyl, data = mtcars)

# Standard R summary
summary(model)

# Enhanced tidy summary
tidy(model, conf.int = TRUE)

# Predictions, residuals, etc
augment(model)

# Type-III ANOVA
joint_tests(model)

# Model fit metrics
model_performance(model)
```
:::

:::{tab-item} Python
```python
# Fit model
model = lm("mpg ~ wt * cyl", data=mtcars)
model.set_factors("cyl")
model.fit()

# Standard R summary
model.summary(pretty=False)

# Enhanced tidy summary
model.summary()

# Predictions, residuals, etc
model.data

# Type-III ANOVA
model.jointtest()

# Model fit metrics
model.diagnostics
```
:::
::::

### Mixed-Effects Models

For mixed-models in R you need `lmerTest` to get p-values, use functions to extract different model components and estimates (e.g. `fixef()`, `broom.mixed::tidy()`), and navigate a few different APIs to get bootstrapped parameter estimates (e.g. `bootMer()`, `parameters::bootstrap_model()`). In `pymer4` this is all handled for you using methods and attributes of the *model*.

::::{tab-set}
:::{tab-item} R
```r
# Load libraries
library(lme4)
library(lmerTest)  # for p-values
library(broom.mixed)
library(performance)
library(parameters)

# Load data
data(sleepstudy)

# Fit model
model <- lmer(Reaction ~ Days + (Days | Subject), data = sleepstudy)

# Get results
summary(model)

# Get nicer summary
tidy(model, conf.int=TRUE)

# Extract params
coef(model)
fixef(model)
ranef(model)

# Or nicer
tidy(model, effects = "ran_pars")

# Model diagnostics and variance partitioning
icc(model)
model_performance(model)

# Bootstrapping
bootMer(model, ...)

# Without saving bootstraps
bootstrap_model(model)
```
:::

:::{tab-item} Python
```python
# Load data
from pymer4 import load_dataset
from pymer4.models import lmer
sleepstudy = load_dataset("sleep")

# Fit model
model = lmer("Reaction ~ Days + (Days | Subject)", data=sleepstudy)
# Print all-inclusive summary after fit
model.fit(summary=True)

# Params saved for you; for lmer/glmer these are R's fixef(model)
model.params

# Each group's coefficients (fixed effects + BLUPs), i.e. R's coef(model)
model.varying_params

# Random effects, i.e. R's ranef(model)
model.varying_offsets  # alias .ranef

# Random-effect SDs and correlations
model.varying_spread_corr  # alias .ranef_var

# As well as ICC, variance partitioning, etc
model.diagnostics

# Bootstrapping
model.fit(conf_method='boot')

# .result_fit auto-matically updated with bootstrapped CIs

# To inspect individual bootstraps:
model.result_boots

# R's summary of them, broom::tidy() of the bootstrap
model.result_boots_summary
```
:::
::::

### Marginal Effects Estimation

In R `emmeans` is the an incredibly popular package that provides a highly-flexible set of functions for a variety of estimates and comparisons. In `pymer4` most of these features are available in a simplified API using `.emmeans()` for means and their contrasts, `.emtrends()` for slopes and their contrasts, or `.empredict()` for arbitrary observation-level predictions, contrasts, counter-factual estimates etc.

::::{tab-set}
:::{tab-item} R

```r
library(emmeans)

# Fit model
mtcars$cyl <- as.factor(mtcars$cyl)
model <- lm(mpg ~ wt * cyl, data = mtcars)

# Get marginal means
emm <- emmeans(model, ~ cyl)
summary(emm)

# Pairwise comparisons
pairs(emm)

# Pairwise comparisons at the mean of wt
emmeans(model, pairwise ~ cyl | wt)
```
:::
:::{tab-item} Python
```python
# Fit model
model = lm("mpg ~ wt * cyl", data=mtcars)
model.set_factors("cyl")
model.fit()

# Get marginal means
model.emmeans("cyl")

# Pairwise comparisons
model.emmeans("cyl", contrasts="pairwise")

# Pairwise comparisons at the mean of wt
model.emmeans("cyl", by="wt", contrasts="pairwise")
```
:::
::::
