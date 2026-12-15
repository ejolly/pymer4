# `pymer4.models.lm`

:::{admonition} Tutorial
:class: tip
Check out the [linear regression](../../tutorials/01_lm.ipynb) and [ANOVA](../../tutorials/02_categorical.ipynb) for usage examples
:::

## LM

**L**inear **M**odels fit using Ordinary-Least-Squares (OLS)

Linear models estimate a response $y$ as a linear combination of predictors $X$

---

```{eval-rst}
.. autoclass:: pymer4.models.lm.lm
  :exclude-members: fit

```

## Estimation Methods 

Estimation methods comprise the most common method you will work with on a routine basis for estimating model parameters, omnibus-tests, marginal estimations & comparisons, predictions, and simulations. 

```{eval-rst}
.. autofunction:: pymer4.models.lm.lm.fit
.. autofunction:: pymer4.models.base.model.jointtest
.. autofunction:: pymer4.models.base.model.anova
.. autofunction:: pymer4.models.base.model.emmeans
.. autofunction:: pymer4.models.base.model.emtrends
.. autofunction:: pymer4.models.base.model.empredict
.. autofunction:: pymer4.models.base.model.explore
.. autofunction:: pymer4.models.base.model.predict
.. autofunction:: pymer4.models.base.model.simulate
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
.. autofunction:: pymer4.models.base.model.plot_vif
.. autofunction:: pymer4.models.base.model.plot_design
.. autofunction:: pymer4.models.base.model.plot_boots

```

## Factor & Contrast Methods

These methods are essential for working with *categorical predictors* (factors) and customizing specific linear hypotheses. To transform continuous predictors (e.g. mean-centering), use functions such as [`center()`](https://easystats.github.io/datawizard/reference/center.html) in the formula, as described for `lm` above.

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
