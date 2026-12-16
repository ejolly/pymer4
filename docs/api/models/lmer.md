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
   :members:
   :inherited-members:
   :autosummary:
   :exclude-members: set_transforms, result_fit_stats, anova, summary_anova, fixef
```
