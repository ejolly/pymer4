"""Decides which R installation pymer4 uses.

pymer4 only ever uses one of two R installations:

- the R inside the conda/pixi environment pymer4 was installed into, or
- a private "managed" R that pymer4 downloads from conda-forge for pip installs.

This module must not import ``rpy2``: it runs before R is started.
"""

# R packages pymer4 loads, plus the tidyverse packages users can rely on in
# their own R code (see ``make_rfunc``)
REQUIRED_R_PACKAGES = (
    "lme4",
    "lmerTest",
    "emmeans",
    "broom",
    "broom.mixed",
    "report",
    "parameters",
    "performance",
    "insight",
    "tibble",
    "dplyr",
    "tidyr",
    "purrr",
    "stringr",
)
