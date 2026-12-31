import polars as pl
import rpy2.robjects as ro
from .bridge import importr, ensure_r_input, polars2R

__all__ = ["summary", "set_seed", "summary_text", "set_warn_immediate", "as_character"]

lib_base = importr("base")

# In R because capture.output() evaluates the expressions it is given, and rpy2
# passes it values. For the same reason a model fitted through rpy2 stores the
# fitting function and the data themselves in its call, not their names, and
# summary() would print them in full. The summary is of a copy whose call reads
# as it would in R: the function's name, the formula, a family as e.g.
# binomial(link = "logit"), single values such as REML = FALSE as they are, and
# any other argument by its name (data = data, weights = weights).
_capture_summary = ro.r("""
function(model) {
  is_mixed <- methods::is(model, "merMod")
  model_call <- if (is_mixed) model@call else model$call
  model_call[[1]] <- as.name(
    if (methods::is(model, "glmerMod")) "glmer"
    else if (is_mixed) "lmer"
    else if (inherits(model, "glm")) "glm"
    else "lm"
  )
  for (argument in names(model_call)[-1]) {
    value <- model_call[[argument]]
    if (argument == "formula") {
      # a formula given as text, as rpy2 passes it, prints as written; formula(model)
      # would expand a dot, e.g. mpg ~ . - hp into mpg ~ (wt + hp) - hp
      model_call[[argument]] <- if (is.character(value)) stats::as.formula(value)
        else stats::formula(model)
    } else if (inherits(value, "family") && exists(value$family, mode = "function")) {
      model_call[[argument]] <- call(value$family, link = value$link)
    } else if (!(is.atomic(value) && length(value) == 1) && !is.language(value)) {
      model_call[[argument]] <- as.name(argument)
    }
  }
  if (is_mixed) model@call <- model_call else model$call <- model_call
  utils::capture.output(summary(model))
}
""")


def summary(arg):
    """R's `summary() <https://www.rdocumentation.org/packages/base/topics/summary>`_ of an R object.

    Args:
        arg (R object): the object to summarize, e.g. a fitted R model

    Returns:
        R object: what ``summary()`` returns for the object's class, e.g. a ``summary.lm`` list
    """
    return lib_base.summary(arg)


def set_seed(seed):
    """Seed R's random number generator with `base::set.seed() <https://www.rdocumentation.org/packages/base/topics/Random>`_.

    Makes R's random draws reproducible, e.g. the resamples of ``boot::boot()``
    and ``lme4::bootMer()``, which both draw them before any parallel refitting.

    Args:
        seed (int): the seed
    """
    lib_base.set_seed(seed)


@ensure_r_input
def summary_text(r_model):
    """What R prints for a model's `summary() <https://www.rdocumentation.org/packages/base/topics/summary>`_, captured with `utils::capture.output() <https://www.rdocumentation.org/packages/utils/topics/capture.output>`_.

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model

    Returns:
        str: R's printed summary, its lines joined by newlines

    The call in the summary names the fitting function and its arguments (``lm(formula = mpg ~ wt, data = data)``), as it does for a model fitted in R. A model fitted through rpy2 stores the function and the data themselves, which R would print in full.
    """
    return "\n".join(_capture_summary(r_model))


def set_warn_immediate():
    """Make R print each warning during the call that raised it, with `options(warn = 1) <https://www.rdocumentation.org/packages/base/topics/options>`_.

    R holds a warning back until its top-level call ends, which from Python is the start of the next R call. A ``warn`` setting changed from R's default of 0 is kept.
    """
    if lib_base.getOption("warn")[0] == 0:
        lib_base.options(warn=1)


@ensure_r_input
def as_character(values):
    """R's text for each value, from `base::as.character() <https://www.rdocumentation.org/packages/base/topics/character>`_: the text R makes a factor's levels from, e.g. ``1`` for the float 1.0 and ``TRUE`` for True.

    Args:
        values (Series | list | ndarray | R vector): the values; a polars Series reaches R as a DataFrame column does

    Returns:
        list: one str per value, None for a missing value
    """
    if isinstance(values, pl.Series):
        values = polars2R(values.to_frame("values")).rx2("values")
    return [
        None if text is ro.NA_Character else text
        for text in lib_base.as_character(values)
    ]
