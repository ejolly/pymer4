from rpy2.robjects.packages import importr

__all__ = ["summary", "set_seed"]

lib_base = importr("base")


def summary(arg):
    """Produce a summary of the results. Currently unused.

    Args:
        arg (object): The object to summarize

    Returns:
        object: An R-type of the summarized object
    """
    return lib_base.summary(arg)


def set_seed(seed):
    """Seed R's random number generator with `base::set.seed() <https://www.rdocumentation.org/packages/base/versions/3.6.2/topics/Random>`_.

    Makes R's random draws reproducible, e.g. the resamples of ``boot::boot()``
    and ``lme4::bootMer()``, which both draw them before any parallel refitting.

    Args:
        seed (int): the seed
    """
    lib_base.set_seed(seed)
