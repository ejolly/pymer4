"""Formula transforms pymer4 adds to R.

``center(x)`` is defined in R, not Python, because R must call it while it
builds the model frame. Its ``makepredictcall`` method records the training
mean, so ``predict()`` on new rows subtracts that mean instead of the new
rows' own, as R does for ``scale()``. This is glue: no R function centres
without also scaling and keeps the label ``center(x)``.
"""

import rpy2.robjects as ro

__all__: list[str] = []

ro.r(
    """
    center <- function(x, mean = NULL) {
      if (is.null(mean)) mean <- base::mean(x, na.rm = TRUE)
      out <- x - mean
      attr(out, "center") <- mean
      class(out) <- c("pymer4_centered", "numeric")
      out
    }
    makepredictcall.pymer4_centered <- function(var, call) {
      if (as.character(call)[1L] == "center") call$mean <- attr(var, "center")
      call
    }
    registerS3method("makepredictcall", "pymer4_centered",
                     makepredictcall.pymer4_centered, envir = asNamespace("stats"))
    """
)
