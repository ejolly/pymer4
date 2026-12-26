"""Data behind R's residual plots: ``plot.lm()`` for ``lm``/``glm`` and lme4's ``plot.merMod()``/``qqmath.merMod()`` for ``lmer``/``glmer``"""

import rpy2.robjects as ro
from .bridge import ensure_py_output, ensure_r_input

__all__ = ["residual_panels"]

# The R function below returns the points and lines R's residual plots draw as
# one long data.frame (panel, layer, x, y, label). No R function returns them:
# plot.lm() computes the half-normal positions, qqline()'s line and the Cook's
# contours while drawing. So the expressions are copied from R's plot methods
# (R 4.5 stats:::plot.lm, graphics::panel.smooth, stats::qqline; lme4
# plot.merMod and qqmath.merMod, lattice::panel.qqmathline); the comments
# name the lines each block copies.
_residual_panels_r = ro.r(
    r"""
function(x) {
    layer <- function(panel, layer, x, y, label = NA_character_) {
        data.frame(panel = panel, layer = layer, x = as.numeric(x),
                   y = as.numeric(y), label = as.character(label))
    }
    # panel.smooth(): lowess(x[ok], y[ok], f = 2/3, iter) over finite points
    smoother <- function(panel, x, y, iter) {
        ok <- is.finite(x) & is.finite(y)
        if (!any(ok)) return(NULL)
        sm <- stats::lowess(x[ok], y[ok], f = 2/3, iter = iter)
        layer(panel, "smoother", sm$x, sm$y)
    }
    # abline(h = 0) across the points' x range
    zero <- function(panel, x) {
        layer(panel, "zero", range(x, na.rm = TRUE), c(0, 0))
    }
    # abline(int, slope) of qqline() / panel.qqmathline(): the line through
    # the quartiles, across the points' x range
    quartile_line <- function(panel, x, y, distribution) {
        yy <- as.vector(stats::quantile(y, c(0.25, 0.75), names = FALSE,
                                        type = 7, na.rm = TRUE))
        xx <- distribution(c(0.25, 0.75))
        slope <- diff(yy) / diff(xx)
        int <- yy[[1L]] - slope * xx[[1L]]
        ends <- range(x, na.rm = TRUE)
        layer(panel, "qqline", ends, int + slope * ends)
    }
    # R's axis labels, one c(xlab, ylab) per panel caption
    with_axis_labels <- function(out, labs) {
        out$xlab <- vapply(out$panel, function(p) labs[[p]][1], "")
        out$ylab <- vapply(out$panel, function(p) labs[[p]][2], "")
        out
    }
    points_layer <- function(panel, x, y, labels, show) {
        label <- rep(NA_character_, length(y))
        label[show] <- labels[show]
        layer(panel, "points", x, y, label)
    }

    if (inherits(x, "merMod")) {
        # plot.merMod(): form = resid(., type = "pearson") ~ fitted(.)
        r <- stats::residuals(x, type = "pearson")
        f <- stats::fitted(x)
        # na.exclude leaves NA in the rows R dropped, which lattice does not draw
        drawn <- !is.na(r) & !is.na(f)
        r <- r[drawn]
        f <- f[drawn]
        p1 <- "Residuals vs Fitted"
        # qqmath.merMod(): residuals(x, type = "pearson", scaled = TRUE)
        # against qnorm(ppoints(n)), with panel.qqmathline()
        values <- stats::residuals(x, type = "pearson", scaled = TRUE)
        # lattice::panel.qqmath() takes its positions from the values that are not NA
        values <- values[!is.na(values)]
        p2 <- "Q-Q Residuals"
        qx <- stats::qnorm(stats::ppoints(length(values)))
        qy <- sort(values)
        out <- rbind(
            layer(p1, "points", f, r),
            zero(p1, f),
            layer(p2, "points", qx, qy),
            quartile_line(p2, qx, values, stats::qnorm)
        )
        # plot.merMod's labels deparse its formula; qqmath.merMod's are fixed
        return(with_axis_labels(out, setNames(list(
            c("fitted(.)", 'resid(., type = "pearson")'),
            c("Standard normal quantiles", "Standardized residuals")
        ), c(p1, p2))))
    }

    # stats:::plot.lm(), which = c(1, 2, 3, 5), id.n = 3
    dropInf <- function(x, h) {
        if (any(isInf <- h >= 1)) {
            warning(gettextf("not plotting observations with leverage one:\n  %s",
                paste(which(isInf), collapse = ", ")), call. = FALSE,
                domain = NA)
            x[isInf] <- NaN
        }
        x
    }
    isGlm <- inherits(x, "glm")
    iter.smooth <- if (isGlm) 0 else 3
    labels.id <- names(stats::residuals(x))
    r <- if (isGlm) stats::residuals(x, type = "pearson") else stats::residuals(x)
    yh <- stats::predict(x)
    w <- stats::weights(x)
    if (!is.null(w)) {
        wind <- w != 0
        r <- r[wind]
        yh <- yh[wind]
        w <- w[wind]
        labels.id <- labels.id[wind]
    }
    n <- length(r)
    s <- if (isGlm) sqrt(summary(x)$dispersion) else sqrt(stats::deviance(x)/stats::df.residual(x))
    hii <- (infl <- stats::influence(x, do.coef = FALSE))$hat
    cook <- stats::cooks.distance(x, infl)
    rs <- dropInf(if (isGlm) stats::rstandard(x, type = "pearson")
                  else (if (is.null(w)) r else sqrt(w) * r)/(s * sqrt(1 - hii)), hii)
    rds <- if (isGlm) suppressWarnings(dropInf(stats::rstandard(x, type = "deviance"), hii)) else rs
    r.hat <- range(hii, na.rm = TRUE)
    isConst.hat <- all(r.hat == 0) || diff(r.hat) < 1e-10 * mean(hii, na.rm = TRUE)
    id.n <- min(3L, n)
    iid <- seq_len(id.n)
    show.r <- sort.list(abs(r), decreasing = TRUE)[iid]
    show.rs <- sort.list(abs(rs), decreasing = TRUE)[iid]
    show.rds <- sort.list(abs(rds), decreasing = TRUE)[iid]

    # which = 1: Residuals vs Fitted
    p1 <- "Residuals vs Fitted"
    out <- list(points_layer(p1, yh, r, labels.id, show.r),
                smoother(p1, yh, r, iter.smooth), zero(p1, yh))

    # which = 2: qqnorm(rds) and qqline(rds), or for glm qqhalfnorm(|rds|) and
    # qqline(|rds|, distribution = qhalfnorm)
    p2 <- "Q-Q Residuals"
    if (isGlm) {
        qhalfnorm <- function(p) stats::qnorm((p + 1)/2)
        qqhalfnorm <- function(y) {
            if (has.na <- any(ina <- is.na(y))) {
                yN <- y
                y <- y[!ina]
            }
            n <- length(y)
            x <- qhalfnorm(stats::ppoints(n))[order(order(y))]
            if (has.na) {
                y <- x
                x <- rep.int(NA_real_, length(ina))
                x[!ina] <- y
                y <- yN
            }
            list(x = x, y = y)
        }
        absr <- abs(rds)
        qq <- qqhalfnorm(absr)
        qline <- quartile_line(p2, qq$x, absr, qhalfnorm)
    } else {
        qq <- stats::qqnorm(rds, plot.it = FALSE)
        qline <- quartile_line(p2, qq$x, rds, stats::qnorm)
    }
    out <- c(out, list(points_layer(p2, qq$x, qq$y, labels.id, show.rds), qline))

    # which = 3: Scale-Location
    p3 <- "Scale-Location"
    sqrtabsr <- sqrt(abs(rs))
    yhn0 <- if (is.null(w)) yh else yh[w != 0]
    out <- c(out, list(points_layer(p3, yhn0, sqrtabsr, labels.id, show.rs),
                       smoother(p3, yhn0, sqrtabsr, iter.smooth)))

    # which = 5: Residuals vs Leverage, labels by Cook's distance
    show.rs <- order(-cook)[iid]
    if (isConst.hat) {
        if (nf <- length(xlev <- x$xlevels)) {
            p5 <- "Constant Leverage: Residuals vs Factor Levels"
            facvars <- names(xlev)
            mf <- stats::model.frame(x)[facvars]
            dm <- data.matrix(mf)
            nlev <- unname(lengths(xlev))
            ff <- if (nf == 1) 1 else rev(cumprod(c(1, nlev[nf:2])))
            facval <- (dm - 1) %*% ff
            out <- c(out, list(points_layer(p5, facval, rs, labels.id, show.rs),
                               smoother(p5, facval, rs, iter.smooth),
                               zero(p5, facval)))
        } else {
            message(gettextf("hat values (leverages) are all = %s\n and there are no factor predictors; no plot no. 5",
                format(mean(r.hat))), domain = NA)
        }
    } else {
        p5 <- "Residuals vs Leverage"
        xx <- hii
        xx[xx >= 1] <- NA
        out <- c(out, list(points_layer(p5, xx, rs, labels.id, show.rs),
                           smoother(p5, xx, rs, iter.smooth), zero(p5, xx)))
        # Cook's contours over R's grid of hat values; R's grid ends at the
        # plot's axis limit, which for xlim = c(0, max(xx)) is 1.04 * max(xx)
        p <- x$rank
        hh <- seq.int(min(r.hat[1L], r.hat[2L]/100), 1.04 * max(xx, na.rm = TRUE),
                      length.out = 101)
        for (crit in c(0.5, 1)) {
            cl.h <- sqrt(crit * p * (1 - hh)/hh)
            name <- paste0("cook_", crit)
            out <- c(out, list(layer(p5, name, hh, cl.h), layer(p5, name, hh, -cl.h)))
        }
    }
    # plot.lm's axis labels; R draws sqrt() and abs() as symbols
    l.fit <- if (isGlm) "Predicted values" else "Fitted values"
    ylab1 <- if (isGlm) "Pearson Residuals" else "Residuals"
    ylab5 <- ylab3 <- if (isGlm) "Std. Pearson resid." else "Standardized residuals"
    ylab2 <- if (isGlm) "|Std. Deviance resid.|" else ylab3
    labs <- list(
        "Residuals vs Fitted" = c(l.fit, ylab1),
        "Q-Q Residuals" = c("Theoretical Quantiles", ylab2),
        "Scale-Location" = c(l.fit, paste0("\u221a|", ylab3, "|")),
        "Residuals vs Leverage" = c("Leverage", ylab5),
        "Constant Leverage: Residuals vs Factor Levels" = c("Factor Level Combinations", ylab5)
    )
    with_axis_labels(do.call(rbind, out), labs)
}
"""
)


@ensure_py_output
@ensure_r_input
def residual_panels(r_model):
    """Points and lines of R's residual plots, as one long table.

    For ``lm()``/``glm()`` models, the four panels of `stats::plot.lm() <https://www.rdocumentation.org/packages/stats/topics/plot.lm>`_ with its defaults (``which = c(1, 2, 3, 5)``, ``id.n = 3``): "Residuals vs Fitted", "Q-Q Residuals" (half-normal for ``glm``), "Scale-Location" and "Residuals vs Leverage" with Cook's distance contours. For ``lmer()``/``glmer()`` models, "Residuals vs Fitted" from `lme4::plot.merMod() <https://www.rdocumentation.org/packages/lme4/topics/plot.merMod>`_ and "Q-Q Residuals" from ``lme4::qqmath.merMod()``. The values are computed in R with the expressions of those functions.

    Args:
        r_model (R model | pymer4 model): `lm`, `glm`, `lmer`, or `glmer` model

    Returns:
        DataFrame: columns ``panel`` (R's caption), ``layer`` (``points``, ``smoother``, ``qqline``, ``zero``, ``cook_0.5``, ``cook_1``), ``x``, ``y``, ``label`` (R's row name for the points R labels, else null), and ``xlab`` and ``ylab`` (R's axis labels for the panel)
    """
    return _residual_panels_r(r_model)
