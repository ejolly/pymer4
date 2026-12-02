# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "pymer4",
# ]
# ///
"""CI check: pymer4 sets up its R and fits a model inside a marimo notebook."""

import marimo

app = marimo.App()


@app.cell
def _():
    from importlib.metadata import version

    from pymer4 import load_dataset
    from pymer4.models import lmer

    model = lmer("Reaction ~ Days + (Days | Subject)", data=load_dataset("sleep"))
    model.fit()
    days_estimate = model.result_fit["estimate"][1]
    print(f"PYMER4_OK {days_estimate:.3f}")
    print(f"PYMER4_VERSION {version('pymer4')}")
    return


if __name__ == "__main__":
    app.run()
