from rpy2.situation import get_r_home
from .tidystats.bridge import importr
from .models import lm
from .io import load_dataset

installed_packages = importr("utils").installed_packages
lib_base = importr("base")

__all__ = ["Rhome", "check_rlibs", "check_modelfit", "test_install"]


def Rhome():
    """Get the path to the R home directory rpy2 is using

    Returns:
        str: path to R home
    """
    return get_r_home()


def check_rlibs():
    """Check that the required R packages are installed

    Raises:
        ModuleNotFoundError: if any required R package is missing
    """
    required = (
        "lme4",
        "lmerTest",
        "reformulas",
        "emmeans",
        "marginaleffects",
        "tidyverse",
        "broom",
        "broom.mixed",
        "parameters",
        "performance",
        "insight",
        "datawizard",
        "report",
        "boot",
        "mediation",
    )
    # One row per package, named after it
    libs = list(lib_base.rownames(installed_packages()))
    missing_libs = []
    for required_lib in required:
        if required_lib not in libs:
            missing_libs.append(required_lib)
    if missing_libs:
        raise ModuleNotFoundError(
            f"The following R packages were not found among your installed packages and are required by pymer4.\nIf you installed pymer4 using pip because you already have R/RStudio installed, then you should manually install this package in R and try using pymer4 again.\nIf you installed pymer4 using conda/pixi then you can try installing any missing packages from conda-forge by prefixing their names with 'r-', e.g. conda install 'r-emmeans' -c conda-forge\nMissing: {missing_libs}"
        )
    else:
        print(f"All required R libraries found:\n{required}")


def check_modelfit():
    """Check that the model fitting works

    Raises:
        Exception: the error from fitting, after printing it
    """
    try:
        lm("Reaction ~ Days", data=load_dataset("sleep")).fit()
    except Exception as e:
        print("Error! {}".format(e))
        raise
    print("Installation working successfully!")


def test_install():
    """Test the installation of pymer4"""
    Rhome()
    check_rlibs()
    check_modelfit()
