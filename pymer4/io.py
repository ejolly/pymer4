__all__ = ["save_model", "load_model", "load_dataset"]

import polars as pl
import os
import warnings
from .tidystats.bridge import importr
from joblib import dump, load
from importlib import resources

base = importr("base")


def _rds_path(filepath):
    """The .rds file next to a .joblib file: ``m.joblib`` becomes ``m.rds``"""
    return filepath.removesuffix(".joblib") + ".rds"


def save_model(model, filepath, **kwargs):
    """
    Function for saving pymer4 models. All models are saved using joblib.dump files so
    filepath extensions should end with .joblib. An additional .rds file with the same
    name is created next to it to retain the R model object.

    Args:
        model (pymer4.models): an instance of a pymer4 model
        filepath (str): full filepath string ending .joblib
        kwargs: optional keyword arguments to joblib.dump

    Raises:
        IOError: if filepath does not end with .joblib, or a file was not written
        ValueError: if the model has not been fit; nothing is written
    """

    filepath = str(filepath)
    if not filepath.endswith(".joblib"):
        raise IOError("filepath must end with .joblib")
    if model.r_model is None:
        raise ValueError("You must .fit() the model before calling save_model()")

    rds_file = _rds_path(filepath)

    # Save the python object
    dump(model, filepath, **kwargs)
    if not os.path.exists(filepath):
        raise IOError(f"{filepath} was not written")

    # Now deal with model object in R if needed
    base.saveRDS(model.r_model, rds_file)
    if not os.path.exists(rds_file):
        raise IOError(f"{rds_file} was not written")


def load_model(filepath):
    """
    Function for loading pymer4 models. A file path ending in .joblib should be provided. The .rds file with the same name written by save_model should be located in the same directory.

    A model saved by a version before 0.10.0 loads for reading only, with a warning. Its results (``.result_fit`` and the others), ``.data`` and ``.r_model`` are as they were saved, but ``.fitted`` is False and ``.fit()`` raises a ``ValueError``. To fit it, or to use methods such as ``.summary()`` and ``.predict()``, create the model again from the original data.

    Args:
        filepath (str): full filepath string ending with .joblib

    Returns:
        model (pymer4.models): the loaded model with its R model object restored

    Raises:
        IOError: if filepath does not end with .joblib
    """

    filepath = str(filepath)
    if not filepath.endswith(".joblib"):
        raise IOError("filepath must end with .joblib")

    rds_file = _rds_path(filepath)

    # Load python object
    model = load(filepath)
    # .result_fit_stats is now a property reading _fit_stats
    if "result_fit_stats" in model.__dict__:
        model._fit_stats = model.__dict__.pop("result_fit_stats")
    if "_user_formula" not in model.__dict__:
        model.fitted = False
        # .design_matrix is now a property reading _design_matrix
        model._design_matrix = model.__dict__.pop("design_matrix", None)
        warnings.warn(
            "This model was saved by a version of pymer4 before 0.10.0. You can read "
            "its saved results, e.g. .result_fit, but to fit it or use methods such as "
            ".summary() and .predict(), create the model again from the original data.",
            stacklevel=2,
        )

    # Now deal with model object in R if needed
    model.r_model = base.readRDS(rds_file)
    return model


def load_dataset(name):
    """Loads csv file included with package as a polars DataFrame

    Args:
        name (str): dataset name, one of "gammas", "mtcars", "sample_data", "sleep", "titanic", "titanic_train", "titanic_test", "poker", "chickweight", "credit", "advertising", "penguins", "cake"

    Returns:
        DataFrame: the dataset

    Raises:
        ValueError: if name is not a bundled dataset
    """

    valid_names = [
        "gammas",
        "mtcars",
        "sample_data",
        "sleep",
        "titanic",
        "titanic_train",
        "titanic_test",
        "poker",
        "chickweight",
        "credit",
        "advertising",
        "penguins",
        "cake",
    ]

    if name not in valid_names:
        raise ValueError(f"Dataset name must be one of: {valid_names}")

    fpath = resources.files("pymer4").joinpath(f"resources/{name}.csv")
    return pl.read_csv(fpath)
