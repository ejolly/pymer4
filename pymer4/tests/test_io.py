import numpy as np
import pytest
from pymer4.models import lm, lmer
from pymer4.io import load_model, save_model


@pytest.mark.parametrize(
    "model_class, formula, r_refit",
    [
        (lm, "Reaction ~ Days", "lm(Reaction ~ 1, d)"),
        (
            lmer,
            "Reaction ~ Days + (Days | Subject)",
            "lme4::lmer(Reaction ~ Days + (1 | Subject), d)",
        ),
    ],
    ids=["lm", "lmer"],
)
def test_load_model_restores_r_model(
    sleep, tmp_path, r_vector, model_class, formula, r_refit
):
    model = model_class(formula, data=sleep).fit(verbose=False)
    path = tmp_path / "model.joblib"
    rds = str(tmp_path / "model.rds")
    save_model(model, path)
    # joblib also pickles the R model, so write another model to the .rds file
    # to tell which one load_model() restores
    r_vector(f'saveRDS({r_refit}, "{rds}"); TRUE', d=sleep)
    loaded = load_model(path)
    expected = r_vector(f'predict(readRDS("{rds}"), d)', d=sleep)
    np.testing.assert_allclose(loaded.predict(sleep), expected)


def test_save_unfitted_raises_before_writing(tmp_path, sleep):
    with pytest.raises(ValueError, match="fit"):
        save_model(lm("Reaction ~ Days", data=sleep), str(tmp_path / "m.joblib"))
    assert list(tmp_path.iterdir()) == []


def test_load_model_without_rds(sleep, tmp_path, r_vector):
    model = lm("Reaction ~ Days", data=sleep).fit(verbose=False)
    path = tmp_path / "model.joblib"
    save_model(model, path)
    (tmp_path / "model.rds").unlink()
    loaded = load_model(path)
    expected = r_vector("predict(m, d)", m=model.r_model, d=sleep)
    np.testing.assert_allclose(loaded.predict(sleep), expected)


def test_load_old_style_state(sleep):
    # Earlier versions saved results under their public names
    model = lmer("Reaction ~ Days + (Days | Subject)", data=sleep).fit(verbose=False)
    public_names = {private: saved for saved, private in model._SAVED_NAMES.items()}
    old_state = {
        public_names.get(name, name): value for name, value in model.__dict__.items()
    }
    restored = lmer.__new__(lmer)
    restored.__setstate__(old_state)
    assert restored.fitted
    assert restored.result_fit.equals(model.result_fit)
    assert restored.ranef_var.equals(model.ranef_var)
    assert restored.data.equals(model.data)
