"""best_split_numpy (the lean CPU split finder used by ScreeningTree) must
select exactly what the reference screening_split_numpy selects."""

import numpy as np
import pytest

from ibu_boost.screening_split import ScreeningParams, best_split_numpy, screening_split_numpy


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("gain_mode,t", [("chi2", 4.0), ("chi2", 0.0), ("fraction", 0.01)])
@pytest.mark.parametrize("shape", [(2, 12, 64), (1, 5, 255), (3, 1, 8)])
def test_matches_reference(missing, gain_mode, t, shape):
    rng = np.random.default_rng(hash((missing, gain_mode, t, shape)) % 2**32)
    K, F, B = shape
    P = ScreeningParams.from_threshold(t, gain_mode=gain_mode, lam=1.0)
    C = rng.poisson(4, shape).astype(np.float32)
    C[:, :, -3:] = 0
    G = (rng.normal(size=shape) * np.sqrt(C) + 0.2 * C).astype(np.float32)
    H = (C * rng.uniform(0.5, 1.0, shape)).astype(np.float32)
    Cm = (rng.poisson(6, (K, F)) * missing).astype(np.float32)
    Gm = (rng.normal(size=(K, F)) * np.sqrt(Cm)).astype(np.float32)
    Hm = (Cm * 0.8).astype(np.float32)
    for msl in (0, 5):
        a = screening_split_numpy(G, H, P, Gm, Hm, hist_C=C, C_miss=Cm, min_child=msl)
        b = best_split_numpy(G, H, P, Gm, Hm, C, Cm, msl)
        for k in ("best_feat", "best_bin", "best_gain", "best_rho", "accepted_mask", "best_default_dir"):
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)
        for i in range(K):
            r = a["rho"][i].ravel()
            np.testing.assert_array_equal(r[r > 0], b["rho_pos"][i])
