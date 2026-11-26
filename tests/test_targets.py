"""Combination of tracers in the production targets, and the mask of the blocks that count."""
import numpy as np

from spherexpump.nn import common as N
from spherexpump.nn.target_multi import DZ, FLOOR, kernels


def test_combined_weights_give_the_window_as_kernel():
    nz = 100
    zc = (np.arange(nz) + 0.5) * DZ
    nbar = np.array([np.where(zc < 0.9, 50.0, 0.0), np.where(zc > 0.6, 20.0, 0.0)])      # two tracers that overlap at 0.6 - 0.9
    bias = np.array([1.5 + 0 * zc, 2.0 + zc])
    z0s, sig = [0.5, 0.8, 1.4], [0.09, 0.11, 0.14]
    zc2, W, Sreg, K = kernels(z0s, sig, nbar, bias)
    assert np.allclose(zc, zc2) and K.shape == (3, 4, nz)
    for k in range(4):                                             # response of the weighted sum to matter = sum_T nbar b u
        resp = sum(nbar[t] * bias[t] * W * bias[t] / Sreg[:, k] for t in range(2) if k >> t & 1)
        assert np.allclose(resp, K[:, k])
    assert (K[:, 0] == 0).all() and np.isinf(Sreg[:, 0]).all()       # no tracer, no weight
    assert np.allclose(K[:, 3], W)                                  # both tracers: every z is covered, the kernel is W
    q = K.sum(-1) / W.sum(-1)[:, None]
    assert q[0, 1] > 0.99 and q[2, 2] > 0.99                        # a window inside the range of one tracer
    assert q[2, 1] < 0.01 and 0.1 < q[1, 1] < 0.9                    # tracer 0 alone ends at 0.9: window 0.8 is cut


def test_floor_bounds_the_weights():
    nz = 100
    zc = (np.arange(nz) + 0.5) * DZ
    nbar = np.array([np.where(zc < 1.0, 100.0, 0.01)])              # nearly nothing beyond z = 1
    bias = np.ones((1, nz))
    _, W, Sreg, K = kernels([1.0], [0.12], nbar, bias)
    sbar = (W[0] * nbar[0]).sum() / W[0].sum()
    assert np.allclose(Sreg[0, 1].min(), FLOOR * sbar)
    hi = zc > 1.0
    assert np.allclose(K[0, 1][~hi], W[0][~hi]) and np.allclose(K[0, 1][hi], W[0][hi] * 0.01 / (FLOOR * sbar))
    assert (W[0] / Sreg[0, 1]).max() <= 1.0 / (FLOOR * sbar) + 1e-12  # weight per galaxy is bounded


def test_block_valid(tmp_path):
    baux = np.zeros((6, 4), np.float32)
    baux[:, 1] = [0.9, 0.4, 0.6, 0.5, 1.0, 0.0]
    np.save(tmp_path / "baux.npy", baux)
    assert N.block_valid(str(tmp_path)).tolist() == [True, False, True, True, True, False]
    np.save(tmp_path / "bad_blocks.npy", np.array([False, False, True, False, False, False]))
    assert N.block_valid(str(tmp_path)).tolist() == [True, False, False, True, True, False]
