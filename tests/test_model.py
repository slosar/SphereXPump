"""The network: the documented fiducial, and that the training script builds it by default."""
import numpy as np
import pytest
import torch

from spherexpump.nn import common as N
from spherexpump.nn.model import LocalNet, n_params

WAVE = np.linspace(0.75, 5.0, N.NCHAN)
FIDUCIAL = dict(kind="cnn", width=(32, 64, 64, 64), nfeat=32, bwidth=32, conv2d=True, outlier=False, block="conv3")


def test_fiducial_size_and_output():
    torch.manual_seed(0)
    m = LocalNet(WAVE, **FIDUCIAL)
    assert n_params(m.spec) == 70528 and n_params(m.block) == 19681      # docs/NN.md, "Model"
    nb = 5
    spec = torch.randn(nb, 8, 8, N.NCHAN).to(torch.float16)
    aux = torch.randint(0, 20, (nb, 8, 8, N.NCHAN), dtype=torch.uint8)
    out = m(spec, aux, torch.randn(nb, 4))
    assert out.shape == (nb,) and out.dtype == torch.float32 and torch.isfinite(out).all()


def test_no_flag_input_reaches_the_fiducial():
    """Bit 6 of aux (the pipeline's flag mask of the set) must not change the output."""
    torch.manual_seed(0)
    m = LocalNet(WAVE, **FIDUCIAL).eval()
    spec = torch.randn(3, 8, 8, N.NCHAN).to(torch.float16)
    aux = torch.randint(1, 20, (3, 8, 8, N.NCHAN), dtype=torch.uint8)
    baux = torch.randn(3, 4)
    flagged, b2 = aux | 64, baux.clone()
    b2[:, 3] += 1.0                                                      # the block's flagged fraction
    with torch.no_grad():
        assert torch.equal(m(spec, aux, baux), m(spec, flagged, b2))


def test_training_script_defaults_are_the_fiducial():
    pytest.importorskip("mpi4py")
    from spherexpump.nn.train import parser
    a = parser().parse_args([])
    got = dict(kind=a.kind, width=tuple(int(x) for x in a.width.split(",")), nfeat=a.nfeat, bwidth=a.bwidth,
               conv2d=bool(a.conv2d), outlier=bool(a.outlier), block=a.block)
    assert got == FIDUCIAL
    assert (a.stars, a.own, a.chi2, a.amp, a.lam, a.off, a.test, a.lmax) == (0, "", "", "fp16", 0.0, "", 0, 0)
