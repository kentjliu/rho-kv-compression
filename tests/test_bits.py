import pytest
import torch

from kvrho.compressors import H2O, QJL, Exact, KernelHalving, TopKOracle, TurboQuant, UniformSubset


@pytest.mark.parametrize("b_v", [16, 4, 2])
@pytest.mark.parametrize("frac", [0.05, 0.1, 0.25])
def test_compressors_stay_within_budget(head, b_v, frac):
    Q, K, V = head
    n, d = K.shape
    budget = int(frac * Exact().bits(Exact().fit(K, V)))
    methods = [QJL(b_v=b_v), QJL(b_v=b_v, center=True), TurboQuant(b_v=b_v), TurboQuant(b_v=b_v, center=True)]
    subsets = [TopKOracle(b_v=b_v), H2O(b_v=b_v), UniformSubset(b_v=b_v), KernelHalving(b_v=b_v)]
    for c in [*methods, *subsets]:
        try:
            c.configure(budget, n, d)
        except ValueError:
            continue  # budget too small for this method at this b_v
        calib = Q[None] if c.calibration == "context" else Q
        state = c.fit(K, V, Q_calib=calib)
        assert c.bits(state) <= budget, c.name


def test_exact_has_zero_error(head):
    Q, K, V = head
    c = Exact()
    o_hat = c.attend(c.fit(K, V), Q)
    o = torch.softmax(Q @ K.T, dim=-1) @ V
    assert torch.equal(o_hat, o)
