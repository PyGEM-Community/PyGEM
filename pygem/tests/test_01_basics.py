import numpy as np
import pytest

import pygem


def test_version_string():
    # simple test to check that the verion number is available
    assert type(pygem.__version__) == str


def test_sample_calving_k_keeps_the_median():
    from pygem.utils._funcs import sample_calving_k

    np.random.seed(0)
    values = sample_calving_k(1.0, 0.3, 50)
    assert len(values) == 50
    assert values.min() >= 0.001 and values.max() <= 5
    assert abs(np.median(values) - 1.0) < 0.001


def test_sample_calving_k_single_simulation():
    from pygem.utils._funcs import sample_calving_k

    assert sample_calving_k(1.0, 0.3, 1).tolist() == [1.0]


@pytest.mark.parametrize('calving_k, calving_k_nmad', [(6.0, 0.1), (1.0, np.nan), (0.0, 0.0)])
def test_sample_calving_k_raises_when_median_cannot_match(calving_k, calving_k_nmad):
    # these inputs used to hang run_simulation forever (#71)
    from pygem.utils._funcs import sample_calving_k

    with pytest.raises(ValueError, match='calving_k'):
        sample_calving_k(calving_k, calving_k_nmad, 50)
