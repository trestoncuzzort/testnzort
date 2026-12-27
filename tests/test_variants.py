import numpy as np
import pytest

from testnzort import instruments as I
from testnzort import refmodel as R
from testnzort.variants import widen_dice

FACES = {5: 0.5, 9: 0.3, 11: 0.2}


def dice():
    return I.build_dice(64, FACES, bos=1, eos=2, pad=0)


@pytest.mark.parametrize("size", [32, 64])
def test_the_wide_dice_computes_the_dice_bit_for_bit(size):
    plain, wide = dice(), widen_dice(dice(), size)
    assert wide.config["head_dim"] == wide.config["hidden_size"] == size
    design = plain.tensors["lm_head.weight"][:, 0]
    for ctx in ([3], [5, 9, 11, 5], list(range(40))):
        rows = R.forward(wide.config, wide.tensors, ctx, list(range(len(ctx))))
        assert all(np.array_equal(row, design) for row in rows)
    assert wide.meta == plain.meta


def test_only_a_dice_can_be_widened():
    with pytest.raises(ValueError):
        widen_dice(dice(), 8)
