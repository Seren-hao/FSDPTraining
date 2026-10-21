"""Minimal CPU examples showing pytest assertions and parametrization."""

import pytest


def test_sorted_values():
    assert sorted([3, 1, 2]) == [1, 2, 3]


@pytest.mark.parametrize("values, expected", [([], 0), ([1, 2], 3), ([-1, 1], 0)])
def test_sum(values, expected):
    assert sum(values) == expected
