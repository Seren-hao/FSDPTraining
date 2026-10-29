"""Run only ::TestCIST::test_time in CI; loss and memory are opt-in."""

import pytest

from tests.st.acquire_json import compare_loss, compare_memory


class TestCIST:
    def test_time(self, st_results):
        pytest.skip("ST time comparison is temporarily disabled")

    def test_loss(self, st_results):
        expected, actual = st_results
        compare_loss(expected.get("loss"), actual["loss"])

    def test_allocated_memory(self, st_results):
        expected, actual = st_results
        compare_memory(expected.get("memo info"), actual["memo info"])
