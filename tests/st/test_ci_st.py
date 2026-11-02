"""Run only ::TestCIST::test_time in CI; loss and memory are opt-in."""

from tests.st.acquire_json import compare_loss, compare_memory, compare_time


class TestCIST:
    def test_time(self, st_results):
        expected, actual = st_results
        result = compare_time(expected["time"], actual["time"], expected.get("warm_up", 2))
        print(f"[ST] Time comparison: {result}")

    def test_loss(self, st_results):
        expected, actual = st_results
        compare_loss(expected.get("loss"), actual["loss"])

    def test_allocated_memory(self, st_results):
        expected, actual = st_results
        compare_memory(expected.get("memo info"), actual["memo info"])
