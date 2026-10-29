"""Small external-telemetry contract checks; no GPU work or training."""
from pathlib import Path
from datetime import datetime, timedelta
import tempfile
import unittest

from evaluation.profile_fullframe_runtime import verify_telemetry


class RuntimeTelemetryTests(unittest.TestCase):
    header = "timestamp, name, utilization.gpu [%], memory.used [MiB], power.draw [W], temperature.gpu\n"
    samples = ("2026/10/28 20:17:00.201, NVIDIA GeForce RTX 5070 Ti, 92 %, 3500 MiB, 100 W, 40\n"
               "2026/10/28 20:17:01.201, NVIDIA GeForce RTX 5070 Ti, 96 %, 3600 MiB, 110 W, 41\n")

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "telemetry.csv"

    def check(self, text, **kwargs):
        self.path.write_text(text, encoding="utf-8")
        return verify_telemetry(self.path, "NVIDIA GeForce RTX 5070 Ti", **kwargs)

    def test_real_nvidia_header_units_and_percentages(self):
        report = self.check(self.header + self.samples)
        self.assertEqual(report["valid_samples"], 2)
        self.assertEqual(report["median_gpu_percent"], 94)
        self.assertEqual(report["peak_memory_mib"], 3600)
        self.assertEqual(report["dropped_malformed_samples"], 0)

    def test_empty_error_wrong_gpu_nonfinite_and_idle_samples_fail(self):
        for text in ("", "NVIDIA driver command failed\n", self.header,
                     self.header + self.samples.replace("RTX 5070 Ti", "unassigned GPU"),
                     self.header + self.samples.replace("92 %", "nan %").replace("96 %", "inf %"),
                     self.header + self.samples.replace("3500 MiB", "inf MiB").replace("3600 MiB", "nan MiB"),
                     self.header + self.samples.replace("92 %", "0 %").replace("96 %", "0 %")):
            with self.subTest(text=text), self.assertRaises(RuntimeError):
                self.check(text)

    def test_one_interrupted_final_record_is_disclosed(self):
        report = self.check(self.header + self.samples + "2026/10/28 20:17:02.201, NVIDIA")
        self.assertEqual(report["valid_samples"], 2)
        self.assertEqual(report["dropped_malformed_samples"], 1)

    def test_coverage_rejects_stale_hung_or_nonincreasing_sample_stream(self):
        report = self.check(self.header + self.samples)
        start, end = report["first_sample"]["timestamp"], report["last_sample"]["timestamp"]
        covered = self.check(self.header + self.samples, expected_start=start, expected_end=end)
        self.assertTrue(covered["coverage_complete"])
        late = (datetime.fromisoformat(end) + timedelta(minutes=20)).isoformat()
        stale = self.check(self.header + self.samples, expected_start=start, expected_end=late)
        self.assertFalse(stale["coverage_complete"])
        unordered = self.check(self.header + self.samples.replace("20:17:01.201", "20:17:00.201"),
                               expected_start=start, expected_end=end)
        self.assertFalse(unordered["coverage_complete"])

    def test_trial_statistics_only_use_samples_inside_actual_trial_window(self):
        report = self.check(self.header + self.samples)
        start, end = report["first_sample"]["timestamp"], report["last_sample"]["timestamp"]
        outside = ("2026/10/28 20:16:50.201, NVIDIA GeForce RTX 5070 Ti, 1 %, 3000 MiB, 40 W, 35\n")
        after = ("2026/10/28 20:17:30.201, NVIDIA GeForce RTX 5070 Ti, 0 %, 3000 MiB, 40 W, 35\n")
        trial = self.check(self.header + outside + self.samples + after,
                           expected_start=start, expected_end=end, restrict_to_window=True)
        self.assertTrue(trial["coverage_complete"])
        self.assertEqual(trial["valid_samples"], 2)
        self.assertEqual(trial["median_gpu_percent"], 94)
        self.assertEqual(trial["peak_memory_mib"], 3600)


if __name__ == "__main__":
    unittest.main()
