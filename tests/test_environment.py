"""Portable regression tests; no local inputs or private configuration required."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from environment_check import check_environment, make_smoke_figure  # noqa: E402


class EnvironmentTests(unittest.TestCase):
    def test_required_components_are_available(self) -> None:
        result = check_environment()
        self.assertEqual(result["checks"]["imports"], "passed")
        self.assertEqual(result["checks"]["plotly_serialization"], "passed")
        self.assertGreaterEqual(sys.version_info, (3, 12))

    def test_smoke_figure_contains_three_synthetic_points(self) -> None:
        figure = make_smoke_figure()
        self.assertEqual(len(figure.data), 1)
        self.assertEqual(len(figure.data[0].x), 3)


if __name__ == "__main__":
    unittest.main()
