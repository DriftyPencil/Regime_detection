from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from spy_vix_detection import sources
from spy_vix_detection.sources import download_real_spy_vix_csv, merge_spy_vix_series


class SourceMergeTests(unittest.TestCase):
    def test_merge_spy_vix_series_keeps_common_dates_in_range(self) -> None:
        rows = merge_spy_vix_series(
            spy_series={"2020-01-02": 320.0, "2020-01-03": 321.5, "2020-01-06": 319.0},
            vix_series={"2020-01-03": 14.0, "2020-01-06": 15.2, "2020-01-07": 13.8},
            start_date="2020-01-03",
            end_date="2020-01-06",
        )

        self.assertEqual(
            rows,
            [
                {"date": "2020-01-03", "spy_close": "321.500000", "vix_close": "14.000000"},
                {"date": "2020-01-06", "spy_close": "319.000000", "vix_close": "15.200000"},
            ],
        )

    def test_yahoo_provider_writes_downloaded_market_csv(self) -> None:
        with TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "spy_vix.csv"
            with patch.object(
                sources,
                "_download_yahoo_chart_series",
                side_effect=[
                    {"2000-01-03": 145.44, "2000-01-04": 139.75},
                    {"2000-01-03": 24.21, "2000-01-04": 27.01},
                ],
            ):
                result = download_real_spy_vix_csv(
                    output_path,
                    start_date="2000-01-01",
                    end_date="2000-01-05",
                    provider="yahoo",
                )

            self.assertEqual(result.rows, 2)
            self.assertEqual(result.first_date, "2000-01-03")
            self.assertEqual(result.last_date, "2000-01-04")
            self.assertIn("Yahoo Finance", result.price_source)
            self.assertEqual(
                output_path.read_text(encoding="utf-8").splitlines(),
                [
                    "date,spy_close,vix_close",
                    "2000-01-03,145.440000,24.210000",
                    "2000-01-04,139.750000,27.010000",
                ],
            )


if __name__ == "__main__":
    unittest.main()
