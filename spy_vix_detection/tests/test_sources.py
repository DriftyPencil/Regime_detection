from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from spy_vix_detection import sources
from spy_vix_detection.sources import (
    add_cboe_options_data,
    add_fred_macro_data,
    add_spy_ohlcv_data,
    download_real_spy_vix_csv,
    merge_spy_vix_series,
)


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
                "_download_yahoo_chart_ohlcv",
                return_value={
                    "2000-01-03": {
                        "open": 145.0,
                        "high": 146.0,
                        "low": 144.0,
                        "close": 145.44,
                        "volume": 75000000.0,
                    },
                    "2000-01-04": {
                        "open": 144.0,
                        "high": 145.0,
                        "low": 139.0,
                        "close": 139.75,
                        "volume": 85000000.0,
                    },
                },
            ), patch.object(
                sources,
                "_download_yahoo_chart_series",
                return_value={"2000-01-03": 24.21, "2000-01-04": 27.01},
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
                    "date,spy_close,vix_close,spy_open,spy_high,spy_low,spy_volume",
                    "2000-01-03,145.440000,24.210000,145.000000,146.000000,144.000000,75000000.000000",
                    "2000-01-04,139.750000,27.010000,144.000000,145.000000,139.000000,85000000.000000",
                ],
            )

    def test_add_cboe_options_data_merges_optional_columns(self) -> None:
        rows = [
            {"date": "2020-01-02", "spy_close": "320.000000", "vix_close": "14.000000"},
            {"date": "2020-01-03", "spy_close": "321.500000", "vix_close": "16.000000"},
        ]

        with patch.object(
            sources,
            "_download_cboe_volatility_index_series",
            side_effect=[
                {"2020-01-02": 13.0, "2020-01-03": 16.5},
                {"2020-01-02": 15.0, "2020-01-03": 17.5},
                {"2020-01-02": 17.0, "2020-01-03": 18.5},
                {"2020-01-02": 75.0, "2020-01-03": 82.0},
            ],
        ), patch.object(
            sources,
            "_download_cboe_put_call_series",
            return_value={
                "put_call_total": {"2020-01-02": 0.88, "2020-01-03": 1.12},
                "put_call_index": {"2020-01-02": 1.05, "2020-01-03": 1.20},
                "put_call_equity": {"2020-01-02": 0.61, "2020-01-03": 0.73},
            },
        ):
            enriched = add_cboe_options_data(rows, "2020-01-01", "2020-01-05")

        self.assertEqual(enriched[0]["vix9d_close"], "13.000000")
        self.assertEqual(enriched[0]["vix3m_close"], "15.000000")
        self.assertEqual(enriched[0]["vix6m_close"], "17.000000")
        self.assertEqual(enriched[0]["vvix_close"], "75.000000")
        self.assertEqual(enriched[1]["put_call_total"], "1.120000")
        self.assertEqual(enriched[1]["put_call_index"], "1.200000")
        self.assertEqual(enriched[1]["put_call_equity"], "0.730000")

    def test_add_spy_ohlcv_data_merges_yahoo_fields(self) -> None:
        rows = [{"date": "2020-01-02", "spy_close": "320.000000", "vix_close": "14.000000"}]

        enriched = add_spy_ohlcv_data(
            rows,
            {
                "2020-01-02": {
                    "open": 319.0,
                    "high": 321.0,
                    "low": 318.5,
                    "close": 320.0,
                    "volume": 75000000.0,
                }
            },
        )

        self.assertEqual(enriched[0]["spy_open"], "319.000000")
        self.assertEqual(enriched[0]["spy_high"], "321.000000")
        self.assertEqual(enriched[0]["spy_low"], "318.500000")
        self.assertEqual(enriched[0]["spy_volume"], "75000000.000000")

    def test_add_fred_macro_data_forward_fills_series(self) -> None:
        rows = [
            {"date": "2020-01-02", "spy_close": "320.000000", "vix_close": "14.000000"},
            {"date": "2020-01-03", "spy_close": "321.500000", "vix_close": "16.000000"},
        ]

        with patch.object(
            sources,
            "_download_fred_series",
            side_effect=[
                {"2020-01-02": 0.2},
                {"2020-01-02": 0.5},
                {"2020-01-01": -0.6},
                {"2020-01-02": 61.0},
                {"2020-01-02": 115.0},
                {"2020-01-03": 4.2},
            ],
        ):
            enriched = add_fred_macro_data(rows, "2020-01-01", "2020-01-03")

        self.assertEqual(enriched[0]["treasury_10y2y"], "0.200000")
        self.assertEqual(enriched[1]["treasury_10y2y"], "0.200000")
        self.assertEqual(enriched[0]["nfci"], "-0.600000")
        self.assertEqual(enriched[1]["hy_oas"], "4.200000")


if __name__ == "__main__":
    unittest.main()
