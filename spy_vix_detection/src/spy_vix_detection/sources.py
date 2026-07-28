"""Download and merge real SPY/VIX market data."""

from __future__ import annotations

import csv
import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path


FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
SP500_FRED_SERIES = "SP500"
VIX_FRED_SERIES = "VIXCLS"
YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart"
SPY_YAHOO_SYMBOL = "SPY"
VIX_YAHOO_SYMBOL = "^VIX"


@dataclass(frozen=True)
class RealDataDownloadResult:
    """Summary of a real SPY/VIX data download."""

    output_path: Path
    rows: int
    first_date: str
    last_date: str
    price_source: str
    vix_source: str


def download_real_spy_vix_csv(
    output_path: str | Path,
    start_date: str = "2010-01-01",
    end_date: str | None = None,
    provider: str = "auto",
) -> RealDataDownloadResult:
    """Download real SPY/SPX and VIX daily closes.

    Yahoo Finance's chart API is preferred for long SPY history. FRED remains
    available as a SPX proxy fallback.
    """

    if end_date is None:
        end_date = date.today().isoformat()
    provider = provider.lower()
    if provider not in {"auto", "fred", "yahoo"}:
        raise ValueError("provider must be one of: auto, fred, yahoo")

    if provider == "fred":
        return _download_fred_spy_vix_csv(output_path, start_date, end_date)
    if provider == "yahoo":
        return _download_yahoo_spy_vix_csv(output_path, start_date, end_date)

    try:
        return _download_yahoo_spy_vix_csv(output_path, start_date, end_date)
    except ValueError as yahoo_error:
        try:
            return _download_fred_spy_vix_csv(output_path, start_date, end_date)
        except ValueError as fred_error:
            raise ValueError(
                f"Could not download market data from Yahoo ({yahoo_error}) "
                f"or FRED ({fred_error})"
            ) from fred_error


def _download_fred_spy_vix_csv(
    output_path: str | Path,
    start_date: str,
    end_date: str,
) -> RealDataDownloadResult:
    spy_series = _download_fred_series(SP500_FRED_SERIES, start_date, end_date)
    vix_series = _download_fred_series(VIX_FRED_SERIES, start_date, end_date)
    rows = merge_spy_vix_series(spy_series, vix_series, start_date, end_date)
    if not rows:
        raise ValueError("Downloaded SPY and VIX series had no overlapping valid dates")

    path = _write_market_rows(output_path, rows)

    return RealDataDownloadResult(
        output_path=path,
        rows=len(rows),
        first_date=rows[0]["date"],
        last_date=rows[-1]["date"],
        price_source=f"FRED daily CSV: {SP500_FRED_SERIES}",
        vix_source=f"FRED daily CSV: {VIX_FRED_SERIES}",
    )


def _download_yahoo_spy_vix_csv(
    output_path: str | Path,
    start_date: str,
    end_date: str,
) -> RealDataDownloadResult:
    spy_series = _download_yahoo_chart_series(SPY_YAHOO_SYMBOL, start_date, end_date)
    vix_series = _download_yahoo_chart_series(VIX_YAHOO_SYMBOL, start_date, end_date)
    rows = merge_spy_vix_series(spy_series, vix_series, start_date, end_date)
    if not rows:
        raise ValueError("Downloaded SPY and VIX series had no overlapping valid dates")

    path = _write_market_rows(output_path, rows)

    return RealDataDownloadResult(
        output_path=path,
        rows=len(rows),
        first_date=rows[0]["date"],
        last_date=rows[-1]["date"],
        price_source=f"Yahoo Finance chart API: {SPY_YAHOO_SYMBOL}",
        vix_source=f"Yahoo Finance chart API: {VIX_YAHOO_SYMBOL}",
    )


def merge_spy_vix_series(
    spy_series: dict[str, float],
    vix_series: dict[str, float],
    start_date: str,
    end_date: str,
) -> list[dict[str, str]]:
    """Merge SPY and VIX close series on common dates."""

    common_dates = sorted(
        value
        for value in set(spy_series).intersection(vix_series)
        if start_date <= value <= end_date
    )
    return [
        {
            "date": value,
            "spy_close": f"{spy_series[value]:.6f}",
            "vix_close": f"{vix_series[value]:.6f}",
        }
        for value in common_dates
    ]


def _download_fred_series(series_id: str, start_date: str, end_date: str) -> dict[str, float]:
    params = {"id": series_id, "cosd": start_date, "coed": end_date}
    text = _download_text(f"{FRED_CSV_URL}?{urllib.parse.urlencode(params)}")
    reader = csv.DictReader(text.splitlines())
    if not reader.fieldnames or "observation_date" not in reader.fieldnames or series_id not in reader.fieldnames:
        raise ValueError(f"Unexpected FRED CSV format for {series_id}")

    series: dict[str, float] = {}
    for row in reader:
        value = _parse_float(row.get(series_id))
        if value is not None and row.get("observation_date"):
            series[row["observation_date"]] = value
    return series


def _download_yahoo_chart_series(symbol: str, start_date: str, end_date: str) -> dict[str, float]:
    params = {
        "period1": str(_date_to_unix_seconds(start_date)),
        "period2": str(_date_to_unix_seconds(_next_day(end_date))),
        "interval": "1d",
        "events": "history",
    }
    encoded_symbol = urllib.parse.quote(symbol, safe="")
    text = _download_text(f"{YAHOO_CHART_URL}/{encoded_symbol}?{urllib.parse.urlencode(params)}")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Unexpected Yahoo chart response for {symbol}") from exc

    chart = payload.get("chart", {})
    if chart.get("error"):
        raise ValueError(f"Yahoo chart error for {symbol}: {chart['error']}")
    results = chart.get("result") or []
    if not results:
        raise ValueError(f"Yahoo chart returned no results for {symbol}")

    result = results[0]
    timestamps = result.get("timestamp") or []
    quotes = result.get("indicators", {}).get("quote") or []
    closes = quotes[0].get("close") if quotes else []
    if not timestamps or not closes:
        raise ValueError(f"Yahoo chart returned no close series for {symbol}")

    series: dict[str, float] = {}
    for timestamp, close in zip(timestamps, closes, strict=False):
        value = _parse_float(str(close) if close is not None else None)
        if value is None:
            continue
        day = datetime.fromtimestamp(int(timestamp), tz=timezone.utc).date().isoformat()
        if start_date <= day <= end_date:
            series[day] = value
    return series


def _download_text(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "regime-detection-research/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            charset = response.headers.get_content_charset() or "utf-8"
            return response.read().decode(charset)
    except urllib.error.URLError as exc:
        raise ValueError(f"Could not download market data from {url}: {exc}") from exc


def _parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped or stripped == ".":
        return None
    try:
        return float(stripped)
    except ValueError:
        return None


def _write_market_rows(output_path: str | Path, rows: list[dict[str, str]]) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["date", "spy_close", "vix_close"])
        writer.writeheader()
        writer.writerows(rows)
    return path


def _date_to_unix_seconds(value: str) -> int:
    return int(datetime.fromisoformat(value).replace(tzinfo=timezone.utc).timestamp())


def _next_day(value: str) -> str:
    return (date.fromisoformat(value) + timedelta(days=1)).isoformat()
