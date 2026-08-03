"""Download and merge real SPY/VIX market data."""

from __future__ import annotations

import csv
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path


FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
SP500_FRED_SERIES = "SP500"
VIX_FRED_SERIES = "VIXCLS"
YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart"
SPY_YAHOO_SYMBOL = "SPY"
VIX_YAHOO_SYMBOL = "^VIX"
CBOE_VOL_INDEX_URL_TEMPLATE = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{symbol}_History.csv"
CBOE_PUT_CALL_URLS = {
    "put_call_total": "https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/totalpc.csv",
    "put_call_index": "https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/indexpc.csv",
    "put_call_equity": "https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/equitypc.csv",
}
CBOE_DAILY_MARKET_STATS_URL = "https://www.cboe.com/data/mktstat.aspx"
CBOE_DAILY_PUT_CALL_FIELDS = {
    "put_call_total": "TOTAL PUT/CALL RATIO",
    "put_call_index": "INDEX PUT/CALL RATIO",
    "put_call_equity": "EQUITY PUT/CALL RATIO",
}
FRED_MACRO_SERIES = {
    "treasury_10y2y": "T10Y2Y",
    "treasury_10y3m": "T10Y3M",
    "nfci": "NFCI",
    "wti_close": "DCOILWTICO",
    "dollar_index": "DTWEXBGS",
    "hy_oas": "BAMLH0A0HYM2",
}


@dataclass(frozen=True)
class RealDataDownloadResult:
    """Summary of a real SPY/VIX data download."""

    output_path: Path
    rows: int
    first_date: str
    last_date: str
    price_source: str
    vix_source: str
    extra_sources: tuple[str, ...] = ()


def download_real_spy_vix_csv(
    output_path: str | Path,
    start_date: str = "2010-01-01",
    end_date: str | None = None,
    provider: str = "auto",
    include_cboe_options_data: bool = False,
    backfill_daily_put_call: bool = False,
    include_fred_macro_data: bool = False,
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
        return _download_fred_spy_vix_csv(
            output_path,
            start_date,
            end_date,
            include_cboe_options_data,
            backfill_daily_put_call,
            include_fred_macro_data,
        )
    if provider == "yahoo":
        return _download_yahoo_spy_vix_csv(
            output_path,
            start_date,
            end_date,
            include_cboe_options_data,
            backfill_daily_put_call,
            include_fred_macro_data,
        )

    try:
        return _download_yahoo_spy_vix_csv(
            output_path,
            start_date,
            end_date,
            include_cboe_options_data,
            backfill_daily_put_call,
            include_fred_macro_data,
        )
    except ValueError as yahoo_error:
        try:
            return _download_fred_spy_vix_csv(
                output_path,
                start_date,
                end_date,
                include_cboe_options_data,
                backfill_daily_put_call,
                include_fred_macro_data,
            )
        except ValueError as fred_error:
            raise ValueError(
                f"Could not download market data from Yahoo ({yahoo_error}) "
                f"or FRED ({fred_error})"
            ) from fred_error


def _download_fred_spy_vix_csv(
    output_path: str | Path,
    start_date: str,
    end_date: str,
    include_cboe_options_data: bool = False,
    backfill_daily_put_call: bool = False,
    include_fred_macro_data: bool = False,
) -> RealDataDownloadResult:
    spy_series = _download_fred_series(SP500_FRED_SERIES, start_date, end_date)
    vix_series = _download_fred_series(VIX_FRED_SERIES, start_date, end_date)
    rows = merge_spy_vix_series(spy_series, vix_series, start_date, end_date)
    if not rows:
        raise ValueError("Downloaded SPY and VIX series had no overlapping valid dates")
    extra_sources: tuple[str, ...] = ()
    if include_cboe_options_data:
        rows = add_cboe_options_data(rows, start_date, end_date, backfill_daily_put_call)
        extra_sources += _cboe_extra_sources(backfill_daily_put_call)
    if include_fred_macro_data:
        rows = add_fred_macro_data(rows, start_date, end_date)
        extra_sources += _fred_macro_extra_sources()

    path = _write_market_rows(output_path, rows)

    return RealDataDownloadResult(
        output_path=path,
        rows=len(rows),
        first_date=rows[0]["date"],
        last_date=rows[-1]["date"],
        price_source=f"FRED daily CSV: {SP500_FRED_SERIES}",
        vix_source=f"FRED daily CSV: {VIX_FRED_SERIES}",
        extra_sources=extra_sources,
    )


def _download_yahoo_spy_vix_csv(
    output_path: str | Path,
    start_date: str,
    end_date: str,
    include_cboe_options_data: bool = False,
    backfill_daily_put_call: bool = False,
    include_fred_macro_data: bool = False,
) -> RealDataDownloadResult:
    spy_ohlcv = _download_yahoo_chart_ohlcv(SPY_YAHOO_SYMBOL, start_date, end_date)
    spy_series = {
        value: fields["close"]
        for value, fields in spy_ohlcv.items()
        if "close" in fields
    }
    vix_series = _download_yahoo_chart_series(VIX_YAHOO_SYMBOL, start_date, end_date)
    rows = merge_spy_vix_series(spy_series, vix_series, start_date, end_date)
    if not rows:
        raise ValueError("Downloaded SPY and VIX series had no overlapping valid dates")
    rows = add_spy_ohlcv_data(rows, spy_ohlcv)
    extra_sources: tuple[str, ...] = ()
    if include_cboe_options_data:
        rows = add_cboe_options_data(rows, start_date, end_date, backfill_daily_put_call)
        extra_sources += _cboe_extra_sources(backfill_daily_put_call)
    if include_fred_macro_data:
        rows = add_fred_macro_data(rows, start_date, end_date)
        extra_sources += _fred_macro_extra_sources()

    path = _write_market_rows(output_path, rows)

    return RealDataDownloadResult(
        output_path=path,
        rows=len(rows),
        first_date=rows[0]["date"],
        last_date=rows[-1]["date"],
        price_source=f"Yahoo Finance chart API: {SPY_YAHOO_SYMBOL}",
        vix_source=f"Yahoo Finance chart API: {VIX_YAHOO_SYMBOL}",
        extra_sources=extra_sources,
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


def add_spy_ohlcv_data(
    rows: list[dict[str, str]],
    spy_ohlcv: dict[str, dict[str, float]],
) -> list[dict[str, str]]:
    """Add Yahoo SPY OHLCV fields to merged market rows."""

    enriched_rows = []
    for row in rows:
        enriched = dict(row)
        fields = spy_ohlcv.get(row["date"], {})
        for output_column, source_column in (
            ("spy_open", "open"),
            ("spy_high", "high"),
            ("spy_low", "low"),
            ("spy_volume", "volume"),
        ):
            value = fields.get(source_column)
            enriched[output_column] = f"{value:.6f}" if value is not None else ""
        enriched_rows.append(enriched)
    return enriched_rows


def add_cboe_options_data(
    rows: list[dict[str, str]],
    start_date: str,
    end_date: str,
    backfill_daily_put_call: bool = False,
) -> list[dict[str, str]]:
    """Add Cboe put/call ratios and VIX term-structure closes to market rows."""

    market_dates = [row["date"] for row in rows]
    cboe_series = {
        "vix9d_close": _download_cboe_volatility_index_series("VIX9D", start_date, end_date),
        "vix3m_close": _download_cboe_volatility_index_series("VIX3M", start_date, end_date),
        "vix6m_close": _download_cboe_volatility_index_series("VIX6M", start_date, end_date),
        "vvix_close": _download_cboe_volatility_index_series("VVIX", start_date, end_date),
    }
    cboe_series.update(_download_cboe_put_call_series(start_date, end_date, market_dates, backfill_daily_put_call))

    enriched_rows = []
    for row in rows:
        enriched = dict(row)
        row_date = row["date"]
        for column, series in cboe_series.items():
            value = series.get(row_date)
            enriched[column] = f"{value:.6f}" if value is not None else ""
        enriched_rows.append(enriched)
    return enriched_rows


def add_fred_macro_data(
    rows: list[dict[str, str]],
    start_date: str,
    end_date: str,
) -> list[dict[str, str]]:
    """Add forward-filled FRED cross-market stress series to market rows."""

    market_dates = [row["date"] for row in rows]
    series_by_column = {
        column: _forward_fill_series(_download_fred_series(series_id, start_date, end_date), market_dates)
        for column, series_id in FRED_MACRO_SERIES.items()
    }

    enriched_rows = []
    for row in rows:
        enriched = dict(row)
        row_date = row["date"]
        for column, series in series_by_column.items():
            value = series.get(row_date)
            enriched[column] = f"{value:.6f}" if value is not None else ""
        enriched_rows.append(enriched)
    return enriched_rows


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


def _forward_fill_series(series: dict[str, float], target_dates: list[str]) -> dict[str, float]:
    filled: dict[str, float] = {}
    ordered_dates = sorted(series)
    source_index = 0
    latest: float | None = None

    for target_date in target_dates:
        while source_index < len(ordered_dates) and ordered_dates[source_index] <= target_date:
            latest = series[ordered_dates[source_index]]
            source_index += 1
        if latest is not None:
            filled[target_date] = latest
    return filled


def _download_cboe_volatility_index_series(symbol: str, start_date: str, end_date: str) -> dict[str, float]:
    text = _download_text(CBOE_VOL_INDEX_URL_TEMPLATE.format(symbol=symbol))
    reader = csv.DictReader(text.splitlines())
    if not reader.fieldnames or "DATE" not in reader.fieldnames:
        raise ValueError(f"Unexpected Cboe volatility-index CSV format for {symbol}")
    value_field = "CLOSE" if "CLOSE" in reader.fieldnames else symbol

    series: dict[str, float] = {}
    for row in reader:
        row_date = _parse_cboe_date(row.get("DATE"))
        value = _parse_float(row.get(value_field))
        if row_date is not None and value is not None and start_date <= row_date <= end_date:
            series[row_date] = value
    return series


def _download_cboe_put_call_series(
    start_date: str,
    end_date: str,
    market_dates: list[str],
    backfill_daily: bool = False,
) -> dict[str, dict[str, float]]:
    series = {column: _download_cboe_historical_put_call_csv(url, start_date, end_date) for column, url in CBOE_PUT_CALL_URLS.items()}
    if not backfill_daily:
        return series

    last_bulk_date = max((max(values) for values in series.values() if values), default=start_date)
    missing_dates = [value for value in market_dates if max(start_date, last_bulk_date) < value <= end_date]
    if missing_dates:
        with ThreadPoolExecutor(max_workers=8) as executor:
            future_to_date = {
                executor.submit(_download_cboe_daily_put_call_ratios, value): value
                for value in missing_dates
            }
            for future in as_completed(future_to_date):
                try:
                    daily_values = future.result()
                except ValueError:
                    continue
                for column, value in daily_values.items():
                    series[column][future_to_date[future]] = value
    return series


def _download_cboe_historical_put_call_csv(
    url: str,
    start_date: str,
    end_date: str,
) -> dict[str, float]:
    text = _download_text(url)
    lines = text.splitlines()
    header_index = next((index for index, line in enumerate(lines) if line.upper().startswith("DATE,")), None)
    if header_index is None:
        raise ValueError(f"Unexpected Cboe put/call CSV format for {url}")

    reader = csv.DictReader(lines[header_index:])
    if not reader.fieldnames or "P/C Ratio" not in reader.fieldnames:
        raise ValueError(f"Unexpected Cboe put/call CSV fields for {url}")

    series: dict[str, float] = {}
    for row in reader:
        row_date = _parse_cboe_date(row.get("DATE"))
        value = _parse_float(row.get("P/C Ratio"))
        if row_date is not None and value is not None and start_date <= row_date <= end_date:
            series[row_date] = value
    return series


def _download_cboe_daily_put_call_ratios(row_date: str) -> dict[str, float]:
    url = f"{CBOE_DAILY_MARKET_STATS_URL}?{urllib.parse.urlencode({'dt': row_date})}"
    text = _download_text(url)
    selected_dates = re.findall(r'\\"selectedDate\\":\\"([^\\]+)', text)
    if selected_dates and selected_dates[0] != row_date:
        raise ValueError(f"Cboe daily market stats returned {selected_dates[0]} for requested {row_date}")

    parsed = dict(
        re.findall(
            r'\\"name\\":\\"([^\\]+?)\\",\\"value\\":\\"([^\\]+?)\\"',
            text,
        )
    )
    daily_values: dict[str, float] = {}
    for column, cboe_name in CBOE_DAILY_PUT_CALL_FIELDS.items():
        value = _parse_float(parsed.get(cboe_name))
        if value is not None:
            daily_values[column] = value
    if not daily_values:
        raise ValueError(f"Cboe daily market stats had no put/call ratios for {row_date}")
    return daily_values


def _download_yahoo_chart_ohlcv(symbol: str, start_date: str, end_date: str) -> dict[str, dict[str, float]]:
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
    quote = quotes[0] if quotes else {}
    if not timestamps or not quote:
        raise ValueError(f"Yahoo chart returned no OHLCV series for {symbol}")

    fields_by_date: dict[str, dict[str, float]] = {}
    for index, timestamp in enumerate(timestamps):
        fields: dict[str, float] = {}
        for field in ("open", "high", "low", "close", "volume"):
            values = quote.get(field) or []
            value = values[index] if index < len(values) else None
            parsed = _parse_float(str(value) if value is not None else None)
            if parsed is not None:
                fields[field] = parsed
        if "close" not in fields:
            continue
        day = datetime.fromtimestamp(int(timestamp), tz=timezone.utc).date().isoformat()
        if start_date <= day <= end_date:
            fields_by_date[day] = fields
    return fields_by_date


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


def _parse_cboe_date(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    for fmt in ("%m/%d/%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(stripped, fmt).date().isoformat()
        except ValueError:
            pass
    return None


def _write_market_rows(output_path: str | Path, rows: list[dict[str, str]]) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = list(rows[0].keys()) if rows else ["date", "spy_close", "vix_close"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _cboe_extra_sources(backfill_daily_put_call: bool) -> tuple[str, ...]:
    put_call_source = "Cboe put/call ratio CSVs through 2019-10-04"
    if backfill_daily_put_call:
        put_call_source += " plus Cboe daily market statistics after that"
    return (
        "Cboe daily volatility-index CSVs: VIX9D, VIX3M, VIX6M, VVIX",
        put_call_source,
    )


def _fred_macro_extra_sources() -> tuple[str, ...]:
    return (
        "FRED graph CSVs: T10Y2Y, T10Y3M, NFCI, DCOILWTICO, DTWEXBGS, BAMLH0A0HYM2",
    )


def _date_to_unix_seconds(value: str) -> int:
    return int(datetime.fromisoformat(value).replace(tzinfo=timezone.utc).timestamp())


def _next_day(value: str) -> str:
    return (date.fromisoformat(value) + timedelta(days=1)).isoformat()
