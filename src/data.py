from __future__ import annotations

import argparse
import json
import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests
import yfinance as yf

SP100_WIKIPEDIA_URL = "https://en.wikipedia.org/wiki/S%26P_100"
DEFAULT_START_DATE = "2007-01-01"
DEFAULT_END_DATE = "2016-12-31"
DEFAULT_WEEKLY_RULE = "W-FRI"
DEFAULT_OUTPUT_DIR = Path("data")
HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}

YAHOO_TICKER_OVERRIDES = {
    "BRK.B": "BRK-B",
}

YAHOO_INDUSTRY_KEY_TO_GICS_LEVEL_2 = {
    "asset-management": "Financial Services",
    "aerospace-defense": "Capital Goods",
    "auto-manufacturers": "Automobiles & Components",
    "banks-diversified": "Banks",
    "banks-regional": "Banks",
    "beverages-non-alcoholic": "Food, Beverage & Tobacco",
    "capital-markets": "Financial Services",
    "communication-equipment": "Technology Hardware & Equipment",
    "conglomerates": "Capital Goods",
    "confectioners": "Food, Beverage & Tobacco",
    "consumer-electronics": "Technology Hardware & Equipment",
    "credit-services": "Financial Services",
    "diagnostics-research": "Pharmaceuticals, Biotechnology & Life Sciences",
    "discount-stores": "Consumer Staples Distribution & Retail",
    "drug-manufacturers-general": "Pharmaceuticals, Biotechnology & Life Sciences",
    "entertainment": "Media & Entertainment",
    "farm-heavy-construction-machinery": "Capital Goods",
    "footwear-accessories": "Consumer Durables & Apparel",
    "healthcare-plans": "Health Care Equipment & Services",
    "home-improvement-retail": "Consumer Discretionary Distribution & Retail",
    "household-personal-products": "Household & Personal Products",
    "information-technology-services": "Software & Services",
    "insurance-diversified": "Insurance",
    "integrated-freight-logistics": "Transportation",
    "internet-content-information": "Media & Entertainment",
    "internet-retail": "Consumer Discretionary Distribution & Retail",
    "medical-devices": "Health Care Equipment & Services",
    "medical-instruments-supplies": "Health Care Equipment & Services",
    "oil-gas-e-p": "Energy",
    "oil-gas-integrated": "Energy",
    "railroads": "Transportation",
    "reit-retail": "Equity Real Estate Investment Trusts (REITs)",
    "reit-specialty": "Equity Real Estate Investment Trusts (REITs)",
    "restaurants": "Consumer Services",
    "semiconductor-equipment-materials": "Semiconductors & Semiconductor Equipment",
    "semiconductors": "Semiconductors & Semiconductor Equipment",
    "software-application": "Software & Services",
    "software-infrastructure": "Software & Services",
    "specialty-chemicals": "Materials",
    "specialty-industrial-machinery": "Capital Goods",
    "telecom-services": "Telecommunication Services",
    "tobacco": "Food, Beverage & Tobacco",
    "travel-services": "Consumer Services",
    "utilities-regulated-electric": "Utilities",
}

GICS_LEVEL_2_TO_LEVEL_1 = {
    "Automobiles & Components": "Consumer Discretionary",
    "Banks": "Financials",
    "Capital Goods": "Industrials",
    "Consumer Discretionary Distribution & Retail": "Consumer Discretionary",
    "Consumer Durables & Apparel": "Consumer Discretionary",
    "Consumer Services": "Consumer Discretionary",
    "Consumer Staples Distribution & Retail": "Consumer Staples",
    "Energy": "Energy",
    "Equity Real Estate Investment Trusts (REITs)": "Real Estate",
    "Financial Services": "Financials",
    "Food, Beverage & Tobacco": "Consumer Staples",
    "Health Care Equipment & Services": "Health Care",
    "Household & Personal Products": "Consumer Staples",
    "Insurance": "Financials",
    "Materials": "Materials",
    "Media & Entertainment": "Communication Services",
    "Pharmaceuticals, Biotechnology & Life Sciences": "Health Care",
    "Semiconductors & Semiconductor Equipment": "Information Technology",
    "Software & Services": "Information Technology",
    "Technology Hardware & Equipment": "Information Technology",
    "Telecommunication Services": "Communication Services",
    "Transportation": "Industrials",
    "Utilities": "Utilities",
}

CLASSIFICATION_OVERRIDES = {
    "UBER": {
        "gics_sector_level_1": "Industrials",
        "gics_level_2": "Transportation",
        "classification_source": "manual_override",
        "classification_note": (
            "Yahoo classe UBER en Technology/Software - Application, "
            "mais la table des composants S&P 100 le place dans Industrials."
        ),
    },
}


@dataclass(frozen=True)
class ConstituentsSnapshot:
    data: pd.DataFrame
    source_url: str
    retrieved_at_utc: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Télécharge les données nécessaires au projet de pairs trading "
            "sur l'univers courant du S&P 100."
        )
    )
    parser.add_argument("--start-date", default=DEFAULT_START_DATE)
    parser.add_argument("--end-date", default=DEFAULT_END_DATE)
    parser.add_argument("--weekly-rule", default=DEFAULT_WEEKLY_RULE)
    parser.add_argument("--outdir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--chunk-size", type=int, default=25)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s | %(message)s")
    logging.getLogger("yfinance").setLevel(logging.WARNING)
    logging.getLogger("peewee").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


def normalize_yahoo_symbol(symbol: str) -> str:
    return YAHOO_TICKER_OVERRIDES.get(symbol, symbol.replace(".", "-"))


def batched(values: Iterable[str], batch_size: int) -> Iterable[list[str]]:
    batch: list[str] = []
    for value in values:
        batch.append(value)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def fetch_sp100_constituents() -> ConstituentsSnapshot:
    logging.info("Récupération des composants courants du S&P 100 depuis Wikipedia")
    response = requests.get(SP100_WIKIPEDIA_URL, headers=HTTP_HEADERS, timeout=30)
    response.raise_for_status()

    tables = pd.read_html(StringIO(response.text), displayed_only=True)
    try:
        table = next(
            candidate
            for candidate in tables
            if {"Symbol", "Name", "Sector"}.issubset(set(candidate.columns))
        )
    except StopIteration as exc:
        raise RuntimeError("Impossible de trouver la table des composants du S&P 100.") from exc

    constituents = table.loc[:, ["Symbol", "Name", "Sector"]].copy()
    constituents.rename(
        columns={
            "Symbol": "symbol",
            "Name": "company_name",
            "Sector": "sp100_sector_level_1",
        },
        inplace=True,
    )
    constituents["symbol"] = constituents["symbol"].astype(str).str.strip()
    constituents["yahoo_symbol"] = constituents["symbol"].map(normalize_yahoo_symbol)
    constituents["universe"] = "S&P 100"
    constituents["constituent_rank"] = range(1, len(constituents) + 1)

    return ConstituentsSnapshot(
        data=constituents,
        source_url=SP100_WIKIPEDIA_URL,
        retrieved_at_utc=datetime.now(timezone.utc).isoformat(),
    )


def fetch_yahoo_profile(symbol: str, yahoo_symbol: str, retries: int = 3) -> dict[str, str | None]:
    for attempt in range(1, retries + 1):
        try:
            info = yf.Ticker(yahoo_symbol).get_info()
            return {
                "symbol": symbol,
                "yahoo_symbol": yahoo_symbol,
                "yahoo_sector": info.get("sector") or info.get("sectorDisp"),
                "yahoo_industry": info.get("industry") or info.get("industryDisp"),
                "yahoo_industry_key": info.get("industryKey"),
                "yahoo_sector_key": info.get("sectorKey"),
            }
        except Exception as exc:  # pragma: no cover - dépend du réseau
            if attempt == retries:
                logging.warning("Profil indisponible pour %s (%s)", symbol, exc)
                break
            time.sleep(float(attempt))

    return {
        "symbol": symbol,
        "yahoo_symbol": yahoo_symbol,
        "yahoo_sector": None,
        "yahoo_industry": None,
        "yahoo_industry_key": None,
        "yahoo_sector_key": None,
    }


def build_classification_table(
    constituents: pd.DataFrame,
    max_workers: int,
) -> pd.DataFrame:
    logging.info("Enrichissement des tickers avec les métadonnées Yahoo Finance")

    profiles: list[dict[str, str | None]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(fetch_yahoo_profile, row.symbol, row.yahoo_symbol): row.symbol
            for row in constituents.itertuples(index=False)
        }
        for future in as_completed(futures):
            profiles.append(future.result())

    metadata = pd.DataFrame(profiles)
    classification = constituents.merge(metadata, on=["symbol", "yahoo_symbol"], how="left")

    gics_level_2: list[str | None] = []
    gics_level_1: list[str | None] = []
    classification_source: list[str] = []
    classification_note: list[str | None] = []

    for row in classification.itertuples(index=False):
        override = CLASSIFICATION_OVERRIDES.get(row.symbol)
        if override:
            gics_level_2.append(override["gics_level_2"])
            gics_level_1.append(override["gics_sector_level_1"])
            classification_source.append(override["classification_source"])
            classification_note.append(override["classification_note"])
            continue

        mapped_level_2 = YAHOO_INDUSTRY_KEY_TO_GICS_LEVEL_2.get(row.yahoo_industry_key)
        mapped_level_1 = (
            GICS_LEVEL_2_TO_LEVEL_1.get(mapped_level_2) if mapped_level_2 is not None else None
        )
        gics_level_2.append(mapped_level_2)
        gics_level_1.append(mapped_level_1)
        classification_source.append("mapped_from_yahoo_industry_key")
        classification_note.append(None)

    classification["gics_level_2"] = gics_level_2
    classification["gics_sector_level_1"] = gics_level_1
    classification["classification_source"] = classification_source
    classification["classification_note"] = classification_note
    classification["sector_alignment_ok"] = (
        classification["sp100_sector_level_1"] == classification["gics_sector_level_1"]
    )

    unmapped = classification[classification["gics_level_2"].isna()]
    if not unmapped.empty:
        missing = unmapped.loc[:, ["symbol", "yahoo_industry", "yahoo_industry_key"]]
        raise RuntimeError(
            "Mapping GICS niveau II incomplet. Mettre à jour le dictionnaire pour: "
            f"{missing.to_dict(orient='records')}"
        )

    unexpected_mismatches = classification[
        (~classification["sector_alignment_ok"])
        & (classification["classification_source"] != "manual_override")
    ]
    if not unexpected_mismatches.empty:
        mismatch_symbols = ", ".join(unexpected_mismatches["symbol"].tolist())
        raise RuntimeError(
            "Des divergences non gérées subsistent entre le secteur S&P et le secteur "
            f"GICS dérivé pour: {mismatch_symbols}"
        )

    return classification.sort_values("constituent_rank").reset_index(drop=True)


def extract_price_field(frame: pd.DataFrame, preferred_fields: list[str]) -> tuple[pd.DataFrame, str]:
    if frame.empty:
        return pd.DataFrame(), preferred_fields[0]

    if isinstance(frame.columns, pd.MultiIndex):
        for field in preferred_fields:
            if field in frame.columns.get_level_values(0):
                extracted = frame[field].copy()
                if isinstance(extracted, pd.Series):
                    extracted = extracted.to_frame()
                return extracted, field
    else:
        for field in preferred_fields:
            if field in frame.columns:
                extracted = frame[[field]].copy()
                return extracted, field

    raise KeyError(f"Aucun champ parmi {preferred_fields} n'a été trouvé dans le téléchargement Yahoo.")


def download_price_batch(
    yahoo_symbols: list[str],
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    end_exclusive = (pd.Timestamp(end_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    raw = yf.download(
        tickers=yahoo_symbols,
        start=start_date,
        end=end_exclusive,
        interval="1d",
        auto_adjust=False,
        actions=False,
        progress=False,
        threads=True,
    )
    prices, selected_field = extract_price_field(raw, ["Adj Close", "Close"])
    logging.debug(
        "Lot %s téléchargé via le champ %s",
        ",".join(yahoo_symbols),
        selected_field,
    )

    if len(yahoo_symbols) == 1:
        prices.columns = yahoo_symbols
    else:
        prices = prices.reindex(columns=yahoo_symbols)
    return prices


def download_weekly_equity_prices(
    classification: pd.DataFrame,
    start_date: str,
    end_date: str,
    weekly_rule: str,
    chunk_size: int,
) -> pd.DataFrame:
    logging.info("Téléchargement des prix ajustés quotidiens puis agrégation hebdomadaire")
    yahoo_symbols = classification["yahoo_symbol"].tolist()
    all_daily_chunks: list[pd.DataFrame] = []

    for batch in batched(yahoo_symbols, max(1, chunk_size)):
        logging.info("Lot de %s tickers: %s", len(batch), ", ".join(batch))
        batch_prices = download_price_batch(batch, start_date, end_date)
        all_daily_chunks.append(batch_prices)

    daily_prices = pd.concat(all_daily_chunks, axis=1)
    daily_prices = daily_prices.loc[:, ~daily_prices.columns.duplicated()]
    daily_prices.sort_index(inplace=True)

    symbol_lookup = (
        classification.set_index("yahoo_symbol")["symbol"].to_dict()
    )
    daily_prices.rename(columns=symbol_lookup, inplace=True)
    daily_prices = daily_prices.reindex(columns=classification["symbol"])
    daily_prices.index = pd.to_datetime(daily_prices.index)
    daily_prices.index.name = "Date"

    weekly_prices = daily_prices.resample(weekly_rule).last()
    weekly_prices = weekly_prices.loc[start_date:end_date]
    weekly_prices.index.name = "Date"
    return weekly_prices


def build_coverage_report(prices: pd.DataFrame, classification: pd.DataFrame) -> pd.DataFrame:
    total_observations = len(prices.index)
    coverage_rows: list[dict[str, object]] = []

    for symbol in prices.columns:
        series = prices[symbol]
        non_null = int(series.notna().sum())
        first_valid = series.first_valid_index()
        last_valid = series.last_valid_index()
        coverage_ratio = (non_null / total_observations) if total_observations else math.nan

        if non_null == 0:
            status = "no_history_in_window"
        elif non_null == total_observations:
            status = "full_history"
        else:
            status = "partial_history"

        coverage_rows.append(
            {
                "symbol": symbol,
                "weekly_observations": total_observations,
                "non_null_observations": non_null,
                "coverage_ratio": round(coverage_ratio, 6) if not math.isnan(coverage_ratio) else math.nan,
                "first_valid_date": first_valid.strftime("%Y-%m-%d") if first_valid is not None else None,
                "last_valid_date": last_valid.strftime("%Y-%m-%d") if last_valid is not None else None,
                "history_status": status,
                "full_sample_available": non_null == total_observations,
            }
        )

    coverage = pd.DataFrame(coverage_rows)
    return classification.merge(coverage, on="symbol", how="left")


def download_risk_free_series(
    start_date: str,
    end_date: str,
    weekly_rule: str,
) -> pd.DataFrame:
    logging.info("Téléchargement du 3-Month T-Bill via ^IRX")
    daily = download_price_batch(["^IRX"], start_date, end_date)["^IRX"]
    daily.index = pd.to_datetime(daily.index)
    daily.index.name = "Date"

    weekly = daily.resample(weekly_rule).last().loc[start_date:end_date]
    output = pd.DataFrame({"irx_annualized_percent": weekly})
    output["irx_annualized_decimal"] = output["irx_annualized_percent"] / 100.0
    output["irx_weekly_simple_rate_approx"] = output["irx_annualized_decimal"] / 52.0
    output["source_ticker"] = "^IRX"
    output.index.name = "Date"
    return output


def build_metadata(
    snapshot: ConstituentsSnapshot,
    coverage: pd.DataFrame,
    prices: pd.DataFrame,
    risk_free: pd.DataFrame,
    args: argparse.Namespace,
) -> dict[str, object]:
    return {
        "project_scope": "Pairs Trading via Power Statistic + extension ARCH-M",
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "constituents_source_url": snapshot.source_url,
        "constituents_source_retrieved_at_utc": snapshot.retrieved_at_utc,
        "history_start_date": args.start_date,
        "history_end_date": args.end_date,
        "weekly_rule": args.weekly_rule,
        "equity_price_field": "Adj Close if available, else Close",
        "risk_free_ticker": "^IRX",
        "risk_free_note": (
            "^IRX est une série de rendement annualisé. "
            "Le champ weekly_simple_rate_approx est un passage simple en fréquence hebdomadaire."
        ),
        "ticker_count_current_sp100": int(len(coverage)),
        "ticker_count_with_full_sample": int(coverage["full_sample_available"].sum()),
        "weekly_rows_equities": int(len(prices)),
        "weekly_rows_risk_free": int(len(risk_free)),
        "tickers_with_partial_history": coverage.loc[
            coverage["history_status"] == "partial_history",
            "symbol",
        ].tolist(),
        "tickers_without_history_in_window": coverage.loc[
            coverage["history_status"] == "no_history_in_window",
            "symbol",
        ].tolist(),
    }


def save_outputs(
    snapshot: ConstituentsSnapshot,
    classification: pd.DataFrame,
    prices: pd.DataFrame,
    coverage: pd.DataFrame,
    risk_free: pd.DataFrame,
    metadata: dict[str, object],
    outdir: Path,
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)

    snapshot.data.to_csv(outdir / "sp100_constituents_current.csv", index=False)
    classification.to_csv(outdir / "sp100_gics_mapping.csv", index=False)
    prices.to_csv(outdir / "sp100_weekly_adj_close.csv")
    coverage.to_csv(outdir / "sp100_history_coverage.csv", index=False)
    risk_free.to_csv(outdir / "risk_free_irx_weekly.csv")
    (outdir / "dataset_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    configure_logging(args.verbose)

    outdir = Path(args.outdir)
    snapshot = fetch_sp100_constituents()
    classification = build_classification_table(snapshot.data, max_workers=max(1, args.workers))
    prices = download_weekly_equity_prices(
        classification=classification,
        start_date=args.start_date,
        end_date=args.end_date,
        weekly_rule=args.weekly_rule,
        chunk_size=max(1, args.chunk_size),
    )
    coverage = build_coverage_report(prices, classification)
    risk_free = download_risk_free_series(
        start_date=args.start_date,
        end_date=args.end_date,
        weekly_rule=args.weekly_rule,
    )

    metadata = build_metadata(snapshot, coverage, prices, risk_free, args)
    save_outputs(snapshot, classification, prices, coverage, risk_free, metadata, outdir)

    full_history = int(coverage["full_sample_available"].sum())
    partial_or_empty = int((~coverage["full_sample_available"]).sum())
    logging.info("Fichiers écrits dans %s", outdir.resolve())
    logging.info(
        "Résumé: %s tickers, %s avec historique complet, %s avec historique partiel ou nul",
        len(classification),
        full_history,
        partial_or_empty,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
