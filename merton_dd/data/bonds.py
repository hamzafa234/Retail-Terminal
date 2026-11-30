"""
A corporate bond's yield and spread over US Treasuries: the market's view of
the company's credit risk, shown next to the models' default probabilities.

The main run (merton_dd.cli) uses this module to let the user pick one of the
company's bonds before any math is done, then charts its yield and spread under
the default-probability chart. It still works on its own as a script:

Everything is downloaded automatically, no API keys needed:
  - the bond's daily closing price and yield from FINRA's public bond data
    service (the same data behind finra.org's bond pages; free for
    non-commercial use)
  - Treasury yields from FRED

Three ways to pick a bond (coupon, maturity and name are filled in from FINRA):
  python -m merton_dd.data.bonds --bond "Apple 4.5 2034"      # describe it, Bloomberg-style
  python -m merton_dd.data.bonds --search "Apple"             # numbered list, type a number
  python -m merton_dd.data.bonds --search "Apple" --tenor 10Y # the bond closest to 10 years
  python -m merton_dd.data.bonds --cusip 037833EH9            # if you already have the CUSIP

You can still use your own data instead with --corp-csv (any CSV with a date
column and a yield or price column).

Benchmarks (--benchmark):
  curve   (default) Treasury curve linearly interpolated to the bond's remaining
          maturity on each date -> the standard "G-spread".
  2Y, 5Y, 10Y, 30Y ...  a single constant-maturity Treasury tenor.
  You can also pass --treasury-csv to benchmark against a specific Treasury
  issue's yield history instead of FRED.

Examples:
  python -m merton_dd.data.bonds --bond "Apple 4 1/2 05/10/34" --start 2024-01-01
  python -m merton_dd.data.bonds --bond "Apple 2034"          # every 2034 Apple bond, pick one
  python -m merton_dd.data.bonds --cusip 037833EH9 --benchmark 10Y
  python -m merton_dd.data.bonds --corp-csv trades.csv --maturity 2031-02-15 --coupon 3.25
  python -m merton_dd.data.bonds --demo          # synthetic data, no internet needed

Charts are drawn right in the terminal. Add --save to also write the numbers to CSV.

Requires: pandas, numpy, requests
"""
from __future__ import annotations

import argparse
import io
import re
import sys
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

class BondDataError(RuntimeError):
    """FINRA, FRED or the bond's data couldn't give what was needed. The message says why."""


# FRED constant-maturity Treasury series and their tenor in years
FRED_SERIES = {
    "DGS1MO": 1 / 12, "DGS3MO": 0.25, "DGS6MO": 0.5, "DGS1": 1, "DGS2": 2,
    "DGS3": 3, "DGS5": 5, "DGS7": 7, "DGS10": 10, "DGS20": 20, "DGS30": 30,
}
TENOR_ALIASES = {"1M": "DGS1MO", "3M": "DGS3MO", "6M": "DGS6MO", "1Y": "DGS1",
                 "2Y": "DGS2", "3Y": "DGS3", "5Y": "DGS5", "7Y": "DGS7",
                 "10Y": "DGS10", "20Y": "DGS20", "30Y": "DGS30"}


# --------------------------------------------------------------------------
# Treasury data
# --------------------------------------------------------------------------
def fetch_fred_series(series_id: str, start: str, end: str) -> pd.Series:
    import requests
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv"
    r = requests.get(url, params={"id": series_id, "cosd": start, "coed": end}, timeout=30)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    date_col = df.columns[0]  # "DATE" or "observation_date" depending on FRED version
    df[date_col] = pd.to_datetime(df[date_col])
    vals = pd.to_numeric(df[series_id], errors="coerce")  # FRED uses "." for holidays
    return pd.Series(vals.values, index=df[date_col], name=series_id).dropna()


def fetch_treasury_curve(start: str, end: str, series: list[str] | None = None) -> pd.DataFrame:
    """Daily CMT yields (%), one column per tenor (in years)."""
    series = series or list(FRED_SERIES)
    cols = {}
    for sid in series:
        print(f"  fetching {sid} from FRED...", file=sys.stderr)
        cols[FRED_SERIES[sid]] = fetch_fred_series(sid, start, end)
    return pd.DataFrame(cols).sort_index(axis=1)


def interpolate_curve(curve: pd.DataFrame, target_years: pd.Series) -> pd.Series:
    """Linear interpolation across tenors, date by date."""
    tenors = np.array(curve.columns, dtype=float)
    out = {}
    for d, t in target_years.items():
        if d not in curve.index:
            continue
        row = curve.loc[d]
        ok = row.notna().values
        if ok.sum() < 2:
            continue
        out[d] = np.interp(t, tenors[ok], row.values[ok])  # flat beyond 1M / 30Y
    return pd.Series(out, name="treasury_yield")


# --------------------------------------------------------------------------
# FINRA public bond data (the service behind finra.org's bond pages)
# --------------------------------------------------------------------------
FINRA_URL = ("https://services-dynarep.ddwa.finra.org/public/reporting/v2/data/group/"
             "FixedIncomeMarket/name")
FINRA_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/140.0.0.0 Safari/537.36"),
    "Accept": "application/json, text/plain, */*",
    "Content-Type": "application/json",
    "Origin": "https://www.finra.org",
    "Referer": "https://www.finra.org/finra-data/fixed-income/corp-and-agency/trade",
}
BOND_FIELDS = ["cusip", "issueSymbolIdentifier", "issuerName", "couponRate", "couponType",
               "maturityDate", "isCallable", "nextCallDate", "standardAndPoorsRating",
               "moodysRating", "lastSalePrice", "lastSaleYield", "lastTradeDate"]


class FinraTrace:
    """Minimal client for FINRA's public TRACE data service."""

    def __init__(self, base_url: str = FINRA_URL):
        import requests
        self.base = base_url
        self.s = requests.Session()
        # The first request hands out an XSRF token cookie that later requests must echo.
        self.s.get(f"{self.base}/CorporateAndAgencySecurities",
                   headers={"User-Agent": FINRA_HEADERS["User-Agent"],
                            "Accept": "application/json"}, timeout=60)
        self.token = self.s.cookies.get("XSRF-TOKEN")
        if not self.token:
            raise BondDataError("FINRA's data service didn't respond as expected (no session token). "
                     "Try again in a minute, or download the CSV by hand and use --corp-csv.")

    def query(self, dataset: str, payload: dict, page: int = 5000) -> list[dict]:
        import json
        import time
        rows, offset = [], 0
        while True:
            for attempt in range(3):
                r = self.s.post(f"{self.base}/{dataset}",
                                json={**payload, "offset": offset, "limit": page},
                                headers={**FINRA_HEADERS, "X-XSRF-TOKEN": self.token},
                                timeout=120)
                if r.status_code not in (502, 503, 524):
                    break
                time.sleep(0.5 * 2 ** attempt)
            if r.status_code != 200:
                raise BondDataError(f"FINRA returned HTTP {r.status_code} for {dataset}.")
            body = r.json()
            if body.get("status") != "success":
                raise BondDataError(f"FINRA rejected the request: {body.get('statusMessage') or body.get('status')}")
            ret = body.get("returnBody") or {}
            data = ret.get("data")
            batch = json.loads(data) if isinstance(data, str) and data.strip() else (data or [])
            rows.extend(batch)
            total = (ret.get("headers") or {}).get("Record-Total") or [len(rows)]
            offset += page
            if not batch or len(rows) >= int(total[0]) or offset >= int(total[0]):
                return rows


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def finra_search(trace: FinraTrace, issuer: str) -> pd.DataFrame:
    """Outstanding bonds whose issuer name contains every word of `issuer`."""
    words = [w for w in issuer.replace("%", " ").split() if w]
    payload = {
        "fields": BOND_FIELDS,
        "sortFields": ["maturityDate"],
        "multiFieldMatchFilters": [{"searchValue": w, "fuzzy": False, "synonym": False,
                                    "fields": [{"name": "issuerName", "boost": 1}]} for w in words],
        "orFilters": [{"compareFilters": [  # not yet matured (or perpetual)
            {"fieldName": "maturityDate", "fieldValue": date.today().isoformat(), "compareType": "GREATER"},
            {"fieldName": "maturityDate", "fieldValue": None, "compareType": "EQUAL"}]}],
    }
    return pd.DataFrame(trace.query("corporateAndAgencySecurities", payload))


def finra_bond_info(trace: FinraTrace, cusip: str) -> dict:
    rows = trace.query("corporateAndAgencySecurities",
                       {"fields": BOND_FIELDS,
                        "domainFilters": [{"fieldName": "cusip", "values": [cusip.upper()]}]})
    if not rows:
        raise BondDataError(f"FINRA has no corporate/agency bond with CUSIP {cusip}. "
                 "Check it with --search \"<company name>\".")
    return rows[0]


def finra_history(trace: FinraTrace, cusip: str, start: str, end: str) -> pd.DataFrame:
    """Daily closing (last trade) price and yield. Days with no trades are absent."""
    rows = trace.query("endOfDayPriceYield", {
        "fields": ["tradeDate", "cusip", "lastSalePrice", "lastSaleYield"],
        "domainFilters": [{"fieldName": "cusip", "values": [cusip.upper()]}],
        "dateRangeFilters": [{"fieldName": "tradeDate", "startDate": start, "endDate": end}],
        "sortFields": ["tradeDate"],
    })
    if not rows:
        raise BondDataError(f"FINRA reported no trades for {cusip} between {start} and {end}.")
    df = pd.DataFrame(rows)
    out = pd.DataFrame({"price": df["lastSalePrice"].map(_num).values,
                        "yield": df["lastSaleYield"].map(_num).values},
                       index=pd.to_datetime(df["tradeDate"]).dt.normalize())
    out.index.name = "date"
    return out[~out.index.duplicated(keep="last")].sort_index()


def print_search(df: pd.DataFrame, issuer: str, numbered: bool = False):
    if df.empty:
        print(f"No outstanding bonds found for '{issuer}'. Try a shorter name (e.g. 'Apple' "
              "not 'Apple Inc.'), or the legal issuer name.")
        return
    df = df.reset_index(drop=True)
    show = pd.DataFrame({
        **({"#": range(1, len(df) + 1)} if numbered else {}),
        "CUSIP": df.get("cusip"),
        "Issuer": df.get("issuerName", pd.Series(dtype=str)).astype(str).str[:28],
        "Coupon": df.get("couponRate").map(_num).map(lambda v: f"{v:.3f}%" if v == v else "-"),
        "Maturity": pd.to_datetime(df.get("maturityDate"), errors="coerce").dt.strftime("%Y-%m-%d"),
        "Callable": df.get("isCallable", pd.Series(["-"] * len(df))).fillna("-"),
        "Rating(S&P)": df.get("standardAndPoorsRating", pd.Series(["-"] * len(df))).fillna("-"),
        "Last yield": df.get("lastSaleYield").map(_num).map(lambda v: f"{v:.2f}%" if v == v else "-"),
        "Last trade": pd.to_datetime(df.get("lastTradeDate"), errors="coerce").dt.strftime("%Y-%m-%d"),
    })
    with pd.option_context("display.max_rows", 500, "display.width", 200):
        print(show.fillna("-").to_string(index=False))
    if not numbered:
        print(f"\n{len(show)} bonds. Chart one with:  python -m merton_dd.data.bonds --cusip <CUSIP>")


# --------------------------------------------------------------------------
# Picking a bond: by description, from a list, or by tenor
# --------------------------------------------------------------------------
def parse_bond_description(text: str):
    """'Apple 4.5 2034', 'Apple 4.5% 05/10/34', 'Apple 2034' -> (name, coupon, year, exact date)."""
    import re
    name, coupon, year, exact = [], None, None, None
    for tok in text.replace(",", " ").split():
        t = tok.rstrip("%")
        if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{2}(\d{2})?", t):           # 05/10/34 or 05/10/2034
            exact = pd.to_datetime(t, format="%m/%d/%y" if len(t.split("/")[-1]) == 2 else "%m/%d/%Y")
            year = exact.year
        elif re.fullmatch(r"(19|20)\d{2}", t):                           # 2034
            year = int(t)
        elif re.fullmatch(r"\d{2}", t) and coupon is not None:          # "4.5 34" -> 2034
            year = 2000 + int(t)
        elif re.fullmatch(r"\d+(\.\d+)?", t) and float(t) < 25:          # 4.5 (coupon)
            coupon = float(t)
        elif re.fullmatch(r"\d/\d{1,2}", t):                             # "4 1/2" -> 4.5
            from fractions import Fraction
            coupon = (coupon or 0) + float(Fraction(t))
        else:
            name.append(tok)
    return " ".join(name), coupon, year, exact


def filter_bonds(df: pd.DataFrame, coupon=None, year=None, exact=None) -> pd.DataFrame:
    out = df.copy()
    mat = pd.to_datetime(out.get("maturityDate"), errors="coerce")
    if coupon is not None:
        out = out[(out["couponRate"].map(_num) - coupon).abs() < 0.01]
        mat = mat[out.index]
    if exact is not None:
        out = out[mat == exact]
    elif year is not None:
        out = out[mat.dt.year == year]
    return out


def pick_by_tenor(df: pd.DataFrame, tenor: str) -> pd.Series:
    """The bond whose remaining maturity is closest to e.g. '10Y' or '6M'.
    Prefers bonds that traded in the last 30 days, so the history isn't empty."""
    t = tenor.strip().upper()
    years = float(t[:-1]) / (12 if t.endswith("M") else 1) if t[-1] in "YM" else float(t)
    d = df.copy()
    d["_mat"] = pd.to_datetime(d.get("maturityDate"), errors="coerce")
    d = d.dropna(subset=["_mat"])
    if d.empty:
        raise BondDataError("None of these bonds has a maturity date to compare.")
    d["_yrs"] = (d["_mat"] - pd.Timestamp.today()).dt.days / 365.25
    recent = pd.to_datetime(d.get("lastTradeDate"), errors="coerce") >= pd.Timestamp.today() - pd.Timedelta(days=30)
    pool = d[recent] if recent.any() else d
    best = pool.loc[(pool["_yrs"] - years).abs().idxmin()]
    print(f"  closest to {t}: {best.get('issuerName')} {_num(best.get('couponRate')):g}% due "
          f"{best['_mat'].date()} ({best['_yrs']:.1f} years left), CUSIP {best['cusip']}", file=sys.stderr)
    return best


def choose_from_list(df: pd.DataFrame, query: str) -> pd.Series | None:
    df = df.reset_index(drop=True)
    print_search(df, query, numbered=True)
    if not sys.stdin.isatty():
        print(f"\n{len(df)} bonds. Run in a terminal to pick one, or use --cusip <CUSIP>.")
        return None
    while True:
        ans = input(f"\nPick a bond to chart (1-{len(df)}), or press Enter to quit: ").strip()
        if not ans:
            return None
        if ans.isdigit() and 1 <= int(ans) <= len(df):
            return df.iloc[int(ans) - 1]
        print("  Not a number from the list.")


def resolve_bond(trace: FinraTrace, a) -> str | None:
    """Turn --search / --bond / --tenor into a CUSIP (or None if the user quit)."""
    if a.bond:
        name, coupon, year, exact = parse_bond_description(a.bond)
        if not name:
            sys.exit('Give the company name too, e.g. --bond "Apple 4.5 2034".')
        allb = finra_search(trace, name)
        if allb.empty:
            print_search(allb, name)
            sys.exit(1)
        matches = filter_bonds(allb, coupon, year, exact)
        if a.tenor and not matches.empty:
            return pick_by_tenor(matches, a.tenor)["cusip"]
        if len(matches) == 1:
            m = matches.iloc[0]
            print(f"  found: {m.get('issuerName')} {_num(m.get('couponRate')):g}% due "
                  f"{pd.Timestamp(m.get('maturityDate')).date()}, CUSIP {m['cusip']}", file=sys.stderr)
            return m["cusip"]
        if matches.empty:
            print(f"No {name} bond matched '{a.bond}'. Here are all of its outstanding bonds:\n")
            matches = allb
        else:
            print(f"{len(matches)} bonds match '{a.bond}':\n")
        pick = choose_from_list(matches, name)
        return None if pick is None else pick["cusip"]

    allb = finra_search(trace, a.search)
    if allb.empty:
        print_search(allb, a.search)
        sys.exit(1)
    if a.tenor:
        return pick_by_tenor(allb, a.tenor)["cusip"]
    pick = choose_from_list(allb, a.search)
    return None if pick is None else pick["cusip"]


# --------------------------------------------------------------------------
# Used by the main run (merton_dd.cli)
# --------------------------------------------------------------------------
_LEGAL_SUFFIXES = {"inc", "incorporated", "corp", "corporation", "co", "company", "ltd", "limited",
                   "plc", "llc", "lp", "sa", "nv", "ag", "the", "de", "group", "holdings", "holding"}


def search_name(company: str) -> str:
    """FINRA search words from an SEC company title: 'Apple Inc.' -> 'Apple',
    'Ford Motor Co' -> 'Ford Motor'. FINRA needs every word to match the issuer name,
    so legal suffixes and punctuation are dropped."""
    words = re.sub(r"[^\w\s&-]", " ", company).split()
    kept = [w for w in words if w.lower() not in _LEGAL_SUFFIXES]
    return " ".join(kept or words)


@dataclass
class Bond:
    cusip: str
    issuer: str
    coupon: float          # %, NaN if unknown
    maturity: pd.Timestamp

    @property
    def label(self) -> str:
        coupon = f"{self.coupon:g}% " if self.coupon == self.coupon else ""
        return f"{self.issuer} {coupon}{self.maturity:%Y-%m-%d}"


def bond_from_row(row) -> Bond:
    """A row of finra_search / finra_bond_info. Raises BondDataError for a perpetual bond."""
    maturity = pd.to_datetime(row.get("maturityDate"), errors="coerce")
    if pd.isna(maturity):
        raise BondDataError(f"FINRA has no maturity date for {row.get('cusip')} (perpetual?), "
                            "so it has no matching Treasury. Pick a bond with a maturity date.")
    return Bond(cusip=row["cusip"], issuer=str(row.get("issuerName") or row["cusip"]),
                coupon=_num(row.get("couponRate")), maturity=maturity)


def fetch_spread(bond: Bond, start: str, end: str, trace: FinraTrace | None = None):
    """
    Daily bond yield, matching-maturity Treasury yield (the G-spread benchmark)
    and spread in bp, from FINRA and FRED. Returns (DataFrame with corp_yield,
    treasury_yield, spread_bp indexed by date; benchmark label).
    """
    trace = trace or FinraTrace()
    history = finra_history(trace, bond.cusip, start, end)
    df, label = build_spread(history, bond.maturity, bond.coupon, "curve")
    if df.empty:
        raise BondDataError("No dates where both the bond and Treasury yields are known.")
    return df, label


# --------------------------------------------------------------------------
# Corporate bond data from your own CSV
# --------------------------------------------------------------------------
def _find_col(cols, keywords, override=None):
    if override:
        return override
    for c in cols:
        lc = c.lower()
        if any(k in lc for k in keywords):
            return c
    return None


def load_bond_csv(path, date_col=None, yield_col=None, price_col=None, volume_col=None):
    """Load trade-level or daily data and collapse to one observation per day.
    Returns DataFrame indexed by date with 'yield' and/or 'price' columns."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    dcol = _find_col(df.columns, ["date"], date_col)
    ycol = _find_col(df.columns, ["yield"], yield_col)
    pcol = _find_col(df.columns, ["price"], price_col)
    vcol = _find_col(df.columns, ["volume", "quantity", "qty", "size"], volume_col)
    if dcol is None:
        sys.exit(f"Couldn't find a date column in {path}. Columns: {list(df.columns)}. Use --date-col.")
    if ycol is None and pcol is None:
        sys.exit(f"Couldn't find a yield or price column in {path}. Use --yield-col or --price-col.")

    df["_date"] = pd.to_datetime(df[dcol]).dt.normalize()
    clean = lambda s: pd.to_numeric(s.astype(str).str.replace(r"[%,$\s]", "", regex=True), errors="coerce")
    out = pd.DataFrame(index=sorted(df["_date"].unique()))
    w = clean(df[vcol]).fillna(1.0) if vcol else pd.Series(1.0, index=df.index)

    for col, name in ((ycol, "yield"), (pcol, "price")):
        if col is None:
            continue
        v = clean(df[col])
        g = pd.DataFrame({"d": df["_date"], "v": v, "w": w}).dropna()
        # volume-weighted daily average across trades (equals the value itself for daily data)
        out[name] = g.groupby("d").apply(lambda x: np.average(x["v"], weights=x["w"]))
    out.index.name = "date"
    return out.dropna(how="all")


def ytm_from_price(clean_price, settle, maturity, coupon_pct, freq=2, face=100.0):
    """Yield to maturity (%, bond-equivalent) from a clean price. Street convention,
    actual-day accrual within the coupon period. Ignores calls (gives YTM, not YTW)."""
    settle, maturity = pd.Timestamp(settle), pd.Timestamp(maturity)
    if settle >= maturity:
        return np.nan
    months = 12 // freq
    # coupon schedule built backwards from maturity
    dates = [maturity]
    while dates[-1] > settle:
        dates.append(dates[-1] - pd.DateOffset(months=months))
    prev_cpn, dates = dates[-1], sorted(dates[:-1])
    period_days = (dates[0] - prev_cpn).days
    accrued_frac = (settle - prev_cpn).days / period_days
    c = coupon_pct / freq
    dirty = clean_price + c * accrued_frac
    n = len(dates)
    t = np.arange(n) + (1 - accrued_frac)  # periods to each cash flow
    cfs = np.full(n, c)
    cfs[-1] += face

    def pv(y):
        return np.sum(cfs / (1 + y / freq) ** t)

    lo, hi = -0.5, 2.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if pv(mid) > dirty:
            lo = mid
        else:
            hi = mid
    return 100 * (lo + hi) / 2


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def build_spread(bond: pd.DataFrame, maturity, coupon, benchmark, treasury_csv=None):
    maturity = pd.Timestamp(maturity)
    if "yield" not in bond:
        bond["yield"] = np.nan
    missing = bond["yield"].isna()
    if "price" in bond:
        missing &= bond["price"].notna()   # a NaN price would solve to a bogus -50% yield
        if coupon is None or coupon != coupon:
            if missing.any() and bond["yield"].isna().all():
                raise BondDataError("Data has prices but no yields; pass --coupon so yields can be computed.")
        else:  # fill days that have a price but no reported yield
            bond.loc[missing, "yield"] = [ytm_from_price(p, d, maturity, coupon)
                                          for d, p in bond.loc[missing, "price"].items()]
    bond = bond.dropna(subset=["yield"])
    if bond.empty:
        raise BondDataError("The bond has no usable yields or prices in this date range.")
    start, end = bond.index.min().strftime("%Y-%m-%d"), bond.index.max().strftime("%Y-%m-%d")

    if treasury_csv:
        tsy = load_bond_csv(treasury_csv)
        if "yield" not in tsy:
            raise BondDataError("Treasury CSV needs a yield column.")
        tsy_y, label = tsy["yield"], "Treasury (your CSV)"
    elif benchmark.lower() == "curve":
        curve = fetch_treasury_curve(start, end)
        remaining = pd.Series((maturity - bond.index).days / 365.25, index=bond.index)
        tsy_y, label = interpolate_curve(curve, remaining), "Treasury curve @ matching maturity"
    else:
        sid = TENOR_ALIASES.get(benchmark.upper())
        if not sid:
            raise BondDataError(f"Unknown benchmark {benchmark}. Use 'curve' or one of {list(TENOR_ALIASES)}.")
        tsy_y, label = fetch_fred_series(sid, start, end), f"{benchmark.upper()} Treasury (CMT)"

    df = pd.DataFrame({"corp_yield": bond["yield"]}).join(tsy_y.rename("treasury_yield"), how="inner")
    df["spread_bp"] = (df["corp_yield"] - df["treasury_yield"]) * 100
    return df, label


# --------------------------------------------------------------------------
# Terminal charts (Unicode braille dots: each character cell is 2x4 pixels)
# --------------------------------------------------------------------------
_USE_COLOR = sys.stdout.isatty() and not __import__("os").environ.get("NO_COLOR")
_COLORS = {"blue": "34", "yellow": "33", "red": "31", "gray": "90", "bold": "1"}
_DOT = {(0, 0): 0x01, (0, 1): 0x02, (0, 2): 0x04, (0, 3): 0x40,
        (1, 0): 0x08, (1, 1): 0x10, (1, 2): 0x20, (1, 3): 0x80}


def _c(text, color):
    return f"\033[{_COLORS[color]}m{text}\033[0m" if _USE_COLOR and color else text


def term_chart(series, title, yfmt="{:.2f}", height=14, width=None, hline=None):
    """Draw line chart(s) in the terminal.
    series: list of (label, pd.Series indexed by date, color). hline: (value, label)."""
    import shutil
    width = width or min(shutil.get_terminal_size((100, 30)).columns, 140)
    allv = pd.concat([s for _, s, _ in series]).dropna()
    if allv.empty:
        return
    lo, hi = allv.min(), allv.max()
    if hline:
        lo, hi = min(lo, hline[0]), max(hi, hline[0])
    pad = (hi - lo) * 0.05 or abs(hi) * 0.05 or 1
    lo, hi = lo - pad, hi + pad
    labels = [yfmt.format(lo + (hi - lo) * k / 4) for k in range(5)]
    lw = max(len(l) for l in labels) + 1
    cols = max(width - lw - 2, 20)
    pw, ph = cols * 2, height * 4
    t0, t1 = allv.index.min(), allv.index.max()
    span = max((t1 - t0).total_seconds(), 1)

    bits = [[0] * cols for _ in range(height)]
    color = [[None] * cols for _ in range(height)]

    def py(v):
        return int(round((hi - v) / (hi - lo) * (ph - 1)))

    def dot(x, y, col):
        if 0 <= x < pw and 0 <= y < ph:
            r, c = y // 4, x // 2
            bits[r][c] |= _DOT[(x % 2, y % 4)]
            color[r][c] = col

    if hline:  # dotted reference line, drawn first so data sits on top
        y = py(hline[0])
        for x in range(0, pw, 3):
            dot(x, y, "gray")

    for _, s, col in series:
        s = s.dropna()
        pts = [(int(round((t - t0).total_seconds() / span * (pw - 1))), py(v)) for t, v in s.items()]
        for (x0, y0), (x1, y1) in zip(pts, pts[1:] or pts):  # connect points (Bresenham)
            dx, dy = abs(x1 - x0), -abs(y1 - y0)
            sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
            err = dx + dy
            while True:
                dot(x0, y0, col)
                if (x0, y0) == (x1, y1):
                    break
                e2 = 2 * err
                if e2 >= dy:
                    err += dy; x0 += sx
                if e2 <= dx:
                    err += dx; y0 += sy

    print("\n" + _c(title, "bold"))
    label_rows = {int(round(k * (height - 1) / 4)): labels[4 - k] for k in range(5)}
    for r in range(height):
        line = "".join(_c(chr(0x2800 + bits[r][c]), color[r][c]) if bits[r][c] else " "
                       for c in range(cols))
        print(f"{label_rows.get(r, ''):>{lw}} ┤{line}" if r in label_rows else f"{'':>{lw}} │{line}")
    print(f"{'':>{lw}} └{'─' * cols}")
    mid = t0 + (t1 - t0) / 2
    d0, dm, d1 = (t.strftime("%Y-%m-%d") for t in (t0, mid, t1))
    gap = cols - len(d0) - len(dm) - len(d1)
    print(f"{'':>{lw}}  {d0}{' ' * (gap // 2)}{dm}{' ' * (gap - gap // 2)}{d1}")
    legend = [f"{_c('━━', col)} {lab}" for lab, _, col in series]
    if hline:
        legend.append(f"{_c('┄┄', 'gray')} {hline[1]}")
    print(f"{'':>{lw}}  " + "   ".join(legend))


def show_results(df, name, tsy_label, recent=10):
    s = df["spread_bp"]
    term_chart([(name, df["corp_yield"], "blue"), (tsy_label, df["treasury_yield"], "yellow")],
               "Yields (%)", yfmt="{:.2f}%", height=12)
    term_chart([("Spread", s, "red")], f"{name}: spread over Treasuries (bp)",
               yfmt="{:.0f}", height=14, hline=(s.mean(), f"mean {s.mean():.0f} bp"))

    print("\n" + _c("Summary", "bold"))
    print(f"  {df.index.min().date()} to {df.index.max().date()}, {len(df)} trading days")
    print(f"  latest {s.iloc[-1]:.0f} bp | mean {s.mean():.0f} | min {s.min():.0f} "
          f"({s.idxmin().date()}) | max {s.max():.0f} ({s.idxmax().date()})")
    for label, days in (("1 month", 30), ("3 months", 91), ("1 year", 365)):
        past = s[s.index <= s.index[-1] - pd.Timedelta(days=days)]
        if not past.empty:
            chg = s.iloc[-1] - past.iloc[-1]
            print(f"  change over {label:<8} {chg:+.0f} bp")

    print("\n" + _c(f"Last {min(recent, len(df))} trading days", "bold"))
    print(f"  {'date':<12}{'bond':>9}{'treasury':>10}{'spread':>9}")
    for d, row in df.tail(recent).iterrows():
        print(f"  {d.strftime('%Y-%m-%d'):<12}{row['corp_yield']:>8.2f}%{row['treasury_yield']:>9.2f}%"
              f"{row['spread_bp']:>6.0f} bp")


def demo_data():
    """Synthetic bond + curve so the tool can be tried offline."""
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2025-01-02", "2026-10-16")
    n = len(idx)
    level = 4.2 + np.cumsum(rng.normal(0, 0.03, n))
    curve = pd.DataFrame({t: level + 0.08 * np.log1p(t) for t in FRED_SERIES.values()}, index=idx)
    maturity = pd.Timestamp("2034-05-10")
    rem = pd.Series((maturity - idx).days / 365.25, index=idx)
    tsy = interpolate_curve(curve, rem)
    spread = 0.95 + 0.25 * np.sin(np.linspace(0, 6, n)) + np.cumsum(rng.normal(0, 0.01, n))
    bond = pd.DataFrame({"yield": tsy.values + spread}, index=idx)
    df = pd.DataFrame({"corp_yield": bond["yield"], "treasury_yield": tsy})
    df["spread_bp"] = (df["corp_yield"] - df["treasury_yield"]) * 100
    return df


def main():
    try:
        _main()
    except BondDataError as e:
        sys.exit(str(e))


def _main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--search", metavar="COMPANY", help="List a company's bonds and pick one to chart")
    ap.add_argument("--bond", metavar="DESC", help='Describe the bond, e.g. "Apple 4.5 2034" or "Apple 4.5 05/10/34"')
    ap.add_argument("--tenor", help="With --search/--bond: pick the bond closest to this maturity, e.g. 10Y, 5Y, 18M")
    ap.add_argument("--cusip", help="Chart the bond with this CUSIP")
    ap.add_argument("--start", help="First date, YYYY-MM-DD (default: 2 years ago)")
    ap.add_argument("--end", help="Last date, YYYY-MM-DD (default: today)")
    ap.add_argument("--corp-csv", help="Use your own CSV of the bond's trades/prices/yields instead")
    ap.add_argument("--maturity", help="Bond maturity date, YYYY-MM-DD (filled in automatically with --cusip)")
    ap.add_argument("--coupon", type=float, help="Annual coupon %% (filled in automatically with --cusip)")
    ap.add_argument("--name", help="Label for the chart (default: issuer, coupon and maturity)")
    ap.add_argument("--benchmark", default="curve", help="'curve' (default) or a tenor like 5Y, 10Y")
    ap.add_argument("--treasury-csv", help="Optional: yield history of a specific Treasury issue")
    ap.add_argument("--date-col"); ap.add_argument("--yield-col")
    ap.add_argument("--price-col"); ap.add_argument("--volume-col")
    ap.add_argument("--save", action="store_true", help="Also save the daily numbers to a CSV")
    ap.add_argument("--out", default="spread", help="CSV file prefix used with --save")
    ap.add_argument("--demo", action="store_true", help="Run on synthetic data")
    a = ap.parse_args()

    trace = None
    if a.search or a.bond:
        trace = FinraTrace()
        a.cusip = resolve_bond(trace, a)
        if a.cusip is None:
            return

    if a.demo:
        df, label, name = demo_data(), "Treasury curve @ matching maturity", "DEMO Corp 4.5% 2034"
    else:
        if a.cusip:
            trace = trace or FinraTrace()
            info = finra_bond_info(trace, a.cusip)
            maturity = a.maturity or info.get("maturityDate")
            coupon = a.coupon if a.coupon is not None else _num(info.get("couponRate"))
            if not maturity:
                sys.exit("FINRA has no maturity date for this bond (perpetual?). Pass --maturity.")
            maturity = pd.Timestamp(maturity).strftime("%Y-%m-%d")
            end = a.end or date.today().isoformat()
            start = a.start or (pd.Timestamp(end) - pd.DateOffset(years=2)).strftime("%Y-%m-%d")
            print(f"  {info.get('issuerName')}  {coupon}%  due {maturity}  "
                  f"(callable: {info.get('isCallable', '?')})", file=sys.stderr)
            print(f"  downloading daily prices/yields {start} to {end} from FINRA...", file=sys.stderr)
            bond = finra_history(trace, a.cusip, start, end)
            if a.save:
                bond.to_csv(f"{a.out}_bond_raw.csv", float_format="%.4f")
            default_name = f"{info.get('issuerName', a.cusip)} {coupon:g}% {maturity[:4]}"
        else:
            if not (a.corp_csv and a.maturity):
                ap.error('use --search COMPANY, --bond "Apple 4.5 2034", --cusip CUSIP, '
                         "or --corp-csv with --maturity (or --demo)")
            bond = load_bond_csv(a.corp_csv, a.date_col, a.yield_col, a.price_col, a.volume_col)
            maturity, coupon, default_name = a.maturity, a.coupon, "Corporate bond"
        df, label = build_spread(bond, maturity, coupon, a.benchmark, a.treasury_csv)
        name = a.name or default_name
        if df.empty:
            sys.exit("No overlapping dates between the bond data and Treasury data.")

    show_results(df, name, label)
    if a.save:
        df.to_csv(f"{a.out}.csv", float_format="%.4f")
        print(f"\nSaved daily data -> {a.out}.csv")


if __name__ == "__main__":
    main()
