# gpu_price_tracker.py
# ------------------------------------------------------------
# GPU Price Tracker (H200 / Blackwell: B200, GB200, NVL72)
# - MVP: RunPod Pods($/hr) + RunPod Serverless($/sec) + DuckDB + Streamlit
# - v1 : Vast API offers -> per-GPU $/hr "market median" time-series
# - Added: Blackwell mapping layer (B200 / GB200 / GB200_NVL72 / GB300_NVL72)
# ------------------------------------------------------------

from __future__ import annotations

import os
import sys
import json
import time
import re
import argparse
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import requests
import pandas as pd
import duckdb
from bs4 import BeautifulSoup

# Streamlit/plotly are only required for dashboard mode
DASHBOARD_MODE = True
try:
    import streamlit as st
    import plotly.express as px
except Exception:
    DASHBOARD_MODE = False

# -------------------------
# Config
# -------------------------
RUNPOD_PODS_URL = "https://www.runpod.io/gpu-pricing"
RUNPOD_SERVERLESS_URL = "https://docs.runpod.io/serverless/pricing"
VAST_OFFERS_URL = "https://console.vast.ai/api/v0/bundles/"  # POST

# Streamlit Cloud: use /tmp for writable storage (ephemeral)
# Local: use current directory
import tempfile
import subprocess
from pathlib import Path

_default_db = os.path.join(tempfile.gettempdir(), "gpu_prices.duckdb") if os.getenv("STREAMLIT_CLOUD") else "gpu_prices.duckdb"
DB_PATH = os.getenv("GPU_TRACKER_DB", _default_db)
DEFAULT_TIMEOUT = 25

# GitHub CSV storage for persistent data
SCRIPT_DIR = Path(__file__).parent
DATA_DIR = SCRIPT_DIR / "data"
RENTAL_CSV = DATA_DIR / "rental_prices.csv"
PURCHASE_CSV = DATA_DIR / "purchase_prices.csv"
HISTORICAL_CSV = DATA_DIR / "historical_prices.csv"
HISTORICAL_PURCHASE_CSV = DATA_DIR / "historical_purchase_prices.csv"
GITHUB_REPO_URL = "https://github.com/dnflsfud/gpu-price-tracker.git"
GITHUB_RAW_BASE = "https://raw.githubusercontent.com/dnflsfud/gpu-price-tracker/main/data"

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)

DDL = """
CREATE TABLE IF NOT EXISTS price_ticks (
    ts_utc      TIMESTAMP,
    source      VARCHAR,
    market      VARCHAR,
    gpu_model   VARCHAR,   -- canonical SKU (e.g., H200, B200, GB200_NVL72)
    metric      VARCHAR,   -- e.g., on_demand, active, flex, median_per_gpu, offer_per_gpu, on_demand_per_rack
    unit        VARCHAR,   -- usd_per_hour, usd_per_second
    price_usd   DOUBLE,
    vram_gb     INTEGER,
    region      VARCHAR,
    extra_json  VARCHAR
);
CREATE TABLE IF NOT EXISTS purchase_prices (
    ts_utc      TIMESTAMP,
    source      VARCHAR,
    gpu_model   VARCHAR,
    price_usd   DOUBLE,
    currency    VARCHAR,
    notes       VARCHAR
);
"""

# -------------------------
# Blackwell/Model mapping layer
# -------------------------
# Canonical SKUs that the UI can select
SUPPORTED_SKUS = [
    "H200",
    "B200",
    "GB200",
    "GB200_NVL72",
    "GB300_NVL72",
]

SKU_INFO: Dict[str, Dict[str, Any]] = {
    "H200":        {"kind": "gpu",  "gpu_count": 1,  "vram_gb": 141},
    "B200":        {"kind": "gpu",  "gpu_count": 1,  "vram_gb": 180},   # typical B200; may vary
    "GB200":       {"kind": "gpu",  "gpu_count": 1,  "vram_gb": None},  # "GB200" may appear as system label; treat as GPU-ish
    "GB200_NVL72": {"kind": "rack", "gpu_count": 72, "vram_gb": None},
    "GB300_NVL72": {"kind": "rack", "gpu_count": 72, "vram_gb": None},
}

# -------------------------
# Purchase price sources (auto)
# -------------------------
PURCHASE_SOURCES_DEFAULT: List[Dict[str, Any]] = [
    {
        "name": "CDW - NVIDIA H200 NVL (Cisco)",
        "sku": "H200",
        "url": "https://www.cdw.com/product/nvidia-h200-nvl-gpu-computing-processor-h200-nvl-141-gb/9035064",
        "strategy": "min",
        "currency": "USD",
    },
    {
        "name": "CDW - HPE H200 NVL accelerator",
        "sku": "H200",
        "url": "https://www.cdw.com/product/hpe-h200-nvl-141gb-pcie-accelerator/8299396",
        "strategy": "min",
        "currency": "USD",
    },
    {
        "name": "CDW - PNY H200 NVL data center GPU",
        "sku": "H200",
        "url": "https://www.cdw.com/product/pny-h200-nvl-data-center-gpu/8418524",
        "strategy": "min",
        "currency": "USD",
    },
    {
        "name": "BLT - NVIDIA DGX B200 (8x 180GB) system",
        "sku": "B200",
        "url": "https://www.shopblt.com/item/nvidia-dgx-dgxb-g1440p2ini36-b200-8x-180gb/dvd6_dgxbg1440p2ini36.html",
        "alt_url": "https://r.jina.ai/http://www.shopblt.com/item/nvidia-dgx-dgxb-g1440p2ini36-b200-8x-180gb/dvd6_dgxbg1440p2ini36.html",
        "strategy": "first",
        "currency": "USD",
        "price_regex": r"Your Price:.*?\$\s*([0-9,]+(?:\.[0-9]+)?)",
        "regex_flags": "is",
        "price_scope": "system",
        "gpu_count": 8,
        "notes": "DGX B200 system price; includes bundled support term.",
    },
    {
        "name": "BLT - NVIDIA DGX GB200 NVL72 rack",
        "sku": "GB200_NVL72",
        "url": "https://www.shopblt.com/item/0072fp2edi48-4yr-cx7-dgx-dgxg-edu-gb200/dvd6_dgxg0072fp2edi48.html",
        "alt_url": "https://r.jina.ai/http://www.shopblt.com/item/0072fp2edi48-4yr-cx7-dgx-dgxg-edu-gb200/dvd6_dgxg0072fp2edi48.html",
        "strategy": "first",
        "currency": "USD",
        "price_regex": r"Your Price:.*?\$\s*([0-9,]+(?:\.[0-9]+)?)",
        "regex_flags": "is",
        "price_scope": "rack",
        "gpu_count": 72,
        "notes": "Rack-scale system price; per-GPU normalized for charting.",
    },
]

PURCHASE_SOURCES_PATH = os.getenv(
    "GPU_PURCHASE_SOURCES",
    os.path.join(os.path.dirname(__file__), "purchase_sources.json"),
)

# -------------------------
# Rental price sources (auto)
# -------------------------
RENTAL_SOURCES_DEFAULT: List[Dict[str, Any]] = [
    {
        "name": "Genesis Cloud - B200 on-demand",
        "sku": "B200",
        "url": "https://www.genesiscloud.com/products/nvidia-hgx-b200",
        "market": "genesis",
        "metric": "on_demand",
        "unit": "usd_per_hour",
        "strategy": "first",
        "price_regex": r"\$\s*[^0-9]*([0-9]+(?:\.[0-9]+)?)\s*/\s*h\s*On-demand",
        "regex_flags": "i",
    },
    {
        "name": "RunPod - B200 secure",
        "sku": "B200",
        "url": "https://www.runpod.io/gpu-models/b200",
        "market": "runpod_model",
        "metric": "secure",
        "unit": "usd_per_hour",
        "strategy": "first",
        "price_regex": r"Secure Cloud\s*\$\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*hr",
        "regex_flags": "i",
    },
    {
        "name": "RunPod - B200 community",
        "sku": "B200",
        "url": "https://www.runpod.io/gpu-models/b200",
        "market": "runpod_model",
        "metric": "community",
        "unit": "usd_per_hour",
        "strategy": "first",
        "price_regex": r"Community Cloud\s*\$\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*hr",
        "regex_flags": "i",
    },
    {
        "name": "Nebius - HGX B200",
        "sku": "B200",
        "url": "https://nebius.com/prices",
        "market": "nebius",
        "metric": "on_demand",
        "unit": "usd_per_hour",
        "strategy": "first",
        "price_regex": r"NVIDIA HGX B200.*?\$\s*([0-9]+(?:\.[0-9]+)?)",
        "regex_flags": "is",
    },
]

RENTAL_SOURCES_PATH = os.getenv(
    "GPU_RENTAL_SOURCES",
    os.path.join(os.path.dirname(__file__), "rental_sources.json"),
)

# Regex rules to map raw text -> canonical SKU
# Order matters: more specific first
RAW_TO_SKU_RULES: List[Tuple[re.Pattern, str]] = [
    (re.compile(r"\bGB300\b.*\bNVL\s*72\b", re.IGNORECASE), "GB300_NVL72"),
    (re.compile(r"\bGB200\b.*\bNVL\s*72\b", re.IGNORECASE), "GB200_NVL72"),
    (re.compile(r"\bNVL\s*72\b.*\bGB300\b", re.IGNORECASE), "GB300_NVL72"),
    (re.compile(r"\bNVL\s*72\b.*\bGB200\b", re.IGNORECASE), "GB200_NVL72"),
    (re.compile(r"\bGB300\b", re.IGNORECASE), "GB300_NVL72"),  # if "GB300" appears alone, assume NVL72 (best-effort)
    (re.compile(r"\bGB200\b", re.IGNORECASE), "GB200"),        # "GB200" alone (best-effort)
    (re.compile(r"\bB200\b", re.IGNORECASE), "B200"),
    (re.compile(r"\bH200\b", re.IGNORECASE), "H200"),
]

def map_raw_name_to_sku(raw_name: str) -> Optional[str]:
    if not raw_name:
        return None
    for pat, sku in RAW_TO_SKU_RULES:
        if pat.search(raw_name):
            return sku
    return None

def is_rack_sku(sku: str) -> bool:
    return SKU_INFO.get(sku, {}).get("kind") == "rack"

def sku_gpu_count(sku: str) -> int:
    return int(SKU_INFO.get(sku, {}).get("gpu_count") or 1)

def sku_vram(sku: str) -> Optional[int]:
    v = SKU_INFO.get(sku, {}).get("vram_gb")
    return int(v) if isinstance(v, int) else None

# Vast GPU name aliases (best-effort; may vary)
VAST_SKU_ALIASES = {
    "H200": ["H200", "NVIDIA H200", "H200 SXM", "H200 PCIe", "H200 PRO"],
    "B200": ["B200", "NVIDIA B200", "B200 SXM", "B200 PCIe"],
    "GB200": ["GB200", "NVIDIA GB200", "GB200 Grace Blackwell"],
    "GB200_NVL72": ["GB200 NVL72", "NVL72", "GB200-NVL72", "GB200 NVL 72"],
    "GB300_NVL72": ["GB300 NVL72", "NVL72", "GB300-NVL72", "GB300 NVL 72"],
}

# -------------------------
# Helpers
# -------------------------
def now_utc() -> datetime:
    return datetime.now(timezone.utc)

def safe_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        if isinstance(x, (int, float)):
            return float(x)
        s = str(x).replace(",", "")
        m = re.search(r"[-+]?\d*\.\d+|\d+", s)
        return float(m.group(0)) if m else None
    except Exception:
        return None

def extract_prices_from_text(text: str) -> List[float]:
    if not text:
        return []
    prices = []
    for m in re.finditer(r"\$\s*([0-9][0-9,]*(?:\.\d+)?)", text):
        val = safe_float(m.group(1))
        if val is not None:
            prices.append(float(val))
    return prices

def http_get(url: str, timeout: int = DEFAULT_TIMEOUT, use_default_ua: bool = False) -> str:
    headers = None if use_default_ua else {"User-Agent": USER_AGENT}
    r = requests.get(url, headers=headers, timeout=timeout)
    r.raise_for_status()
    return r.text

def duckdb_conn() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(DB_PATH)
    con.execute(DDL)
    return con

def insert_ticks(rows: List[Dict[str, Any]]) -> int:
    if not rows:
        return 0
    con = duckdb_conn()
    df = pd.DataFrame(rows)
    cols = ["ts_utc","source","market","gpu_model","metric","unit","price_usd","vram_gb","region","extra_json"]
    for c in cols:
        if c not in df.columns:
            df[c] = None
    con.register("df", df[cols])
    con.execute("INSERT INTO price_ticks SELECT * FROM df")
    return len(df)

def insert_purchase_rows(rows: List[Dict[str, Any]]) -> int:
    if not rows:
        return 0
    con = duckdb_conn()
    df = pd.DataFrame(rows)
    cols = ["ts_utc", "source", "gpu_model", "price_usd", "currency", "notes"]
    for c in cols:
        if c not in df.columns:
            df[c] = None
    con.register("df", df[cols])
    con.execute("INSERT INTO purchase_prices SELECT * FROM df")
    return len(df)

def load_ticks(
    gpu_model: str,
    markets: List[str],
    lookback_hours: int = 168
) -> pd.DataFrame:
    con = duckdb_conn()
    markets_list = ",".join([f"'{m}'" for m in markets]) if markets else ""
    q = f"""
        SELECT *
        FROM price_ticks
        WHERE gpu_model = ?
          AND ts_utc > now() - INTERVAL {int(lookback_hours)} HOUR
          {"AND market IN (" + markets_list + ")" if markets_list else ""}
        ORDER BY ts_utc ASC
    """
    return con.execute(q, [gpu_model]).df()

def latest_by_metric(gpu_model: str) -> pd.DataFrame:
    con = duckdb_conn()
    q = """
      SELECT *
      FROM (
        SELECT *,
               row_number() OVER (PARTITION BY gpu_model, market, metric ORDER BY ts_utc DESC) AS rn
        FROM price_ticks
        WHERE gpu_model = ?
      )
      WHERE rn = 1
      ORDER BY market, metric
    """
    return con.execute(q, [gpu_model]).df()

def insert_purchase_price(gpu_model: str, price_usd: float, source: str = "manual", notes: str = "") -> None:
    con = duckdb_conn()
    con.execute(
        "INSERT INTO purchase_prices VALUES (?, ?, ?, ?, ?, ?)",
        [now_utc(), source, gpu_model, float(price_usd), "USD", notes],
    )

def latest_purchase_price(gpu_model: str) -> pd.DataFrame:
    con = duckdb_conn()
    q = """
      SELECT *
      FROM purchase_prices
      WHERE gpu_model = ?
      ORDER BY ts_utc DESC
      LIMIT 1
    """
    return con.execute(q, [gpu_model]).df()

def load_purchase_prices(gpu_model: str, lookback_hours: int = 24 * 365) -> pd.DataFrame:
    con = duckdb_conn()
    q = f"""
        SELECT *
        FROM purchase_prices
        WHERE gpu_model = ?
          AND ts_utc > now() - INTERVAL {int(lookback_hours)} HOUR
        ORDER BY ts_utc ASC
    """
    return con.execute(q, [gpu_model]).df()

# -------------------------
# CSV-based persistent storage (GitHub)
# -------------------------
def ensure_data_dir():
    """Ensure data directory exists."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

def append_rental_to_csv(rows: List[Dict[str, Any]]) -> int:
    """Append rental price rows to CSV file."""
    if not rows:
        return 0
    ensure_data_dir()
    df = pd.DataFrame(rows)
    cols = ["ts_utc", "source", "market", "gpu_model", "metric", "unit", "price_usd", "vram_gb", "region", "extra_json"]
    for c in cols:
        if c not in df.columns:
            df[c] = None
    df = df[cols]

    # Append to CSV (create with header if not exists)
    file_exists = RENTAL_CSV.exists()
    df.to_csv(RENTAL_CSV, mode='a', header=not file_exists, index=False)
    return len(df)

def append_purchase_to_csv(rows: List[Dict[str, Any]]) -> int:
    """Append purchase price rows to CSV file."""
    if not rows:
        return 0
    ensure_data_dir()
    df = pd.DataFrame(rows)
    cols = ["ts_utc", "source", "gpu_model", "price_usd", "currency", "notes"]
    for c in cols:
        if c not in df.columns:
            df[c] = None
    df = df[cols]

    file_exists = PURCHASE_CSV.exists()
    df.to_csv(PURCHASE_CSV, mode='a', header=not file_exists, index=False)
    return len(df)

def load_rental_from_csv(gpu_model: Optional[str] = None, lookback_hours: int = 24 * 365, include_historical: bool = True) -> pd.DataFrame:
    """Load rental prices from CSV (local or GitHub), including historical research data."""
    dfs = []

    # Load historical data first (research-based estimates)
    if include_historical:
        if HISTORICAL_CSV.exists():
            try:
                df_hist = pd.read_csv(HISTORICAL_CSV)
                dfs.append(df_hist)
            except Exception:
                pass
        elif os.getenv("STREAMLIT_CLOUD"):
            try:
                url = f"{GITHUB_RAW_BASE}/historical_prices.csv"
                df_hist = pd.read_csv(url)
                dfs.append(df_hist)
            except Exception:
                pass

    # Load collected rental data
    if RENTAL_CSV.exists():
        try:
            df_rental = pd.read_csv(RENTAL_CSV)
            dfs.append(df_rental)
        except Exception:
            pass
    elif os.getenv("STREAMLIT_CLOUD"):
        try:
            url = f"{GITHUB_RAW_BASE}/rental_prices.csv"
            df_rental = pd.read_csv(url)
            dfs.append(df_rental)
        except Exception:
            pass

    if not dfs:
        return pd.DataFrame()

    df = pd.concat(dfs, ignore_index=True)

    # Convert and filter
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], errors='coerce')
    cutoff = pd.Timestamp.now(tz='UTC') - pd.Timedelta(hours=lookback_hours)
    df = df[df["ts_utc"] >= cutoff]

    if gpu_model:
        df = df[df["gpu_model"] == gpu_model]

    return df.sort_values("ts_utc")

def load_purchase_from_csv(gpu_model: Optional[str] = None, lookback_hours: int = 24 * 365, include_historical: bool = True) -> pd.DataFrame:
    """Load purchase prices from CSV (local or GitHub), including historical research data."""
    dfs = []

    # Load historical purchase data first (research-based estimates)
    if include_historical:
        if HISTORICAL_PURCHASE_CSV.exists():
            try:
                df_hist = pd.read_csv(HISTORICAL_PURCHASE_CSV)
                dfs.append(df_hist)
            except Exception:
                pass
        elif os.getenv("STREAMLIT_CLOUD"):
            try:
                url = f"{GITHUB_RAW_BASE}/historical_purchase_prices.csv"
                df_hist = pd.read_csv(url)
                dfs.append(df_hist)
            except Exception:
                pass

    # Load collected purchase data
    if PURCHASE_CSV.exists():
        try:
            df_purchase = pd.read_csv(PURCHASE_CSV)
            dfs.append(df_purchase)
        except Exception:
            pass
    elif os.getenv("STREAMLIT_CLOUD"):
        try:
            url = f"{GITHUB_RAW_BASE}/purchase_prices.csv"
            df_purchase = pd.read_csv(url)
            dfs.append(df_purchase)
        except Exception:
            pass

    if not dfs:
        return pd.DataFrame()

    df = pd.concat(dfs, ignore_index=True)

    df["ts_utc"] = pd.to_datetime(df["ts_utc"], errors='coerce')
    cutoff = pd.Timestamp.now(tz='UTC') - pd.Timedelta(hours=lookback_hours)
    df = df[df["ts_utc"] >= cutoff]

    if gpu_model:
        df = df[df["gpu_model"] == gpu_model]

    return df.sort_values("ts_utc")

def push_to_github(commit_msg: str = "Update price data") -> Tuple[bool, str]:
    """Push data folder to GitHub."""
    try:
        os.chdir(SCRIPT_DIR)

        # Check if git repo exists
        if not (SCRIPT_DIR / ".git").exists():
            return False, "Not a git repository"

        # Add data folder
        subprocess.run(["git", "add", "data/"], check=True, capture_output=True)

        # Check if there are changes to commit
        result = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
        if not result.stdout.strip():
            return True, "No changes to commit"

        # Commit
        subprocess.run(
            ["git", "commit", "-m", commit_msg],
            check=True,
            capture_output=True
        )

        # Push
        subprocess.run(["git", "push"], check=True, capture_output=True)

        return True, "Successfully pushed to GitHub"
    except subprocess.CalledProcessError as e:
        return False, f"Git error: {e.stderr.decode() if e.stderr else str(e)}"
    except Exception as e:
        return False, f"Error: {str(e)}"

def load_combined_rental_data(gpu_model: str, markets: List[str], lookback_hours: int = 168) -> pd.DataFrame:
    """Load rental data from both DuckDB and CSV, deduplicated."""
    dfs = []

    # Load from DuckDB (local session data)
    try:
        df_db = load_ticks(gpu_model, markets, lookback_hours)
        if not df_db.empty:
            dfs.append(df_db)
    except Exception:
        pass

    # Load from CSV (persistent historical data)
    try:
        df_csv = load_rental_from_csv(gpu_model, lookback_hours)
        if not df_csv.empty:
            if markets:
                df_csv = df_csv[df_csv["market"].isin(markets)]
            dfs.append(df_csv)
    except Exception:
        pass

    if not dfs:
        return pd.DataFrame()

    # Combine and deduplicate
    combined = pd.concat(dfs, ignore_index=True)
    combined["ts_utc"] = pd.to_datetime(combined["ts_utc"], errors='coerce')

    # Remove duplicates based on timestamp, market, metric
    combined = combined.drop_duplicates(subset=["ts_utc", "market", "metric", "gpu_model"], keep="last")
    return combined.sort_values("ts_utc")

def load_combined_purchase_data(gpu_model: str, lookback_hours: int = 24 * 365) -> pd.DataFrame:
    """Load purchase data from both DuckDB and CSV, deduplicated."""
    dfs = []

    try:
        df_db = load_purchase_prices(gpu_model, lookback_hours)
        if not df_db.empty:
            dfs.append(df_db)
    except Exception:
        pass

    try:
        df_csv = load_purchase_from_csv(gpu_model, lookback_hours)
        if not df_csv.empty:
            dfs.append(df_csv)
    except Exception:
        pass

    if not dfs:
        return pd.DataFrame()

    combined = pd.concat(dfs, ignore_index=True)
    combined["ts_utc"] = pd.to_datetime(combined["ts_utc"], errors='coerce')
    combined = combined.drop_duplicates(subset=["ts_utc", "source", "gpu_model"], keep="last")
    return combined.sort_values("ts_utc")

def load_purchase_sources() -> List[Dict[str, Any]]:
    try:
        if PURCHASE_SOURCES_PATH and os.path.exists(PURCHASE_SOURCES_PATH):
            with open(PURCHASE_SOURCES_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and "sources" in data and isinstance(data["sources"], list):
                return data["sources"]
            if isinstance(data, list):
                return data
    except Exception:
        pass
    return PURCHASE_SOURCES_DEFAULT

def load_rental_sources() -> List[Dict[str, Any]]:
    try:
        if RENTAL_SOURCES_PATH and os.path.exists(RENTAL_SOURCES_PATH):
            with open(RENTAL_SOURCES_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and "sources" in data and isinstance(data["sources"], list):
                return data["sources"]
            if isinstance(data, list):
                return data
    except Exception:
        pass
    return RENTAL_SOURCES_DEFAULT

def choose_price(prices: List[float], strategy: str = "min") -> Optional[float]:
    if not prices:
        return None
    if strategy == "max":
        return float(max(prices))
    if strategy == "first":
        return float(prices[0])
    return float(min(prices))

def _parse_regex_flags(flag_str: str) -> int:
    flags = 0
    if not flag_str:
        return flags
    if "i" in flag_str:
        flags |= re.IGNORECASE
    if "s" in flag_str:
        flags |= re.DOTALL
    if "m" in flag_str:
        flags |= re.MULTILINE
    return flags

def fetch_purchase_price_from_source(source: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    name = str(source.get("name") or source.get("source") or "purchase_source")
    sku = str(source.get("sku") or "").strip()
    url = str(source.get("url") or "").strip()
    if source.get("enabled") is False:
        return None, f"{name}: disabled"
    if not sku or sku not in SUPPORTED_SKUS:
        return None, f"{name}: invalid or unsupported sku '{sku}'"
    if not url:
        return None, f"{name}: missing url"

    strategy = str(source.get("strategy") or "min").lower()
    currency = str(source.get("currency") or "USD").upper()
    ts = now_utc()

    try:
        html = http_get(url)
    except Exception as e:
        alt_url = str(source.get("alt_url") or "").strip()
        if alt_url:
            try:
                html = http_get(alt_url, use_default_ua=True)
            except Exception as e2:
                return None, f"{name}: fetch failed: {e} | alt failed: {e2}"
        else:
            return None, f"{name}: fetch failed: {e}"

    # Extract prices from full text; optionally use custom regex
    try:
        custom_regex = source.get("price_regex")
        regex_flags = _parse_regex_flags(str(source.get("regex_flags") or "i"))
        regex_on = str(source.get("regex_on") or "text").lower()
        soup = BeautifulSoup(html, "html.parser")
        text = " ".join(soup.get_text(" ", strip=True).split())
        target = html if regex_on == "html" else text
        if custom_regex:
            prices = []
            for m in re.finditer(custom_regex, target, flags=regex_flags):
                val = safe_float(m.group(1) if m.groups() else m.group(0))
                if val is not None:
                    prices.append(float(val))
        else:
            prices = extract_prices_from_text(text)
    except Exception as e:
        return None, f"{name}: parse failed: {e}"

    if not prices:
        return None, f"{name}: no prices found on page"

    chosen = choose_price(prices, strategy=strategy)
    if chosen is None:
        return None, f"{name}: price selection failed"

    price_scope = str(source.get("price_scope") or "per_gpu").lower()
    gpu_count = int(source.get("gpu_count") or 1)
    total_price = float(chosen)
    per_gpu_price = total_price
    if price_scope in {"system", "rack"} and gpu_count > 0:
        per_gpu_price = total_price / float(gpu_count)

    notes = {
        "url": url,
        "prices_found": prices[:10],
        "strategy": strategy,
        "price_scope": price_scope,
        "gpu_count": gpu_count,
        "total_price_usd": total_price,
        "notes": source.get("notes") or "",
    }
    row = {
        "ts_utc": ts,
        "source": name,
        "gpu_model": sku,
        "price_usd": float(per_gpu_price),
        "currency": currency,
        "notes": json.dumps(notes),
    }
    return row, None

def fetch_rental_price_from_source(source: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    name = str(source.get("name") or source.get("source") or "rental_source")
    sku = str(source.get("sku") or "").strip()
    url = str(source.get("url") or "").strip()
    if source.get("enabled") is False:
        return None, f"{name}: disabled"
    if not sku or sku not in SUPPORTED_SKUS:
        return None, f"{name}: invalid or unsupported sku '{sku}'"
    if not url:
        return None, f"{name}: missing url"

    strategy = str(source.get("strategy") or "first").lower()
    metric = str(source.get("metric") or "on_demand").lower()
    unit = str(source.get("unit") or "usd_per_hour").lower()
    market = str(source.get("market") or "rental_extra").lower()
    ts = now_utc()

    try:
        html = http_get(url)
    except Exception as e:
        alt_url = str(source.get("alt_url") or "").strip()
        if alt_url:
            try:
                html = http_get(alt_url, use_default_ua=True)
            except Exception as e2:
                return None, f"{name}: fetch failed: {e} | alt failed: {e2}"
        else:
            return None, f"{name}: fetch failed: {e}"

    try:
        custom_regex = source.get("price_regex")
        regex_flags = _parse_regex_flags(str(source.get("regex_flags") or "i"))
        regex_on = str(source.get("regex_on") or "text").lower()
        soup = BeautifulSoup(html, "html.parser")
        text = " ".join(soup.get_text(" ", strip=True).split())
        target = html if regex_on == "html" else text
        if custom_regex:
            prices = []
            for m in re.finditer(custom_regex, target, flags=regex_flags):
                val = safe_float(m.group(1) if m.groups() else m.group(0))
                if val is not None:
                    prices.append(float(val))
        else:
            prices = extract_prices_from_text(text)
    except Exception as e:
        return None, f"{name}: parse failed: {e}"

    if not prices:
        return None, f"{name}: no prices found on page"

    chosen = choose_price(prices, strategy=strategy)
    if chosen is None:
        return None, f"{name}: price selection failed"

    row = {
        "ts_utc": ts,
        "source": name,
        "market": market,
        "gpu_model": sku,
        "metric": metric,
        "unit": unit,
        "price_usd": float(chosen),
        "vram_gb": sku_vram(sku),
        "region": None,
        "extra_json": json.dumps({
            "source_url": url,
            "prices_found": prices[:10],
            "strategy": strategy,
        }),
    }
    return row, None

def update_rental_sources() -> Tuple[int, List[str]]:
    sources = load_rental_sources()
    messages: List[str] = []
    rows: List[Dict[str, Any]] = []

    for s in sources:
        row, err = fetch_rental_price_from_source(s)
        if err:
            messages.append(err)
        if row:
            rows.append(row)

    inserted = insert_ticks(rows) if rows else 0
    if rows:
        messages.append(f"Extra rental sources: +{len(rows)} rows")
    return inserted, messages

def update_purchase_sources(push_github: bool = False) -> Tuple[int, List[str]]:
    sources = load_purchase_sources()
    messages: List[str] = []
    rows: List[Dict[str, Any]] = []

    for s in sources:
        row, err = fetch_purchase_price_from_source(s)
        if err:
            messages.append(err)
        if row:
            rows.append(row)

    inserted = insert_purchase_rows(rows) if rows else 0
    if rows:
        messages.append(f"Purchase sources: +{len(rows)} rows")

        # Save to CSV
        csv_count = append_purchase_to_csv(rows)
        messages.append(f"CSV: +{csv_count} purchase rows saved")

        # Push to GitHub if requested
        if push_github:
            success, git_msg = push_to_github(f"Update purchase prices: {now_utc().strftime('%Y-%m-%d %H:%M')}")
            if success:
                messages.append(f"GitHub: {git_msg}")
            else:
                messages.append(f"GitHub push failed: {git_msg}")

    return inserted, messages

def convert_to_hour(unit: str, price: float) -> Optional[float]:
    if unit == "usd_per_hour":
        return price
    if unit == "usd_per_second":
        return price * 3600.0
    return None

def parse_extra(extra_json: Any) -> Dict[str, Any]:
    try:
        if isinstance(extra_json, str) and extra_json.strip():
            return json.loads(extra_json)
    except Exception:
        pass
    return {}

def format_price(unit: str, price: float) -> str:
    if unit == "usd_per_second":
        return f"${price:,.6f}/sec"
    if unit == "usd_per_hour":
        return f"${price:,.2f}/hr"
    return f"{price}"

def list_all_markets() -> List[str]:
    markets = {"pods", "serverless", "vast"}
    try:
        for s in load_rental_sources():
            m = str(s.get("market") or "").lower().strip()
            if m:
                markets.add(m)
    except Exception:
        pass
    try:
        con = duckdb_conn()
        rows = con.execute("SELECT DISTINCT market FROM price_ticks").fetchall()
        for (m,) in rows:
            if m:
                markets.add(str(m).lower())
    except Exception:
        pass
    return sorted(markets)

def build_latest_rental_snapshot_html(skus: List[str]) -> str:
    rows: List[Dict[str, Any]] = []
    for sku in skus:
        df = latest_by_metric(sku)
        if df.empty:
            continue
        df = df.copy()
        df = compute_normalized_hourly(df)
        for _, r in df.iterrows():
            rows.append({
                "SKU": sku,
                "Market": r.get("market"),
                "Metric": r.get("metric"),
                "Price": format_price(str(r.get("unit")), float(r.get("price_usd"))),
                "$/hr unit": f"{r.get('price_per_hour_unit'):,.2f}" if r.get("price_per_hour_unit") is not None else "",
                "$/hr/GPU": f"{r.get('price_per_hour_per_gpu'):,.2f}" if r.get("price_per_hour_per_gpu") is not None else "",
                "Source": r.get("source"),
                "Timestamp": r.get("ts_utc"),
            })
    if not rows:
        return "<p>No rental snapshot available.</p>"
    df_out = pd.DataFrame(rows)
    return df_out.to_html(index=False)

def build_latest_purchase_snapshot_html(skus: List[str]) -> str:
    rows: List[Dict[str, Any]] = []
    for sku in skus:
        df = latest_purchase_price(sku)
        if df.empty:
            continue
        r = df.iloc[0]
        notes = parse_extra(r.get("notes"))
        total_price = notes.get("total_price_usd")
        scope = notes.get("price_scope")
        gpu_count = notes.get("gpu_count")
        rows.append({
            "SKU": sku,
            "Price USD/GPU": f"{float(r.get('price_usd')):,.2f}",
            "Total Price USD": f"{float(total_price):,.2f}" if total_price else "",
            "Scope": scope or "",
            "GPU Count": gpu_count or "",
            "Source": r.get("source"),
            "Timestamp": r.get("ts_utc"),
        })
    if not rows:
        return "<p>No purchase snapshot available.</p>"
    df_out = pd.DataFrame(rows)
    return df_out.to_html(index=False)

# -------------------------
# RunPod parsers
# -------------------------
def _extract_on_demand_from_row(row: pd.Series, columns: List[Any]) -> Optional[float]:
    # Try to find "on-demand" column
    for c in columns:
        lc = str(c).lower()
        if "on-demand" in lc or "on demand" in lc:
            return safe_float(row.get(c))
    # fallback: search any cell that looks like "$x/hr"
    for c in columns:
        v = row.get(c)
        if isinstance(v, str) and "/hr" in v.lower():
            return safe_float(v)
    return None

def fetch_runpod_pods_prices() -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Pods pricing: parse runpod.io/gpu-pricing
    Captures on-demand $/hr when found, mapped into canonical SKUs.
    """
    errors: List[str] = []
    rows: List[Dict[str, Any]] = []
    ts = now_utc()

    try:
        html = http_get(RUNPOD_PODS_URL)
    except Exception as e:
        return [], [f"RunPod Pods fetch failed: {e}"]

    # Try pandas.read_html first
    try:
        tables = pd.read_html(html)
        target = None
        for t in tables:
            # pick a table that likely has GPU names and on-demand
            cols = [str(c).lower() for c in t.columns]
            if any("on-demand" in c or "on demand" in c for c in cols):
                target = t
                break
        if target is None and tables:
            # fallback: use the largest table
            target = max(tables, key=lambda x: x.shape[0] * x.shape[1])

        if target is not None:
            for _, r in target.iterrows():
                raw_name = str(r.iloc[0])  # assume first column has model name
                sku = map_raw_name_to_sku(raw_name)
                if sku not in SUPPORTED_SKUS:
                    continue

                price = _extract_on_demand_from_row(r, list(target.columns))
                if not price:
                    continue

                # If rack SKU: store per-rack and per-GPU normalized
                if is_rack_sku(sku):
                    gc = sku_gpu_count(sku)
                    per_rack = float(price)
                    per_gpu = per_rack / float(gc)

                    rows.append({
                        "ts_utc": ts,
                        "source": "runpod",
                        "market": "pods",
                        "gpu_model": sku,
                        "metric": "on_demand_per_rack",
                        "unit": "usd_per_hour",
                        "price_usd": per_rack,
                        "vram_gb": None,
                        "region": None,
                        "extra_json": json.dumps({
                            "source_url": RUNPOD_PODS_URL,
                            "raw_name": raw_name,
                            "scope": "rack",
                            "gpu_count": gc
                        }),
                    })
                    rows.append({
                        "ts_utc": ts,
                        "source": "runpod",
                        "market": "pods",
                        "gpu_model": sku,
                        "metric": "on_demand_per_gpu",
                        "unit": "usd_per_hour",
                        "price_usd": per_gpu,
                        "vram_gb": None,
                        "region": None,
                        "extra_json": json.dumps({
                            "source_url": RUNPOD_PODS_URL,
                            "raw_name": raw_name,
                            "scope": "per_gpu_normalized_from_rack",
                            "gpu_count": gc
                        }),
                    })
                else:
                    rows.append({
                        "ts_utc": ts,
                        "source": "runpod",
                        "market": "pods",
                        "gpu_model": sku,
                        "metric": "on_demand",
                        "unit": "usd_per_hour",
                        "price_usd": float(price),
                        "vram_gb": sku_vram(sku),
                        "region": None,
                        "extra_json": json.dumps({"source_url": RUNPOD_PODS_URL, "raw_name": raw_name}),
                    })
            if rows:
                return rows, errors
    except Exception:
        pass

    # Fallback: regex window search near tokens (best-effort)
    try:
        soup = BeautifulSoup(html, "html.parser")
        text = " ".join(soup.get_text(" ", strip=True).split())

        def find_price_near(token: str) -> Optional[float]:
            idx = text.upper().find(token.upper())
            if idx == -1:
                return None
            window = text[max(0, idx-300): idx+700]
            m = re.search(r"\$\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*hr", window, flags=re.IGNORECASE)
            return float(m.group(1)) if m else None

        for token in ["H200", "B200", "GB200 NVL72", "GB200", "GB300 NVL72", "GB300"]:
            p = find_price_near(token)
            if not p:
                continue
            sku = map_raw_name_to_sku(token)
            if sku not in SUPPORTED_SKUS:
                continue

            if is_rack_sku(sku):
                gc = sku_gpu_count(sku)
                rows.append({
                    "ts_utc": ts, "source": "runpod", "market": "pods", "gpu_model": sku,
                    "metric": "on_demand_per_rack", "unit": "usd_per_hour", "price_usd": float(p),
                    "vram_gb": None, "region": None,
                    "extra_json": json.dumps({"source_url": RUNPOD_PODS_URL, "parser": "regex_fallback", "scope": "rack", "gpu_count": gc})
                })
                rows.append({
                    "ts_utc": ts, "source": "runpod", "market": "pods", "gpu_model": sku,
                    "metric": "on_demand_per_gpu", "unit": "usd_per_hour", "price_usd": float(p)/float(gc),
                    "vram_gb": None, "region": None,
                    "extra_json": json.dumps({"source_url": RUNPOD_PODS_URL, "parser": "regex_fallback", "scope": "per_gpu_normalized_from_rack", "gpu_count": gc})
                })
            else:
                rows.append({
                    "ts_utc": ts, "source": "runpod", "market": "pods", "gpu_model": sku,
                    "metric": "on_demand", "unit": "usd_per_hour", "price_usd": float(p),
                    "vram_gb": sku_vram(sku), "region": None,
                    "extra_json": json.dumps({"source_url": RUNPOD_PODS_URL, "parser": "regex_fallback", "raw_token": token})
                })

        if not rows:
            errors.append("RunPod Pods: parsing returned no rows (page layout may have changed).")
    except Exception as e:
        errors.append(f"RunPod Pods fallback parse failed: {e}")

    return rows, errors

def fetch_runpod_serverless_prices() -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Serverless pricing: parse docs.runpod.io/serverless/pricing
    Captures flex/active cost per second for H200/B200 when found (mapped via raw name).
    """
    errors: List[str] = []
    rows: List[Dict[str, Any]] = []
    ts = now_utc()

    try:
        html = http_get(RUNPOD_SERVERLESS_URL)
    except Exception as e:
        return [], [f"RunPod Serverless fetch failed: {e}"]

    # Try pandas.read_html
    try:
        tables = pd.read_html(html)
        target = None
        for t in tables:
            cols = [str(c).lower() for c in t.columns]
            if any("flex" in c and "second" in c for c in cols) and any("active" in c and "second" in c for c in cols):
                target = t
                break

        if target is None:
            # pick the largest as fallback
            target = max(tables, key=lambda x: x.shape[0] * x.shape[1]) if tables else None

        if target is not None:
            # Map columns
            col_map = {}
            for c in target.columns:
                lc = str(c).lower()
                if "gpu" in lc:
                    col_map[c] = "gpu"
                elif "memory" in lc:
                    col_map[c] = "memory"
                elif "flex" in lc and "second" in lc:
                    col_map[c] = "flex_per_sec"
                elif "active" in lc and "second" in lc:
                    col_map[c] = "active_per_sec"
                else:
                    col_map[c] = lc
            target = target.rename(columns=col_map)

            for _, r in target.iterrows():
                raw_name = str(r.get("gpu", "")).strip()
                sku = map_raw_name_to_sku(raw_name)
                if sku not in SUPPORTED_SKUS:
                    continue

                flex = safe_float(r.get("flex_per_sec"))
                active = safe_float(r.get("active_per_sec"))
                if flex:
                    rows.append({
                        "ts_utc": ts,
                        "source": "runpod",
                        "market": "serverless",
                        "gpu_model": sku,
                        "metric": "flex",
                        "unit": "usd_per_second",
                        "price_usd": float(flex),
                        "vram_gb": sku_vram(sku),
                        "region": None,
                        "extra_json": json.dumps({"source_url": RUNPOD_SERVERLESS_URL, "raw_name": raw_name}),
                    })
                if active:
                    rows.append({
                        "ts_utc": ts,
                        "source": "runpod",
                        "market": "serverless",
                        "gpu_model": sku,
                        "metric": "active",
                        "unit": "usd_per_second",
                        "price_usd": float(active),
                        "vram_gb": sku_vram(sku),
                        "region": None,
                        "extra_json": json.dumps({"source_url": RUNPOD_SERVERLESS_URL, "raw_name": raw_name}),
                    })

            if rows:
                return rows, errors
    except Exception:
        pass

    # Fallback: soup/regex
    try:
        soup = BeautifulSoup(html, "html.parser")
        joined = "\n".join(soup.get_text("\n", strip=True).splitlines())

        # We attempt to find lines like "... H200 ... $0.00155 $0.00124 ..."
        def find_flex_active_for(token: str) -> Tuple[Optional[float], Optional[float]]:
            # Find two $ floats after the token
            pat = re.compile(rf"{re.escape(token)}.*?\$([0-9]+\.[0-9]+)\s*\$([0-9]+\.[0-9]+)", re.IGNORECASE)
            m = pat.search(joined)
            if not m:
                return None, None
            return float(m.group(1)), float(m.group(2))

        for token in ["H200 PRO", "H200", "B200", "GB200", "GB200 NVL72", "GB300", "GB300 NVL72"]:
            flex, active = find_flex_active_for(token)
            if not flex and not active:
                continue
            sku = map_raw_name_to_sku(token)
            if sku not in SUPPORTED_SKUS:
                continue

            # Serverless is generally per-GPU, not per-rack. If a rack token somehow appears, treat as per-rack and normalize too.
            if is_rack_sku(sku):
                gc = sku_gpu_count(sku)
                if flex:
                    rows.append({
                        "ts_utc": ts, "source": "runpod", "market": "serverless", "gpu_model": sku,
                        "metric": "flex_per_rack", "unit": "usd_per_second", "price_usd": float(flex),
                        "vram_gb": None, "region": None,
                        "extra_json": json.dumps({"source_url": RUNPOD_SERVERLESS_URL, "parser": "regex_fallback", "raw_token": token, "scope": "rack", "gpu_count": gc})
                    })
                    rows.append({
                        "ts_utc": ts, "source": "runpod", "market": "serverless", "gpu_model": sku,
                        "metric": "flex_per_gpu", "unit": "usd_per_second", "price_usd": float(flex)/float(gc),
                        "vram_gb": None, "region": None,
                        "extra_json": json.dumps({"source_url": RUNPOD_SERVERLESS_URL, "parser": "regex_fallback", "raw_token": token, "scope": "per_gpu_normalized_from_rack", "gpu_count": gc})
                    })
                if active:
                    rows.append({
                        "ts_utc": ts, "source": "runpod", "market": "serverless", "gpu_model": sku,
                        "metric": "active_per_rack", "unit": "usd_per_second", "price_usd": float(active),
                        "vram_gb": None, "region": None,
                        "extra_json": json.dumps({"source_url": RUNPOD_SERVERLESS_URL, "parser": "regex_fallback", "raw_token": token, "scope": "rack", "gpu_count": gc})
                    })
                    rows.append({
                        "ts_utc": ts, "source": "runpod", "market": "serverless", "gpu_model": sku,
                        "metric": "active_per_gpu", "unit": "usd_per_second", "price_usd": float(active)/float(gc),
                        "vram_gb": None, "region": None,
                        "extra_json": json.dumps({"source_url": RUNPOD_SERVERLESS_URL, "parser": "regex_fallback", "raw_token": token, "scope": "per_gpu_normalized_from_rack", "gpu_count": gc})
                    })
            else:
                if flex:
                    rows.append({
                        "ts_utc": ts, "source": "runpod", "market": "serverless", "gpu_model": sku,
                        "metric": "flex", "unit": "usd_per_second", "price_usd": float(flex),
                        "vram_gb": sku_vram(sku), "region": None,
                        "extra_json": json.dumps({"source_url": RUNPOD_SERVERLESS_URL, "parser": "regex_fallback", "raw_token": token})
                    })
                if active:
                    rows.append({
                        "ts_utc": ts, "source": "runpod", "market": "serverless", "gpu_model": sku,
                        "metric": "active", "unit": "usd_per_second", "price_usd": float(active),
                        "vram_gb": sku_vram(sku), "region": None,
                        "extra_json": json.dumps({"source_url": RUNPOD_SERVERLESS_URL, "parser": "regex_fallback", "raw_token": token})
                    })

        if not rows:
            errors.append("RunPod Serverless: parsing returned no rows (page layout may have changed).")
    except Exception as e:
        errors.append(f"RunPod Serverless fallback parse failed: {e}")

    return rows, errors

# -------------------------
# Vast API (v1)
# -------------------------
def vast_post(api_key: str, payload: Dict[str, Any], timeout: int = DEFAULT_TIMEOUT) -> Dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
    }
    r = requests.post(VAST_OFFERS_URL, headers=headers, data=json.dumps(payload), timeout=timeout)
    r.raise_for_status()
    return r.json()

def fetch_vast_market_median(api_key: str, sku: str, limit: int = 120) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Vast offers -> per-GPU $/hr market median.
    Saves:
      - offer_per_gpu (top cheapest offers sample)
      - median_per_gpu (single tick)
    """
    errors: List[str] = []
    rows: List[Dict[str, Any]] = []
    ts = now_utc()

    aliases = VAST_SKU_ALIASES.get(sku, [sku])
    # If sku is a rack, Vast generally won't return those as GPU offers.
    # We'll still query by aliases; if empty results, we just return gracefully.
    payload = {
        "limit": int(limit),
        "type": "on-demand",
        "verified": {"eq": True},
        "rentable": {"eq": True},
        "rented": {"eq": False},
        "gpu_name": {"in": aliases},
        "order": [["dph_total", "asc"]],
        "disable_bundling": False,
    }

    try:
        data = vast_post(api_key, payload)
    except Exception as e:
        return [], [f"Vast API request failed: {e}"]

    offers = data.get("offers")
    if isinstance(offers, dict):
        offers = [offers]
    if not isinstance(offers, list):
        return [], ["Vast API returned unexpected schema (no offers list)."]

    per_gpu_prices: List[float] = []
    raw_offer_rows: List[Dict[str, Any]] = []

    for o in offers:
        try:
            dph_total = safe_float(o.get("dph_total"))
            num_gpus = safe_float(o.get("num_gpus"))
            if not dph_total or not num_gpus or num_gpus <= 0:
                continue

            per_gpu = float(dph_total) / float(num_gpus)
            per_gpu_prices.append(per_gpu)

            raw_offer_rows.append({
                "ts_utc": ts,
                "source": "vast",
                "market": "vast",
                "gpu_model": sku,
                "metric": "offer_per_gpu",
                "unit": "usd_per_hour",
                "price_usd": per_gpu,
                "vram_gb": int(round((safe_float(o.get("gpu_ram")) or 0) / 1024)) if o.get("gpu_ram") is not None else None,
                "region": o.get("geolocation") or o.get("geolocode"),
                "extra_json": json.dumps({
                    "offer_id": o.get("id"),
                    "gpu_name": o.get("gpu_name"),
                    "num_gpus": o.get("num_gpus"),
                    "dph_total_instance": dph_total,
                    "reliability": o.get("reliability"),
                    "verification": o.get("verification"),
                    "aliases_used": aliases
                }),
            })
        except Exception:
            continue

    if not per_gpu_prices:
        errors.append(f"Vast: no offers matched for {sku} (aliases={aliases}).")
        return [], errors

    raw_offer_rows = sorted(raw_offer_rows, key=lambda r: r["price_usd"])[:25]
    rows.extend(raw_offer_rows)

    median_price = float(pd.Series(per_gpu_prices).median())
    rows.append({
        "ts_utc": ts,
        "source": "vast",
        "market": "vast",
        "gpu_model": sku,
        "metric": "median_per_gpu",
        "unit": "usd_per_hour",
        "price_usd": median_price,
        "vram_gb": None,
        "region": None,
        "extra_json": json.dumps({"aliases_used": aliases, "offers_count": len(per_gpu_prices)}),
    })

    return rows, errors

# -------------------------
# Collector orchestration
# -------------------------
def update_all_sources(vast_api_key: Optional[str] = None, push_github: bool = False) -> Tuple[int, List[str]]:
    """
    Fetch from RunPod pods + serverless + optional Vast.
    Saves to both DuckDB and CSV for persistence.
    Never raises; returns (inserted_rows, messages).
    """
    messages: List[str] = []
    total_rows = 0
    all_rental_rows: List[Dict[str, Any]] = []

    # RunPod Pods
    rows, errs = fetch_runpod_pods_prices()
    if errs:
        messages.extend(errs)
    if rows:
        total_rows += insert_ticks(rows)
        all_rental_rows.extend(rows)
        messages.append(f"RunPod Pods: +{len(rows)} rows")

    # RunPod Serverless
    rows, errs = fetch_runpod_serverless_prices()
    if errs:
        messages.extend(errs)
    if rows:
        total_rows += insert_ticks(rows)
        all_rental_rows.extend(rows)
        messages.append(f"RunPod Serverless: +{len(rows)} rows")

    # Extra rental sources (e.g., Genesis, Nebius, RunPod model pages)
    rows_inserted, extra_msgs = update_rental_sources()
    if extra_msgs:
        messages.extend(extra_msgs)
    total_rows += rows_inserted

    # Vast (optional)
    if vast_api_key:
        for sku in SUPPORTED_SKUS:
            rows, errs = fetch_vast_market_median(vast_api_key, sku=sku)
            if errs:
                messages.extend([f"Vast({sku}): {e}" for e in errs])
            if rows:
                total_rows += insert_ticks(rows)
                all_rental_rows.extend(rows)
                messages.append(f"Vast({sku}): +{len(rows)} rows (incl. median + offers)")

    # Save to CSV for persistent storage
    if all_rental_rows:
        csv_count = append_rental_to_csv(all_rental_rows)
        messages.append(f"CSV: +{csv_count} rental rows saved")

    # Push to GitHub if requested
    if push_github and all_rental_rows:
        success, git_msg = push_to_github(f"Update rental prices: {now_utc().strftime('%Y-%m-%d %H:%M')}")
        if success:
            messages.append(f"GitHub: {git_msg}")
        else:
            messages.append(f"GitHub push failed: {git_msg}")

    return total_rows, messages

# -------------------------
# Dashboard (Streamlit)
# -------------------------
def compute_normalized_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add:
      - price_per_hour_unit: $/hr for the stored unit (per rack or per gpu depending on metric)
      - price_per_hour_per_gpu: $/hr/GPU normalized (rack -> divide by gpu_count)
    """
    if df.empty:
        return df

    df = df.copy()
    df["price_per_hour_unit"] = df.apply(
        lambda r: convert_to_hour(r["unit"], float(r["price_usd"])) if r["price_usd"] is not None else None,
        axis=1
    )

    def per_gpu_norm(row: pd.Series) -> Optional[float]:
        p = row.get("price_per_hour_unit")
        if p is None:
            return None
        sku = str(row.get("gpu_model") or "")
        metric = str(row.get("metric") or "")
        extra = parse_extra(row.get("extra_json"))

        # If already per-GPU metric (vast offer/median, or explicit *_per_gpu)
        if "per_gpu" in metric or metric in {"on_demand", "flex", "active"} and not is_rack_sku(sku):
            return float(p)

        # If rack scope exists: normalize
        if is_rack_sku(sku):
            gc = extra.get("gpu_count") or sku_gpu_count(sku)
            try:
                gc = int(gc)
                if gc > 0:
                    return float(p) / float(gc)
            except Exception:
                return None

        # Default: treat as per unit
        return float(p)

    df["price_per_hour_per_gpu"] = df.apply(per_gpu_norm, axis=1)
    return df

def run_dashboard():
    if not DASHBOARD_MODE:
        print("Streamlit/Plotly not available. Install requirements and run: streamlit run gpu_price_tracker.py")
        sys.exit(1)

    st.set_page_config(page_title="GPU Price Tracker (H200/Blackwell)", layout="wide")
    st.title("GPU Price Tracker — H200 / Blackwell (B200, GB200, NVL72)")

    with st.sidebar:
        st.header("Controls")
        sku = st.selectbox("SKU", SUPPORTED_SKUS, index=0)
        lookback = st.slider("Lookback (hours)", 6, 24*365, 24*30, step=6)

        st.subheader("Sources")
        use_runpod = st.checkbox("RunPod (Pods + Serverless)", value=True)
        use_vast = st.checkbox("Vast (median + offers)", value=False)
        extra_markets = sorted({str(s.get("market") or "").lower() for s in load_rental_sources() if s.get("market")})
        use_extra = False
        if extra_markets:
            use_extra = st.checkbox("Other rentals (Genesis/Nebius/etc.)", value=True)

        st.subheader("Display normalization")
        show_per_gpu = st.checkbox("Chart as $/hr per GPU (rack normalized)", value=True)

        vast_key_env = os.getenv("VAST_API_KEY", "")
        vast_api_key = None
        if use_vast:
            vast_api_key = st.text_input(
                "Vast API Key (or set VAST_API_KEY env)",
                value=vast_key_env,
                type="password",
                help="Used to call Vast offers API and compute per-GPU $/hr median."
            ).strip() or None

        st.divider()
        auto_push = st.checkbox("Auto-push to GitHub", value=True, help="Automatically push data to GitHub after fetching")

        if st.button("🔄 Update now (fetch + store)"):
            inserted, msgs = update_all_sources(vast_api_key=vast_api_key, push_github=auto_push)
            for m in msgs:
                st.info(m)
            st.success(f"Inserted {inserted} rows into {DB_PATH}")
            st.rerun()

        st.subheader("Purchase price (optional)")
        if st.button("🔎 Fetch purchase prices (auto sources)"):
            inserted, msgs = update_purchase_sources(push_github=auto_push)
            for m in msgs:
                st.info(m)
            st.success(f"Inserted {inserted} purchase rows")
            st.rerun()

        enable_purchase = st.checkbox("Record purchase price", value=False)
        if enable_purchase:
            buy_price = st.number_input(
                "Purchase price (USD per GPU)",
                min_value=0.0,
                value=0.0,
                step=100.0,
                format="%.2f",
            )
            buy_notes = st.text_input("Source / notes", value="manual").strip()
            if st.button("💾 Save purchase price"):
                if buy_price > 0:
                    source = buy_notes or "manual"
                    insert_purchase_price(sku, buy_price, source=source, notes=buy_notes)
                    st.success(f"Saved purchase price for {sku}: ${buy_price:,.2f}")
                    st.rerun()
                else:
                    st.warning("Enter a purchase price greater than 0.")

        st.caption(f"DB: {DB_PATH}")

    # Latest snapshot
    st.subheader("Latest snapshot")
    latest = latest_by_metric(sku)
    if latest.empty:
        st.warning("No data in DB yet. Click **Update now** to fetch pricing.")
        st.stop()

    show_markets: List[str] = []
    if use_runpod:
        show_markets += ["pods", "serverless"]
    if use_vast:
        show_markets += ["vast"]
    if use_extra and extra_markets:
        show_markets += extra_markets

    latest_f = latest[latest["market"].isin(show_markets)] if show_markets else latest
    latest_f = compute_normalized_hourly(latest_f)

    if not latest_f.empty:
        cards = []
        for _, r in latest_f.iterrows():
            unit = str(r["unit"])
            price = float(r["price_usd"])
            per_hr = r.get("price_per_hour_unit")
            per_gpu_hr = r.get("price_per_hour_per_gpu")

            cards.append({
                "market": r["market"],
                "metric": r["metric"],
                "unit_price": format_price(unit, price),
                "as_$per_hr_unit": f"${per_hr:,.2f}/hr" if per_hr is not None else "",
                "as_$per_hr_per_gpu": f"${per_gpu_hr:,.2f}/hr/GPU" if per_gpu_hr is not None else "",
                "ts_utc": str(r["ts_utc"]),
                "source": r["source"],
            })
        st.dataframe(pd.DataFrame(cards), use_container_width=True, hide_index=True)
    else:
        st.info("No latest rows for selected sources (toggle sources in sidebar).")

    st.subheader("Latest purchase price")
    pp_latest = latest_purchase_price(sku)
    if pp_latest.empty:
        st.info("No purchase price recorded yet. Use the sidebar to add one.")
    else:
        pr = float(pp_latest.iloc[0]["price_usd"])
        ts = str(pp_latest.iloc[0]["ts_utc"])
        src = str(pp_latest.iloc[0]["source"] or "")
        notes = parse_extra(pp_latest.iloc[0].get("notes"))
        total_price = notes.get("total_price_usd")
        scope = notes.get("price_scope")
        gpu_count = notes.get("gpu_count")
        st.metric("Purchase price (USD per GPU)", f"${pr:,.2f}")
        extra_bits = []
        if total_price:
            extra_bits.append(f"Total: ${float(total_price):,.2f}")
        if scope:
            extra_bits.append(f"Scope: {scope}")
        if gpu_count:
            extra_bits.append(f"GPUs: {gpu_count}")
        extra = " | " + " | ".join(extra_bits) if extra_bits else ""
        st.caption(f"Updated: {ts} | Source: {src}{extra}")

    # Time series
    st.subheader("Time series (persistent data from GitHub)")
    markets = show_markets if show_markets else ["pods", "serverless", "vast"]
    df = load_combined_rental_data(gpu_model=sku, markets=markets, lookback_hours=lookback)
    df = compute_normalized_hourly(df)

    if df.empty or df["price_per_hour_unit"].dropna().empty:
        st.warning("No usable data for selected range/sources. Click **Update now**.")
        st.stop()

    df["series"] = df["market"].astype(str) + ":" + df["metric"].astype(str)

    ycol = "price_per_hour_per_gpu" if show_per_gpu else "price_per_hour_unit"
    ytitle = "USD per hour per GPU (rack normalized)" if show_per_gpu else "USD per hour (as stored, may be per rack)"

    df_plot = df.dropna(subset=[ycol]).copy()
    fig = px.line(df_plot, x="ts_utc", y=ycol, color="series", markers=False)
    fig.update_layout(yaxis_title=ytitle)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Purchase price history (persistent)")
    pp_hist = load_combined_purchase_data(sku)
    if pp_hist.empty:
        st.info("No purchase price history yet.")
    else:
        pp_hist = pp_hist.copy()
        pp_hist["ts_utc"] = pd.to_datetime(pp_hist["ts_utc"])
        fig2 = px.line(pp_hist, x="ts_utc", y="price_usd", markers=True)
        fig2.update_layout(yaxis_title="USD per GPU (purchase price)")
        st.plotly_chart(fig2, use_container_width=True)

    # Vast offers table (optional)
    if use_vast:
        st.subheader("Vast cheapest offers (per-GPU $/hr) — latest sample")
        vast_offers = df[(df["market"] == "vast") & (df["metric"] == "offer_per_gpu")].copy()
        if vast_offers.empty:
            st.info("No Vast offers stored yet. Enable Vast and click **Update now**.")
        else:
            latest_ts = vast_offers["ts_utc"].max()
            t = vast_offers[vast_offers["ts_utc"] == latest_ts].sort_values("price_per_hour_per_gpu").head(25)

            def pick(j: Any, key: str):
                try:
                    obj = parse_extra(j)
                    return obj.get(key)
                except Exception:
                    return None

            t["offer_id"] = t["extra_json"].apply(lambda j: pick(j, "offer_id"))
            t["gpu_name"]  = t["extra_json"].apply(lambda j: pick(j, "gpu_name"))
            t["num_gpus"]  = t["extra_json"].apply(lambda j: pick(j, "num_gpus"))
            t["instance_$hr"] = t["extra_json"].apply(lambda j: pick(j, "dph_total_instance"))
            t["reliability"] = t["extra_json"].apply(lambda j: pick(j, "reliability"))

            t_show = t[["ts_utc","price_per_hour_per_gpu","gpu_name","num_gpus","instance_$hr","region","reliability","offer_id"]]
            t_show = t_show.rename(columns={"price_per_hour_per_gpu": "$/hr/GPU"})
            st.dataframe(t_show, use_container_width=True, hide_index=True)

    # Simple "agent insights"
    st.subheader("Agent insights (simple)")
    try:
        df2 = df_plot.copy()
        df2["ts_utc"] = pd.to_datetime(df2["ts_utc"])
        cutoff = df2["ts_utc"].max() - pd.Timedelta(hours=24)
        prev_cutoff = cutoff - pd.Timedelta(hours=24)

        insights = []
        for s in sorted(df2["series"].unique()):
            cur = df2[(df2["series"] == s) & (df2["ts_utc"] >= cutoff)][ycol]
            prev = df2[(df2["series"] == s) & (df2["ts_utc"] >= prev_cutoff) & (df2["ts_utc"] < cutoff)][ycol]
            if len(cur) >= 2 and len(prev) >= 2:
                cur_med = float(cur.median())
                prev_med = float(prev.median())
                chg = (cur_med / prev_med - 1.0) * 100.0 if prev_med != 0 else None
                insights.append({
                    "series": s,
                    "median_24h": f"${cur_med:,.2f}",
                    "median_prev24h": f"${prev_med:,.2f}",
                    "change": f"{chg:+.2f}%" if chg is not None else ""
                })

        if insights:
            st.dataframe(pd.DataFrame(insights), use_container_width=True, hide_index=True)
        else:
            st.info("Not enough history yet for 24h/prev24h comparison. Run collector longer.")
    except Exception:
        st.info("Insights temporarily unavailable (insufficient data).")

    st.caption("Tip: Run `python gpu_price_tracker.py --collector --interval-sec 900` in a separate terminal to keep DB fresh.")

# -------------------------
# Collector mode (optional)
# -------------------------
def run_collector(interval_sec: int, vast_api_key: Optional[str], push_github: bool = True):
    print(f"[collector] DB={DB_PATH} interval={interval_sec}s vast={'on' if vast_api_key else 'off'} github={'on' if push_github else 'off'}")
    while True:
        inserted, msgs = update_all_sources(vast_api_key=vast_api_key, push_github=push_github)
        ts = now_utc().isoformat()
        print(f"[{ts}] inserted={inserted}")
        for m in msgs:
            print("  -", m)
        time.sleep(max(10, int(interval_sec)))

def _render_rental_chart_html(
    sku: str,
    lookback_hours: int,
    include_js: bool,
    markets: Optional[List[str]] = None,
) -> str:
    use_markets = markets if markets else list_all_markets()
    df = load_ticks(gpu_model=sku, markets=use_markets, lookback_hours=lookback_hours)
    df = compute_normalized_hourly(df)
    if df.empty:
        return "<p>No rental data available.</p>"
    df["series"] = df["market"].astype(str) + ":" + df["metric"].astype(str)
    ycol = "price_per_hour_per_gpu"
    df_plot = df.dropna(subset=[ycol]).copy()
    if df_plot.empty:
        return "<p>No rental data available.</p>"
    fig = px.line(
        df_plot,
        x="ts_utc",
        y=ycol,
        color="series",
        markers=False,
        title=f"{sku} rental price history (per GPU, normalized)",
    )
    fig.update_layout(yaxis_title="USD per hour per GPU")
    return fig.to_html(full_html=False, include_plotlyjs="cdn" if include_js else False)

def _render_purchase_chart_html(sku: str, include_js: bool) -> str:
    pp = load_purchase_prices(sku)
    if pp.empty:
        return "<p>No purchase price history yet.</p>"
    pp = pp.copy()
    pp["ts_utc"] = pd.to_datetime(pp["ts_utc"])
    fig2 = px.line(
        pp,
        x="ts_utc",
        y="price_usd",
        markers=True,
        title=f"{sku} purchase price history (auto + manual)",
    )
    fig2.update_layout(yaxis_title="USD per GPU (purchase price)")
    return fig2.to_html(full_html=False, include_plotlyjs="cdn" if include_js else False)

def generate_combined_report_html(
    sku: str,
    lookback_hours: int = 24 * 365,
    out_path: str = "GPU/gpu_report.html",
) -> str:
    markets = list_all_markets()
    rental_html = _render_rental_chart_html(sku, lookback_hours, include_js=True, markets=markets)
    purchase_html = _render_purchase_chart_html(sku, include_js=False)
    rental_snapshot_html = build_latest_rental_snapshot_html([sku])
    purchase_snapshot_html = build_latest_purchase_snapshot_html([sku])

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>GPU Price Report - {sku}</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; }}
    h1 {{ margin-bottom: 8px; }}
    .section {{ margin-top: 32px; }}
  </style>
</head>
<body>
  <h1>GPU Price Report - {sku}</h1>
  <p>Generated: {now_utc().isoformat()}</p>
  <p>Lookback: last {lookback_hours} hours</p>

  <div class="section">
    <h2>Latest snapshots</h2>
    <h3>Rental</h3>
    {rental_snapshot_html}
    <h3>Purchase</h3>
    {purchase_snapshot_html}
  </div>

  <div class="section">
    <h2>Rental price history</h2>
    {rental_html}
  </div>

  <div class="section">
    <h2>Purchase price history</h2>
    {purchase_html}
  </div>
</body>
</html>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    return out_path

def generate_multi_report_html(
    skus: List[str],
    lookback_hours: int = 24 * 365,
    out_path: str = "GPU/gpu_report_all.html",
) -> str:
    markets = list_all_markets()
    rental_snapshot_html = build_latest_rental_snapshot_html(skus)
    purchase_snapshot_html = build_latest_purchase_snapshot_html(skus)
    sections: List[str] = []
    include_js = True
    for sku in skus:
        rental_html = _render_rental_chart_html(sku, lookback_hours, include_js=include_js, markets=markets)
        purchase_html = _render_purchase_chart_html(sku, include_js=False)
        include_js = False
        sections.append(f"""
  <div class="section">
    <h2>{sku} — Rental price history</h2>
    {rental_html}
  </div>
  <div class="section">
    <h2>{sku} — Purchase price history</h2>
    {purchase_html}
  </div>
""")

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>GPU Price Report - All SKUs</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; }}
    h1 {{ margin-bottom: 8px; }}
    .section {{ margin-top: 32px; }}
  </style>
</head>
<body>
  <h1>GPU Price Report — All SKUs</h1>
  <p>Generated: {now_utc().isoformat()}</p>
  <p>Lookback: last {lookback_hours} hours</p>
  <div class="section">
    <h2>Latest snapshots</h2>
    <h3>Rental</h3>
    {rental_snapshot_html}
    <h3>Purchase</h3>
    {purchase_snapshot_html}
  </div>
  {''.join(sections)}
</body>
</html>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    return out_path

# -------------------------
# Entry
# -------------------------
def parse_args(argv: List[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(add_help=True)
    p.add_argument("--collector", action="store_true", help="Run in collector mode (periodically fetch & store)")
    p.add_argument("--interval-sec", type=int, default=900, help="Collector interval seconds (default 900=15min)")
    p.add_argument("--vast-api-key", type=str, default="", help="Vast API key (or set env VAST_API_KEY)")
    p.add_argument("--no-github", action="store_true", help="Disable GitHub auto-push in collector mode")
    p.add_argument("--report", action="store_true", help="Generate combined HTML report (rental + purchase)")
    p.add_argument("--report-all", action="store_true", help="Generate combined HTML report for all SKUs")
    p.add_argument("--report-sku", type=str, default="H200", help="SKU for report (default H200)")
    p.add_argument("--report-out", type=str, default="GPU/gpu_report.html", help="Output HTML path")
    p.add_argument("--report-lookback-hours", type=int, default=24*365, help="Lookback hours for rental chart")
    return p.parse_args(argv)

def main():
    args = parse_args(sys.argv[1:])
    vast_key = (args.vast_api_key or os.getenv("VAST_API_KEY", "")).strip() or None

    if args.report:
        if args.report_all:
            out = generate_multi_report_html(
                skus=SUPPORTED_SKUS,
                lookback_hours=args.report_lookback_hours,
                out_path=args.report_out,
            )
        else:
            out = generate_combined_report_html(
                sku=args.report_sku,
                lookback_hours=args.report_lookback_hours,
                out_path=args.report_out,
            )
        print(f"Report written: {out}")
        return

    if args.collector:
        run_collector(interval_sec=args.interval_sec, vast_api_key=vast_key, push_github=not args.no_github)
        return

    run_dashboard()

if __name__ == "__main__":
    main()
