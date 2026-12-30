"""Phase 1: read, clean, reconcile and summarize Online Retail II."""
from __future__ import annotations

import csv
import json
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = ROOT / "online+retail+ii" / "online_retail_II.xlsx"
OUT = ROOT / "artifacts"
REPORTS = ROOT / "reports"
COLS = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]
PRODUCT_CODE = re.compile(r"^(?:\d{5}[A-Z]*|DCGS\d{4}[A-Z]?|SP\d{4})$")
NS = {
    "m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "rel": "http://schemas.openxmlformats.org/package/2006/relationships",
}


def _cell_text(cell: ET.Element, shared: list[str]) -> str:
    value = cell.find("m:v", NS)
    if value is not None:
        text = value.text or ""
        if cell.attrib.get("t") == "s" and text:
            return shared[int(text)]
        return text
    if cell.attrib.get("t") == "inlineStr":
        return "".join(t.text or "" for t in cell.iter() if t.tag.endswith("}t"))
    return ""


def _sheet_rows(zf: zipfile.ZipFile, path: str, shared: list[str]):
    with zf.open(path) as stream:
        for _, row in ET.iterparse(stream, events=("end",)):
            if row.tag != f"{{{NS['m']}}}row":
                continue
            values = [""] * len(COLS)
            for cell in row.findall("m:c", NS):
                letters = "".join(ch for ch in cell.attrib.get("r", "") if ch.isalpha())
                col = 0
                for ch in letters:
                    col = col * 26 + ord(ch.upper()) - 64
                if 1 <= col <= len(COLS):
                    values[col - 1] = _cell_text(cell, shared)
            yield values
            row.clear()


def extract_workbook(workbook: Path = WORKBOOK) -> Path:
    """Stream both Excel sheets into one raw CSV; repeated sheet headers are skipped."""
    if not workbook.exists():
        raise FileNotFoundError(f"Workbook not found: {workbook}")
    OUT.mkdir(exist_ok=True)
    target = OUT / "transactions_raw.csv"
    with zipfile.ZipFile(workbook) as zf:
        shared = []
        with zf.open("xl/sharedStrings.xml") as stream:
            for _, item in ET.iterparse(stream, events=("end",)):
                if item.tag == f"{{{NS['m']}}}si":
                    shared.append("".join(t.text or "" for t in item.iter() if t.tag.endswith("}t")))
                    item.clear()
        book = ET.fromstring(zf.read("xl/workbook.xml"))
        rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        targets = {r.attrib["Id"]: r.attrib["Target"] for r in rels.findall("rel:Relationship", NS)}
        sheets = []
        for sheet in book.find("m:sheets", NS):
            rid = sheet.attrib[f"{{{NS['r']}}}id"]
            path = targets[rid].lstrip("/")
            if not path.startswith("xl/"):
                path = "xl/" + path
            sheets.append(path)
        with target.open("w", newline="", encoding="utf-8-sig") as output:
            writer = csv.writer(output)
            writer.writerow(COLS)
            for path in sheets:
                for row_number, row in enumerate(_sheet_rows(zf, path, shared)):
                    if row_number == 0:  # both workbook sheets repeat the column header
                        continue
                    writer.writerow(row)
    return target


def load_raw(path: Path | None = None) -> pd.DataFrame:
    path = path or extract_workbook()
    df = pd.read_csv(path, dtype={"Invoice": "string", "StockCode": "string", "Customer ID": "string", "Country": "string"})
    df["Invoice"] = df["Invoice"].str.strip()
    df["StockCode"] = df["StockCode"].str.strip().str.upper()
    df["Customer ID"] = df["Customer ID"].str.strip()
    df["Country"] = df["Country"].str.strip().fillna("Unspecified")
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    serial = pd.to_numeric(df["InvoiceDate"], errors="coerce")
    df["InvoiceDate"] = pd.to_datetime("1899-12-30") + pd.to_timedelta((serial * 86400).round(), unit="s")
    df["revenue"] = df["Quantity"] * df["Price"]
    return df


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply a mutually exclusive cleaning waterfall; keep negative cancellation rows."""
    df = raw.copy()
    steps = [{"step": "raw input", "rows": len(df), "revenue": float(df["revenue"].sum())}]

    def drop(mask: pd.Series, name: str):
        nonlocal df
        mask = mask.fillna(False)
        steps.append({"step": f"removed: {name}", "rows": int(mask.sum()),
                      "revenue": float(df.loc[mask, "revenue"].sum())})
        df = df.loc[~mask].copy()

    drop(df.duplicated(subset=COLS, keep="first"), "exact duplicate row")
    drop(~df["StockCode"].str.match(PRODUCT_CODE, na=False), "non-product code (postage, fees, manual)")
    drop(df["Price"].le(0) | df["Price"].isna(), "zero or negative price")
    drop(df["Quantity"].eq(0) | df["Quantity"].isna(), "zero or missing quantity")
    drop(df["Invoice"].str.upper().str.startswith("C", na=False) & df["Quantity"].gt(0),
         "cancel invoice with positive quantity")
    drop(df["Customer ID"].isna() | df["Customer ID"].eq(""), "missing Customer ID")

    df["Customer ID"] = df["Customer ID"].astype("int64")
    df["is_cancel"] = df["Quantity"].lt(0)
    df = df.sort_values(["InvoiceDate", "is_cancel", "Invoice", "StockCode", "Quantity", "Price"],
                        kind="mergesort").reset_index(drop=True)
    for label, mask in [("kept: sales", ~df["is_cancel"]), ("kept: cancellations/returns", df["is_cancel"])]:
        steps.append({"step": label, "rows": int(mask.sum()), "revenue": float(df.loc[mask, "revenue"].sum())})
    audit = pd.DataFrame(steps)
    assert audit.iloc[1:]["rows"].sum() == audit.iloc[0]["rows"], "row totals do not reconcile"
    assert np.isclose(audit.iloc[1:]["revenue"].sum(), audit.iloc[0]["revenue"], rtol=0, atol=0.01), \
        "revenue does not reconcile"
    return df, audit


def match_cancellations(tx: pd.DataFrame) -> pd.DataFrame:
    """Match each negative quantity to the most recent earlier sale of same customer/product."""
    keys = tx.loc[tx["is_cancel"], ["Customer ID", "StockCode"]].drop_duplicates()
    columns = ["sale_row", "cancel_row", "cancel_date", "qty"]
    if keys.empty:
        return pd.DataFrame(columns=columns).astype({"sale_row": "int64", "cancel_row": "int64",
                                                     "cancel_date": "datetime64[ns]", "qty": "int64"})
    sub = tx.reset_index(names="row_id").merge(keys, on=["Customer ID", "StockCode"])
    sub = sub.sort_values(["Customer ID", "StockCode", "row_id"], kind="mergesort")
    allocations, stack, current = [], [], None
    for row_id, customer_id, stock_code, quantity, date, is_cancel in sub[
        ["row_id", "Customer ID", "StockCode", "Quantity", "InvoiceDate", "is_cancel"]
    ].itertuples(index=False, name=None):
        key = (customer_id, stock_code)
        if key != current:
            current, stack = key, []
        if not is_cancel:
            stack.append([int(row_id), int(quantity)])
            continue
        need = int(-quantity)
        while need > 0 and stack:
            take = min(need, stack[-1][1])
            allocations.append((stack[-1][0], int(row_id), date, take))
            stack[-1][1] -= take
            need -= take
            if stack[-1][1] == 0:
                stack.pop()
    return pd.DataFrame(allocations, columns=columns).astype({
        "sale_row": "int64", "cancel_row": "int64", "cancel_date": "datetime64[ns]", "qty": "int64"
    })


def net_sales(tx: pd.DataFrame, alloc: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp,
              cancels_known_before: pd.Timestamp | None = None) -> pd.DataFrame:
    """Positive sale lines in [start,end), after matched returns/cancellations."""
    sales = tx.loc[(~tx["is_cancel"]) & (tx["InvoiceDate"] >= start) & (tx["InvoiceDate"] < end)]
    applied = alloc if cancels_known_before is None else alloc.loc[alloc["cancel_date"] < cancels_known_before]
    cancelled = applied.groupby("sale_row")["qty"].sum().reindex(sales.index, fill_value=0)
    net_qty = sales["Quantity"] - cancelled
    out = sales.assign(net_qty=net_qty, net_revenue=net_qty * sales["Price"])
    return out.loc[out["net_qty"] > 0]


def customer_table(tx: pd.DataFrame) -> pd.DataFrame:
    """One descriptive full-period row per customer; Phase 2 rebuilds cutoff-safe values."""
    gross = tx.loc[~tx["is_cancel"]].groupby("Customer ID")
    cancel = tx.loc[tx["is_cancel"]].groupby("Customer ID")
    all_tx = tx.groupby("Customer ID")
    table = pd.DataFrame({
        "first_purchase": gross["InvoiceDate"].min(),
        "last_purchase": gross["InvoiceDate"].max(),
        "invoice_count": gross["Invoice"].nunique(),
        "gross_sales": gross["revenue"].sum(),
        "cancelled_value": -cancel["revenue"].sum(),
        "net_revenue": all_tx["revenue"].sum(),
        "country_count": all_tx["Country"].nunique(),
        "latest_country_full_period": all_tx["Country"].last(),
    }).fillna({"invoice_count": 0, "gross_sales": 0, "cancelled_value": 0})
    table["invoice_count"] = table["invoice_count"].astype(int)
    threshold = float(table["net_revenue"].quantile(0.99))
    table["wholesale_flag"] = table["net_revenue"].gt(threshold)
    table = table.reset_index()
    assert np.isclose(table["net_revenue"].sum(), tx["revenue"].sum(), rtol=0, atol=0.01)
    return table


def main():
    REPORTS.mkdir(exist_ok=True)
    raw = load_raw()
    tx, audit = clean(raw)
    alloc = match_cancellations(tx)
    customers = customer_table(tx)
    tx.to_csv(OUT / "transactions_clean_net.csv", index=False, date_format="%Y-%m-%d %H:%M:%S")
    customers.to_csv(OUT / "customers_clean_net.csv", index=False, date_format="%Y-%m-%d %H:%M:%S")
    audit.to_csv(REPORTS / "phase1_row_audit_net.csv", index=False)
    monthly = tx.groupby(tx["InvoiceDate"].dt.strftime("%Y-%m"))["revenue"].sum().rename("net_revenue").reset_index()
    monthly.columns = ["month", "net_revenue"]
    monthly.to_csv(REPORTS / "phase1_monthly_revenue_net.csv", index=False)
    q4 = monthly.assign(month_num=pd.to_datetime(monthly["month"]).dt.month)
    q4_mean = float(q4.loc[q4["month_num"].isin([10, 11, 12]), "net_revenue"].mean())
    other_mean = float(q4.loc[~q4["month_num"].isin([10, 11, 12]), "net_revenue"].mean())
    summary = {
        "raw_rows": int(len(raw)), "clean_rows": int(len(tx)), "removed_rows": int(len(raw) - len(tx)),
        "raw_revenue": float(raw["revenue"].sum()), "clean_net_revenue": float(tx["revenue"].sum()),
        "row_and_revenue_reconcile": True, "unique_customers": int(len(customers)),
        "cancellation_units_matched": int(alloc["qty"].sum()),
        "cancellation_units_total": int(-tx.loc[tx["is_cancel"], "Quantity"].sum()),
        "cancellation_units_unmatched": int(-tx.loc[tx["is_cancel"], "Quantity"].sum() - alloc["qty"].sum()),
        "cancellation_matching_rule": "allocate negative quantities to the most recent earlier sale of the same customer and product",
        "wholesale_rule": "flag customer net revenue above the 99th percentile; do not remove",
        "wholesale_flag_scope": "descriptive full-period table only; Phase 2 recomputes the flag at each cutoff",
        "wholesale_threshold": float(customers["net_revenue"].quantile(0.99)),
        "wholesale_customers_flagged": int(customers["wholesale_flag"].sum()),
        "multi_country_customers": int(customers["country_count"].gt(1).sum()),
        "date_min": str(tx["InvoiceDate"].min()), "date_max": str(tx["InvoiceDate"].max()),
        "q4_definition": "calendar October, November, December",
        "q4_mean_monthly_net_revenue": q4_mean, "other_mean_monthly_net_revenue": other_mean,
        "q4_to_other_month_ratio": q4_mean / other_mean if other_mean else None,
        "q4_caveat": "descriptive only; December 2011 is partial, so do not interpret as a causal seasonal lift",
    }
    (REPORTS / "phase1_summary_net.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    audit_lines = ["| step | rows | revenue |", "|---|---:|---:|"]
    audit_lines.extend(f"| {row.step} | {row.rows:,} | ${row.revenue:,.2f} |"
                       for row in audit.itertuples(index=False))
    audit_md = [
        "# Phase 1: data quality and cleaning",
        "",
        f"Combined workbook rows: {len(raw):,}. Rows retained after cleaning: {len(tx):,}. Customer table: {len(customers):,} customers.",
        "",
        "Every input row is assigned to exactly one removal or keep reason. Row counts and revenue reconcile to the raw input.",
        "",
        *audit_lines,
        "",
        f"Matched {summary['cancellation_units_matched']:,} of {summary['cancellation_units_total']:,} cancellation units; {summary['cancellation_units_unmatched']:,} could not be matched to an earlier sale in the file.",
        "",
        f"Wholesale slice: flag net revenue above the full-period 99th percentile (${summary['wholesale_threshold']:,.2f}); keep these customers. Phase 2 recomputes this flag using only information known at each cutoff.",
        "",
        f"Q4 is October–December. Its descriptive mean monthly net revenue is ${q4_mean:,.2f}, compared with ${other_mean:,.2f} in other months. December 2011 is partial, so this is descriptive and not a causal seasonal estimate.",
    ]
    (REPORTS / "phase1_data_quality.md").write_text("\n".join(audit_md) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("\nRow audit:\n", audit.to_string(index=False))


if __name__ == "__main__":
    main()
