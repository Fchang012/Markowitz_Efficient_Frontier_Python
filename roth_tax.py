"""Pure federal income tax calculation helpers for Traditional-to-Roth IRA conversions."""

from __future__ import annotations

import csv
from datetime import date
import io
import math
from typing import Any

import pandas as pd

DEFAULT_TAX_YEAR = 2026

FILING_STATUSES = ("Single", "Married Filing Jointly")

BRACKET_COL_RATE = "Tax Rate (%)"
BRACKET_COL_MIN = "Min Income ($)"
BRACKET_COL_MAX = "Max Income ($)"

# IRS Revenue Procedure 2025-32 (Tax Year 2026)
DEFAULT_STANDARD_DEDUCTION: dict[str, float] = {
    "Single": 16100.0,
    "Married Filing Jointly": 32200.0,
}

DEFAULT_TAX_BRACKETS: dict[str, list[tuple[float, float, float | None]]] = {
    "Single": [
        (10.0, 0.0, 12400.0),
        (12.0, 12400.0, 50400.0),
        (22.0, 50400.0, 105700.0),
        (24.0, 105700.0, 201775.0),
        (32.0, 201775.0, 256225.0),
        (35.0, 256225.0, 640600.0),
        (37.0, 640600.0, None),
    ],
    "Married Filing Jointly": [
        (10.0, 0.0, 24800.0),
        (12.0, 24800.0, 100800.0),
        (22.0, 100800.0, 211400.0),
        (24.0, 211400.0, 403550.0),
        (32.0, 403550.0, 512450.0),
        (35.0, 512450.0, 768700.0),
        (37.0, 768700.0, None),
    ],
}

BREAKDOWN_COLUMNS = [
    "Tax Bracket",
    "Income Range",
    "Baseline Income ($)",
    "Roth Conversion ($)",
    "Total Taxable ($)",
    "Baseline Tax ($)",
    "Conversion Tax ($)",
    "Total Tax ($)",
    "Remaining Room ($)",
]


def _validate_filing_status(filing_status: str) -> None:
    if filing_status not in DEFAULT_TAX_BRACKETS:
        raise ValueError(
            f"Unsupported filing status {filing_status!r}. Expected one of {FILING_STATUSES}."
        )


def get_default_standard_deduction(filing_status: str) -> float:
    """Return the default IRS standard deduction for the given filing status."""
    _validate_filing_status(filing_status)
    return float(DEFAULT_STANDARD_DEDUCTION[filing_status])


def get_default_brackets_df(filing_status: str) -> pd.DataFrame:
    """Return a fresh DataFrame of default IRS brackets for the given filing status."""
    _validate_filing_status(filing_status)
    rows = [
        {
            BRACKET_COL_RATE: float(rate),
            BRACKET_COL_MIN: float(min_inc),
            BRACKET_COL_MAX: float("nan") if max_inc is None else float(max_inc),
        }
        for rate, min_inc, max_inc in DEFAULT_TAX_BRACKETS[filing_status]
    ]
    df = pd.DataFrame(rows, columns=[BRACKET_COL_RATE, BRACKET_COL_MIN, BRACKET_COL_MAX])
    return df.astype("float64")


def normalize_brackets(brackets_df: pd.DataFrame | None) -> tuple[list[dict[str, float]], list[str]]:
    """Clean, validate, and sort user-edited tax brackets into normalized dicts."""
    warnings: list[str] = []
    if brackets_df is None or brackets_df.empty:
        warnings.append("Tax bracket table is empty. Add at least one bracket row to compute federal tax.")
        return [], warnings

    required_cols = {BRACKET_COL_RATE, BRACKET_COL_MIN, BRACKET_COL_MAX}
    if not required_cols.issubset(set(brackets_df.columns)):
        missing = sorted(required_cols - set(brackets_df.columns))
        warnings.append(f"Tax bracket table is missing required columns: {', '.join(missing)}.")
        return [], warnings

    working = brackets_df[[BRACKET_COL_RATE, BRACKET_COL_MIN, BRACKET_COL_MAX]].copy()
    for col in (BRACKET_COL_RATE, BRACKET_COL_MIN, BRACKET_COL_MAX):
        working[col] = pd.to_numeric(working[col], errors="coerce")

    cleaned: list[dict[str, float]] = []
    for pos, (_, row) in enumerate(working.iterrows(), start=1):
        rate_val = row[BRACKET_COL_RATE]
        min_val = row[BRACKET_COL_MIN]
        max_val = row[BRACKET_COL_MAX]

        if pd.isna(rate_val) or pd.isna(min_val):
            warnings.append(f"Skipped bracket row {pos} because Tax Rate (%) or Min Income ($) is blank.")
            continue

        rate_pct = float(rate_val)
        if rate_pct < 0.0:
            warnings.append(f"Bracket row {pos} had a negative tax rate ({rate_pct:.2f}%); clamped to 0%.")
            rate_pct = 0.0
        elif rate_pct > 100.0:
            warnings.append(f"Bracket row {pos} exceeded 100% ({rate_pct:.2f}%); clamped to 100%.")
            rate_pct = 100.0

        min_income = float(min_val)
        if min_income < 0.0:
            warnings.append(f"Bracket row {pos} had negative Min Income (${min_income:,.2f}); clamped to $0.")
            min_income = 0.0

        max_income = math.inf if pd.isna(max_val) else float(max_val)
        if max_income <= min_income:
            warnings.append(
                f"Skipped bracket row {pos} because Max Income (${max_income:,.2f}) must exceed Min Income (${min_income:,.2f})."
            )
            continue

        cleaned.append(
            {
                "rate_pct": rate_pct,
                "rate": rate_pct / 100.0,
                "min_income": min_income,
                "max_income": max_income,
            }
        )

    if not cleaned:
        warnings.append("No valid tax brackets remain after validation.")
        return [], warnings

    cleaned.sort(key=lambda b: (b["min_income"], b["max_income"]))

    resolved: list[dict[str, float]] = [cleaned[0]]
    running_max = cleaned[0]["max_income"]

    for curr in cleaned[1:]:
        if math.isinf(running_max) or curr["min_income"] < running_max:
            max_str = "Unlimited" if math.isinf(running_max) else f"${running_max:,.0f}"
            curr_max_str = "Unlimited" if math.isinf(curr["max_income"]) else f"${curr['max_income']:,.0f}"
            if curr["max_income"] <= running_max:
                warnings.append(
                    f"Overlapping bracket ${curr['min_income']:,.0f}–{curr_max_str} "
                    f"({curr['rate_pct']:g}%) is fully covered by earlier brackets (up to {max_str}) "
                    "and was skipped."
                )
            else:
                warnings.append(
                    f"Overlapping brackets detected: adjusted ${curr['min_income']:,.0f}+ "
                    f"({curr['rate_pct']:g}%) floor to {max_str} to prevent double-taxation."
                )
                resolved.append({**curr, "min_income": running_max})
                running_max = curr["max_income"]
        else:
            if curr["min_income"] > running_max:
                warnings.append(
                    f"Gap detected between ${running_max:,.0f} and ${curr['min_income']:,.0f}; "
                    "income in that range is taxed at 0%."
                )
            resolved.append(curr)
            running_max = curr["max_income"]

    return resolved, warnings


def compute_baseline_income(
    prior_agi: float,
    income_adjustment: float,
    deduction: float,
) -> dict[str, float]:
    """Compute projected AGI, baseline taxable income, and any unused deduction."""
    projected_agi = max(0.0, float(prior_agi) + float(income_adjustment))
    effective_deduction = max(0.0, float(deduction))
    baseline_taxable_income = max(0.0, projected_agi - effective_deduction)
    unused_deduction = max(0.0, effective_deduction - projected_agi)
    return {
        "projected_agi": projected_agi,
        "effective_deduction": effective_deduction,
        "baseline_taxable_income": baseline_taxable_income,
        "unused_deduction": unused_deduction,
    }


def calculate_progressive_tax(taxable_income: float, brackets: list[dict[str, float]]) -> float:
    """Calculate total federal ordinary income tax across progressive brackets."""
    income = float(taxable_income)
    if income <= 0.0 or not brackets:
        return 0.0

    total_tax = 0.0
    for b in brackets:
        lower = max(0.0, b["min_income"])
        upper = b["max_income"]
        taxable_in_bracket = max(0.0, min(income, upper) - lower)
        total_tax += taxable_in_bracket * b["rate"]
    return total_tax


def compute_bracket_headroom(
    total_taxable_income: float,
    brackets: list[dict[str, float]],
    remaining_unused_deduction: float = 0.0,
) -> dict[str, Any]:
    """Determine remaining conversion headroom before entering the next higher tax bracket."""
    if not brackets:
        return {
            "in_deduction_zone": False,
            "headroom": None,
            "current_rate_pct": None,
            "next_rate_pct": None,
            "next_bracket_room": None,
            "is_top_bracket": False,
            "at_bracket_ceiling": False,
        }

    eps = 1e-9
    cent_tol = 0.005

    first = brackets[0]
    first_room = (first["max_income"] - first["min_income"]) if math.isfinite(first["max_income"]) else None

    if remaining_unused_deduction >= cent_tol:
        return {
            "in_deduction_zone": True,
            "headroom": float(remaining_unused_deduction) + max(0.0, float(first["min_income"])),
            "current_rate_pct": 0.0,
            "next_rate_pct": first["rate_pct"],
            "next_bracket_room": first_room,
            "is_top_bracket": False,
            "at_bracket_ceiling": False,
        }

    income = max(0.0, float(total_taxable_income))

    if income < first["min_income"] - eps:
        return {
            "in_deduction_zone": False,
            "headroom": first["min_income"] - income,
            "current_rate_pct": 0.0,
            "next_rate_pct": first["rate_pct"],
            "next_bracket_room": first_room,
            "is_top_bracket": False,
            "at_bracket_ceiling": False,
        }

    for i, b in enumerate(brackets):
        if b["min_income"] - eps <= income <= b["max_income"] + eps:
            end_idx = i
            while (
                end_idx + 1 < len(brackets)
                and abs(brackets[end_idx + 1]["min_income"] - brackets[end_idx]["max_income"]) <= eps
                and brackets[end_idx + 1]["rate_pct"] <= b["rate_pct"] + 1e-9
            ):
                end_idx += 1

            effective_max = brackets[end_idx]["max_income"]
            next_b = brackets[end_idx + 1] if end_idx + 1 < len(brackets) else None
            next_rate_pct: float | None = None
            next_room: float | None = None
            if next_b is not None:
                if math.isfinite(effective_max) and next_b["min_income"] > effective_max + eps:
                    next_rate_pct = 0.0
                    next_room = next_b["min_income"] - effective_max
                else:
                    next_rate_pct = next_b["rate_pct"]
                    next_end = end_idx + 1
                    while (
                        next_end + 1 < len(brackets)
                        and abs(brackets[next_end + 1]["min_income"] - brackets[next_end]["max_income"]) <= eps
                        and brackets[next_end + 1]["rate_pct"] <= next_b["rate_pct"] + 1e-9
                    ):
                        next_end += 1
                    next_max = brackets[next_end]["max_income"]
                    next_room = (next_max - next_b["min_income"]) if math.isfinite(next_max) else None

            if math.isinf(effective_max):
                return {
                    "in_deduction_zone": False,
                    "headroom": None,
                    "current_rate_pct": b["rate_pct"],
                    "next_rate_pct": None,
                    "next_bracket_room": None,
                    "is_top_bracket": True,
                    "at_bracket_ceiling": False,
                }
            raw_headroom = max(0.0, effective_max - income)
            at_ceiling = raw_headroom < cent_tol
            headroom = 0.0 if at_ceiling else raw_headroom
            return {
                "in_deduction_zone": False,
                "headroom": headroom,
                "current_rate_pct": b["rate_pct"],
                "next_rate_pct": next_rate_pct,
                "next_bracket_room": next_room,
                "is_top_bracket": False,
                "at_bracket_ceiling": at_ceiling,
            }
        if i + 1 < len(brackets) and b["max_income"] + eps < income < brackets[i + 1]["min_income"] - eps:
            next_b = brackets[i + 1]
            next_room = (
                (next_b["max_income"] - next_b["min_income"])
                if math.isfinite(next_b["max_income"])
                else None
            )
            return {
                "in_deduction_zone": False,
                "headroom": next_b["min_income"] - income,
                "current_rate_pct": 0.0,
                "next_rate_pct": next_b["rate_pct"],
                "next_bracket_room": next_room,
                "is_top_bracket": False,
                "at_bracket_ceiling": False,
            }

    if math.isfinite(brackets[-1]["max_income"]) and income > brackets[-1]["max_income"] + eps:
        return {
            "in_deduction_zone": False,
            "headroom": 0.0,
            "current_rate_pct": 0.0,
            "next_rate_pct": None,
            "next_bracket_room": None,
            "is_top_bracket": True,
            "at_bracket_ceiling": True,
        }

    return {
        "in_deduction_zone": False,
        "headroom": None,
        "current_rate_pct": None,
        "next_rate_pct": None,
        "next_bracket_room": None,
        "is_top_bracket": False,
        "at_bracket_ceiling": False,
    }


def calculate_roth_conversion_taxes(
    prior_agi: float,
    income_adjustment: float,
    deduction: float,
    conversion_amount: float,
    withholdings: float,
    estimated_payments: float,
    brackets_df: pd.DataFrame | None,
) -> dict[str, Any]:
    """Compute baseline vs. post-conversion federal income tax, net IRS payment, headroom, and breakdown."""
    brackets, warnings = normalize_brackets(brackets_df)
    baseline = compute_baseline_income(prior_agi, income_adjustment, deduction)

    projected_agi = baseline["projected_agi"]
    effective_deduction = baseline["effective_deduction"]
    baseline_taxable_income = baseline["baseline_taxable_income"]
    unused_deduction = baseline["unused_deduction"]

    clean_conversion = max(0.0, float(conversion_amount))
    clean_withholdings = max(0.0, float(withholdings))
    clean_est_payments = max(0.0, float(estimated_payments))

    total_agi = projected_agi + clean_conversion
    deduction_absorbed_by_conversion = min(clean_conversion, unused_deduction)
    remaining_unused_deduction = max(0.0, unused_deduction - clean_conversion)
    total_taxable_income = max(0.0, total_agi - effective_deduction)

    baseline_tax = calculate_progressive_tax(baseline_taxable_income, brackets)
    total_tax = calculate_progressive_tax(total_taxable_income, brackets)
    conversion_tax = total_tax - baseline_tax

    total_payments = clean_withholdings + clean_est_payments
    net_tax_due = total_tax - total_payments

    effective_baseline_rate = (
        (baseline_tax / baseline_taxable_income * 100.0) if baseline_taxable_income > 0.0 else 0.0
    )
    effective_total_rate = (
        (total_tax / total_taxable_income * 100.0) if total_taxable_income > 0.0 else 0.0
    )
    effective_conversion_rate = (
        (conversion_tax / clean_conversion * 100.0) if clean_conversion > 0.0 else 0.0
    )

    if brackets and math.isfinite(brackets[-1]["max_income"]) and total_taxable_income > brackets[-1]["max_income"]:
        warnings.append(
            f"Total projected taxable income (${total_taxable_income:,.2f}) exceeds the highest defined "
            f"bracket ceiling (${brackets[-1]['max_income']:,.2f}). Leave Max Income ($) blank on the top bracket "
            "if there is no upper cap."
        )

    rows: list[dict[str, Any]] = []
    if deduction_absorbed_by_conversion > 0.0:
        rows.append(
            {
                "Tax Bracket": "0% (Unused Deduction)",
                "Income Range": "Tax-Free Deduction Space",
                "Baseline Income ($)": 0.0,
                "Roth Conversion ($)": deduction_absorbed_by_conversion,
                "Total Taxable ($)": 0.0,
                "Baseline Tax ($)": 0.0,
                "Conversion Tax ($)": 0.0,
                "Total Tax ($)": 0.0,
                "Remaining Room ($)": remaining_unused_deduction,
            }
        )

    def _append_uncovered_row(label: str, u_min: float, u_max: float) -> None:
        base_slice = max(0.0, min(baseline_taxable_income, u_max) - u_min)
        total_slice = max(0.0, min(total_taxable_income, u_max) - u_min)
        if total_slice <= 0.0:
            return
        conv_slice = max(0.0, total_slice - base_slice)
        remaining_room = (
            float("nan") if math.isinf(u_max) else max(0.0, (u_max - u_min) - total_slice)
        )
        income_range = f"${u_min:,.0f}+" if math.isinf(u_max) else f"${u_min:,.0f} – ${u_max:,.0f}"
        rows.append(
            {
                "Tax Bracket": label,
                "Income Range": income_range,
                "Baseline Income ($)": base_slice,
                "Roth Conversion ($)": conv_slice,
                "Total Taxable ($)": total_slice,
                "Baseline Tax ($)": 0.0,
                "Conversion Tax ($)": 0.0,
                "Total Tax ($)": 0.0,
                "Remaining Room ($)": remaining_room,
            }
        )

    cursor = 0.0
    for b in brackets:
        b_min = max(0.0, b["min_income"])
        b_max = b["max_income"]
        if b_min > cursor:
            _append_uncovered_row("0% (Uncovered Gap)", cursor, b_min)

        base_slice = max(0.0, min(baseline_taxable_income, b_max) - b_min)
        total_slice = max(0.0, min(total_taxable_income, b_max) - b_min)
        conv_slice = max(0.0, total_slice - base_slice)

        base_tax_slice = base_slice * b["rate"]
        total_tax_slice = total_slice * b["rate"]
        conv_tax_slice = total_tax_slice - base_tax_slice

        remaining_room = (
            float("nan") if math.isinf(b_max) else max(0.0, (b_max - b_min) - total_slice)
        )
        income_range = f"${b_min:,.0f}+" if math.isinf(b_max) else f"${b_min:,.0f} – ${b_max:,.0f}"

        rows.append(
            {
                "Tax Bracket": f"{b['rate_pct']:g}%",
                "Income Range": income_range,
                "Baseline Income ($)": base_slice,
                "Roth Conversion ($)": conv_slice,
                "Total Taxable ($)": total_slice,
                "Baseline Tax ($)": base_tax_slice,
                "Conversion Tax ($)": conv_tax_slice,
                "Total Tax ($)": total_tax_slice,
                "Remaining Room ($)": remaining_room,
            }
        )
        cursor = b_max

    if brackets and math.isfinite(cursor) and total_taxable_income > cursor:
        _append_uncovered_row("0% (Above Max Bracket)", cursor, math.inf)

    breakdown_df = pd.DataFrame(rows, columns=BREAKDOWN_COLUMNS)
    headroom_info = compute_bracket_headroom(
        total_taxable_income=total_taxable_income,
        brackets=brackets,
        remaining_unused_deduction=remaining_unused_deduction,
    )

    return {
        "projected_agi": projected_agi,
        "effective_deduction": effective_deduction,
        "baseline_taxable_income": baseline_taxable_income,
        "unused_deduction": unused_deduction,
        "deduction_absorbed_by_conversion": deduction_absorbed_by_conversion,
        "remaining_unused_deduction": remaining_unused_deduction,
        "conversion_amount": clean_conversion,
        "total_agi": total_agi,
        "total_taxable_income": total_taxable_income,
        "baseline_tax": baseline_tax,
        "total_tax": total_tax,
        "conversion_tax": conversion_tax,
        "withholdings": clean_withholdings,
        "estimated_payments": clean_est_payments,
        "total_payments": total_payments,
        "net_tax_due": net_tax_due,
        "effective_baseline_rate": effective_baseline_rate,
        "effective_total_rate": effective_total_rate,
        "effective_conversion_rate": effective_conversion_rate,
        "headroom_info": headroom_info,
        "breakdown_df": breakdown_df,
        "brackets": brackets,
        "warnings": warnings,
    }


def _format_currency(value: float) -> str:
    """Format a dollar value with any minus sign placed before the dollar sign."""
    amount = round(float(value), 2)
    if amount == 0.0:
        amount = 0.0
    if amount < 0.0:
        return f"-${abs(amount):,.2f}"
    return f"${amount:,.2f}"


def build_roth_summary_csv(
    filing_status: str,
    prior_agi: float,
    income_adjustment: float,
    deduction_type: str,
    result: dict[str, Any],
    as_of_date: str | None = None,
) -> str:
    """Serialize all Roth conversion inputs, tax results, brackets, and breakdown into a CSV string."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")

    report_date = as_of_date or date.today().isoformat()
    net_due = round(float(result["net_tax_due"]), 2)
    if net_due == 0.0:
        net_due = 0.0
    if net_due > 0.0:
        payment_status = "Payment Due"
        due_str = _format_currency(net_due)
        refund_str = "$0.00"
    elif net_due < 0.0:
        payment_status = "Overpaid - Refund Expected"
        due_str = "$0.00"
        refund_str = _format_currency(abs(net_due))
    else:
        payment_status = "Fully Covered"
        due_str = "$0.00"
        refund_str = "$0.00"

    headroom_info = result["headroom_info"]
    cur_rate = headroom_info["current_rate_pct"]
    next_rate = headroom_info["next_rate_pct"]
    headroom_val = headroom_info["headroom"]

    cur_rate_str = "N/A" if cur_rate is None else f"{cur_rate:g}%"
    next_rate_str = "None" if next_rate is None else f"{next_rate:g}%"
    if headroom_info["is_top_bracket"] and headroom_val is None:
        headroom_str = "Top Bracket (Unlimited)"
    elif headroom_val is None:
        headroom_str = "N/A"
    else:
        headroom_str = _format_currency(headroom_val)

    writer.writerow(["Inputs & Assumptions", ""])
    writer.writerow(["Field", "Value"])
    writer.writerows(
        [
            ["Report Date", report_date],
            ["Filing Status", filing_status],
            ["Prior-Year Adjusted Gross Income (AGI)", _format_currency(prior_agi)],
            ["Expected Income Adjustment (+/-)", _format_currency(income_adjustment)],
            ["Projected Pre-Conversion AGI", _format_currency(result["projected_agi"])],
            ["Deduction Type", deduction_type],
            ["Deduction Amount", _format_currency(result["effective_deduction"])],
            ["Baseline Taxable Income", _format_currency(result["baseline_taxable_income"])],
            ["Planned Roth Conversion", _format_currency(result["conversion_amount"])],
            ["Total Projected AGI (with Roth)", _format_currency(result["total_agi"])],
            ["Total Projected Taxable Income (with Roth)", _format_currency(result["total_taxable_income"])],
            ["Expected Federal Tax Withholdings", _format_currency(result["withholdings"])],
            ["Quarterly Estimated Tax Payments Made", _format_currency(result["estimated_payments"])],
            ["Total Withholdings & Estimated Payments", _format_currency(result["total_payments"])],
        ]
    )

    writer.writerow([])
    writer.writerow(["Calculated Tax Summary", ""])
    writer.writerow(["Metric", "Value"])
    writer.writerows(
        [
            ["Baseline Federal Tax (No Conversion)", _format_currency(result["baseline_tax"])],
            ["Baseline Effective Tax Rate (% of Taxable)", f"{result['effective_baseline_rate']:.2f}%"],
            ["Estimated Tax Added by Roth Conversion", _format_currency(result["conversion_tax"])],
            ["Roth Conversion Effective Tax Rate (%)", f"{result['effective_conversion_rate']:.2f}%"],
            ["Total Projected Federal Tax", _format_currency(result["total_tax"])],
            ["Total Effective Tax Rate (% of Taxable)", f"{result['effective_total_rate']:.2f}%"],
            ["Net Estimated IRS Payment Due", due_str],
            ["Estimated Overpayment / Refund", refund_str],
            ["Payment Status", payment_status],
            ["Deduction Absorbed by Conversion", _format_currency(result["deduction_absorbed_by_conversion"])],
            ["Remaining Unused Deduction", _format_currency(result["remaining_unused_deduction"])],
            ["Current Marginal Tax Rate (%)", cur_rate_str],
            ["Current Bracket Headroom", headroom_str],
            ["Next Tax Bracket Rate (%)", next_rate_str],
        ]
    )

    writer.writerow([])
    writer.writerow(["Tax Brackets Used", "", ""])
    writer.writerow([BRACKET_COL_RATE, BRACKET_COL_MIN, BRACKET_COL_MAX])
    for b in result["brackets"]:
        max_str = "Unlimited" if math.isinf(b["max_income"]) else f"{b['max_income']:.2f}"
        writer.writerow([f"{b['rate_pct']:g}", f"{b['min_income']:.2f}", max_str])

    bd_df: pd.DataFrame = result["breakdown_df"]
    if not bd_df.empty:
        writer.writerow([])
        writer.writerow(["Bracket-by-Bracket Tax Breakdown"] + [""] * (len(BREAKDOWN_COLUMNS) - 1))
        writer.writerow(BREAKDOWN_COLUMNS)
        dollar_cols = [
            "Baseline Income ($)",
            "Roth Conversion ($)",
            "Total Taxable ($)",
            "Baseline Tax ($)",
            "Conversion Tax ($)",
            "Total Tax ($)",
        ]
        for _, row in bd_df.iterrows():
            rem_val = row["Remaining Room ($)"]
            rem_str = "Unlimited" if pd.isna(rem_val) else f"{float(rem_val):.2f}"
            writer.writerow(
                [row["Tax Bracket"], row["Income Range"]]
                + [f"{float(row[col]):.2f}" for col in dollar_cols]
                + [rem_str]
            )
        writer.writerow(
            ["Total", "All Brackets"]
            + [f"{float(bd_df[col].sum()):.2f}" for col in dollar_cols]
            + ["—"]
        )

    if result["warnings"]:
        writer.writerow([])
        writer.writerow(["Warnings"])
        for warn_msg in result["warnings"]:
            writer.writerow([warn_msg])

    return buf.getvalue()
