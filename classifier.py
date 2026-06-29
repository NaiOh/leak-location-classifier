"""
Leak Location Classification Logic — v2.1 Spec Implementation
Execution order: Good Result > Structured Feedback > Primary Evidence > Secondary Evidence > Fallback
"""

import re
import pandas as pd
from typing import Tuple


# ---------------------------------------------------------------------------
# Classification mapping (spec §8)
# ---------------------------------------------------------------------------
COMPONENT_MAP = [
    (["lantern", "gaslight", "gas light", "gas lamp"],           "gas lamp"),
    (["regulator", "meter", "riser"],                            "meter setting"),
    (["valve", "stem", "packing", "lwc", "lube cock",
      "lock cock", "meterstop", "meter stop", "curb valve"],     "valve"),
    (["tee", "cap", "elbow", "coupling", "fitting"],             "non-controllable fitting"),
    # Multi-word service terms must come before single-word "pipe"/"main"
    # to avoid "service line" partially matching on "line" only
    (["service line", "s/l", "pl. service", "pl service",
      "pe line", "pe service", "gas service", "gas services",
      "3/4\" pl", "1\" pl", "plastic service"],                  "service"),
    (["pipe", "main", "gas line", "gas main"],                   "pipe"),
]

# Single-word "service" checked separately after multi-word terms
SERVICE_EXACT = ["service"]


def _classify_text(text: str) -> str | None:
    """Return classification for explicit component keywords in text, or None."""
    if not text:
        return None
    t = text.lower()
    for keywords, result in COMPONENT_MAP:
        for kw in keywords:
            if kw in t:
                return result
    # Single-word "service" after the above (avoids false match in compound terms)
    if re.search(r'\bservice\b', t):
        return "service"
    return None


# ---------------------------------------------------------------------------
# Column helpers
# ---------------------------------------------------------------------------
def _norm(s: str) -> str:
    return re.sub(r'[\s_\-]+', '_', s.strip().lower())


def _get(row: pd.Series, *names: str) -> str:
    """Return first non-empty cell matching any of the given column name variants."""
    norm_row = {_norm(k): v for k, v in row.items()}
    for name in names:
        v = norm_row.get(_norm(name), "")
        if pd.notna(v) and str(v).strip():
            return str(v).strip()
    return ""


def _parse_version(col: str) -> Tuple[int, int]:
    m = re.search(r'v(\d+)[._](\d+)', col, re.I)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def _same_version(pred_col: str, result_col: str) -> bool:
    return _parse_version(pred_col) == _parse_version(result_col)


def _next_version(headers: list[str]) -> str:
    result_cols = [h for h in headers if re.match(r'^v\d+[._]\d+_result$', h.strip(), re.I)]
    if not result_cols:
        return "v1.0"
    result_cols.sort(key=_parse_version)
    maj, min_ = _parse_version(result_cols[-1])
    return f"v{maj}.{min_ + 1}"


# ---------------------------------------------------------------------------
# Core row classifier
# ---------------------------------------------------------------------------
SOURCE_LABELS = {
    "good":      "Good feedback",
    "feedback":  "Structured feedback",
    "primary":   "Primary evidence",
    "secondary": "Secondary evidence",
    "fallback":  "Fallback",
}


def classify_row(row: pd.Series, headers: list[str]) -> Tuple[str, str]:
    """
    Returns (prediction_lowercase, source_label).
    Follows strict priority order per spec §4.
    """
    # ------------------------------------------------------------------
    # Step 0A — Good result feedback loop (newest → oldest)
    # ------------------------------------------------------------------
    result_cols = sorted(
        [h for h in headers if re.match(r'^v\d+[._]\d+_result$', h.strip(), re.I)],
        key=_parse_version,
        reverse=True,
    )
    pred_cols = [h for h in headers if re.match(r'^v\d+[._]\d+_pred$', h.strip(), re.I)]

    for rc in result_cols:
        rv = str(row.get(rc, "")).strip().lower()
        if rv == "good":
            matching_pred = next((p for p in pred_cols if _same_version(p, rc)), None)
            if matching_pred:
                val = str(row.get(matching_pred, "")).strip().lower()
                if val:
                    return val, "good"

    # ------------------------------------------------------------------
    # Step 0B — Structured feedback override ("should be <X>")
    # ------------------------------------------------------------------
    feedback_cols = [h for h in headers if re.search(r'feedback|comment|note', h, re.I)]
    for fc in feedback_cols:
        fv = str(row.get(fc, "")).strip()
        m = re.search(r'should\s+be\s+([a-z][a-z\s\-]*)', fv, re.I)
        if m:
            return m.group(1).strip().lower(), "feedback"

    # ------------------------------------------------------------------
    # Step 1 — Primary evidence: remarks / repair_description
    # ------------------------------------------------------------------
    remarks = _get(row, "remarks", "remark", "notes")
    result = _classify_text(remarks)
    if result:
        return result, "primary"

    # repair_description is NOT used to drive classification per spec §7
    # ("Repair actions do not define failure")

    # ------------------------------------------------------------------
    # Step 2 — Secondary evidence (direct mapping only, no combining)
    # ------------------------------------------------------------------
    system_part = _get(row, "system_part").lower().strip()
    if system_part == "valve":
        return "valve", "secondary"
    if system_part in ("service", "service line"):       # ← added "service line"
        return "service", "secondary"
    if system_part in ("main", "pipe"):
        return "pipe", "secondary"

    above_other = _get(row, "above_below_ground_other", "abv_blw_gnd_other")
    result = _classify_text(above_other)
    if result:
        return result, "secondary"

    collecting_other = _get(row, "collecting_location_other", "leak_location_other")
    result = _classify_text(collecting_other)
    if result:
        return result, "secondary"

    # ------------------------------------------------------------------
    # Step 3 — Fallback: use leak_location input field as-is
    # ------------------------------------------------------------------
    fallback = _get(row, "leak_location", "Leak_Location_Final", "leak_location_final")
    if fallback:
        return fallback.lower(), "fallback"

    return "unknown", "fallback"


# ---------------------------------------------------------------------------
# DataFrame-level processing
# ---------------------------------------------------------------------------
def classify_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, str, dict]:
    """
    Classify all rows in df.
    Returns (output_df, version_col_name, stats_dict).
    """
    headers = list(df.columns)
    version_col = _next_version(headers)

    predictions = []
    sources = []
    for _, row in df.iterrows():
        pred, src = classify_row(row, headers)
        predictions.append(pred)
        sources.append(src)

    stats = {
        "total": len(df),
        "good": sources.count("good"),
        "feedback": sources.count("feedback"),
        "primary": sources.count("primary"),
        "secondary": sources.count("secondary"),
        "fallback": sources.count("fallback"),
    }

    # Identify leak_no column
    leak_no_col = next(
        (c for c in df.columns if _norm(c) in ("leak_no", "leakno", "leak_number")),
        df.columns[0],
    )

    out = pd.DataFrame({
        "leak_no": df[leak_no_col].values,
        version_col: predictions,
        "_source": sources,   # kept for UI display, stripped on export
    })
    return out, version_col, stats


def process_excel(file_obj) -> Tuple[pd.DataFrame, pd.DataFrame, str, dict, list[str]]:
    """
    Read an uploaded Excel file (file-like object), classify every sheet.
    Returns (result_df, display_df, version_col, stats, sheet_names).
    display_df includes _source for the UI; result_df is export-ready.
    """
    xl = pd.ExcelFile(file_obj)
    sheet_names = xl.sheet_names

    all_results = []
    all_stats = {"total": 0, "good": 0, "feedback": 0,
                 "primary": 0, "secondary": 0, "fallback": 0}
    version_col = "v1.0_pred"

    for sheet in sheet_names:
        df = xl.parse(sheet)
        if df.empty:
            continue
        out, vc, stats = classify_dataframe(df)
        version_col = vc + "_pred" if not vc.endswith("_pred") else vc
        # classify_dataframe already returns the pred col name without _pred
        # fix: version_col from _next_version is already "vX.Y", append _pred
        version_col = vc + "_pred"
        out = out.rename(columns={vc: version_col})
        all_results.append(out)
        for k in all_stats:
            all_stats[k] += stats.get(k, 0)

    if not all_results:
        raise ValueError("No data found in the uploaded file.")

    combined = pd.concat(all_results, ignore_index=True)
    display_df = combined.copy()
    result_df = combined.drop(columns=["_source"])
    return result_df, display_df, version_col, all_stats, sheet_names
