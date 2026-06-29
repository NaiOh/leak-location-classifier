import io
import streamlit as st
import pandas as pd
from classifier import process_excel, SOURCE_LABELS

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Leak Location Classifier",
    page_icon="🔍",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
/* Metric cards */
[data-testid="metric-container"] {
    background: #f8f9fa;
    border: 1px solid #e9ecef;
    border-radius: 8px;
    padding: 12px 16px;
}
/* Source badge colours */
.badge-good      { background:#d1fae5; color:#065f46; padding:2px 8px; border-radius:12px; font-size:12px; font-weight:600; }
.badge-feedback  { background:#dbeafe; color:#1e40af; padding:2px 8px; border-radius:12px; font-size:12px; font-weight:600; }
.badge-primary   { background:#fef3c7; color:#92400e; padding:2px 8px; border-radius:12px; font-size:12px; font-weight:600; }
.badge-secondary { background:#ede9fe; color:#5b21b6; padding:2px 8px; border-radius:12px; font-size:12px; font-weight:600; }
.badge-fallback  { background:#f3f4f6; color:#374151; padding:2px 8px; border-radius:12px; font-size:12px; font-weight:600; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🔍 Leak Location Classifier")
st.caption("Upload an Excel file to classify leak locations using the versioned spec logic (v2.1)")

st.divider()

# ---------------------------------------------------------------------------
# Sidebar — Logic reference
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Classification logic")
    st.markdown("""
**Priority order (per spec §4)**

1. 🟢 **Good feedback** — Reuses prediction from the most recent prior run where result = `good`
2. 🔵 **Structured feedback** — Extracts `should be <X>` from comment/feedback columns
3. 🟡 **Primary evidence** — Explicit leaking component in `remarks`
4. 🟣 **Secondary evidence** — `system_part`, location fields (direct mapping only)
5. ⚪ **Fallback** — Uses `leak_location` field as-is

---
**Component mapping**

| Keyword | Classification |
|---------|---------------|
| lantern, gaslight | Gas Lamp |
| regulator, meter, riser | Meter Setting |
| valve, stem, lwc, packing | Valve |
| tee, cap, elbow, coupling | Non-Controllable Fitting |
| service line, service | Service |
| pipe, main | Pipe |
""")

# ---------------------------------------------------------------------------
# File upload
# ---------------------------------------------------------------------------
uploaded = st.file_uploader(
    "Choose an Excel file",
    type=["xlsx", "xls"],
    help="Supports .xlsx files with one or multiple sheets",
)

if uploaded is None:
    st.info("Upload an Excel file above to get started.")
    st.stop()

# ---------------------------------------------------------------------------
# Process file
# ---------------------------------------------------------------------------
with st.spinner("Classifying leak locations…"):
    try:
        result_df, display_df, version_col, stats, sheet_names = process_excel(uploaded)
    except Exception as e:
        st.error(f"Error processing file: {e}")
        st.stop()

st.success(f"✅ Classified **{stats['total']}** rows across **{len(sheet_names)}** sheet(s) — output column: `{version_col}`")

# ---------------------------------------------------------------------------
# Summary metrics
# ---------------------------------------------------------------------------
st.subheader("Summary")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total rows",          stats["total"])
c2.metric("Good feedback",       stats["good"],     help="Reused from a prior 'good' result")
c3.metric("Structured feedback", stats["feedback"], help="Extracted from 'should be X' comments")
c4.metric("Logic applied",       stats["primary"] + stats["secondary"], help="Primary + secondary evidence")
c5.metric("Fallback",            stats["fallback"], help="Used leak_location field directly")

# ---------------------------------------------------------------------------
# Source breakdown bar chart
# ---------------------------------------------------------------------------
source_counts = display_df["_source"].value_counts()
chart_df = pd.DataFrame({
    "Source": [SOURCE_LABELS.get(s, s) for s in source_counts.index],
    "Count":  source_counts.values,
})
with st.expander("Source breakdown chart", expanded=False):
    st.bar_chart(chart_df.set_index("Source"))

st.divider()

# ---------------------------------------------------------------------------
# Results table
# ---------------------------------------------------------------------------
st.subheader("Results preview")

# Filter controls
col_filter, col_search = st.columns([3, 2])
with col_filter:
    source_options = ["All"] + list(SOURCE_LABELS.values())
    selected_source = st.selectbox("Filter by source", source_options)
with col_search:
    search_term = st.text_input("Search leak no or prediction", placeholder="e.g. 26819 or valve")

# Apply filters
filtered = display_df.copy()
if selected_source != "All":
    src_key = next(k for k, v in SOURCE_LABELS.items() if v == selected_source)
    filtered = filtered[filtered["_source"] == src_key]
if search_term:
    mask = (
        filtered["leak_no"].astype(str).str.contains(search_term, case=False, na=False) |
        filtered[version_col].astype(str).str.contains(search_term, case=False, na=False)
    )
    filtered = filtered[mask]

# Build styled display dataframe
def _badge(src: str) -> str:
    label = SOURCE_LABELS.get(src, src)
    cls = f"badge-{src}"
    return f'<span class="{cls}">{label}</span>'

display_cols = ["leak_no", version_col, "_source"]
show_df = filtered[display_cols].copy()
show_df["Source"] = show_df["_source"].apply(_badge)
show_df = show_df.drop(columns=["_source"]).rename(columns={version_col: "Prediction"})

st.write(
    show_df.to_html(escape=False, index=False),
    unsafe_allow_html=True,
)
st.caption(f"Showing {len(filtered):,} of {len(display_df):,} rows")

st.divider()

# ---------------------------------------------------------------------------
# Prediction distribution
# ---------------------------------------------------------------------------
with st.expander("Prediction distribution", expanded=False):
    pred_counts = display_df[version_col].value_counts().reset_index()
    pred_counts.columns = ["Prediction", "Count"]
    pred_counts["Percentage"] = (pred_counts["Count"] / len(display_df) * 100).round(1).astype(str) + "%"
    st.dataframe(pred_counts, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
st.subheader("Download results")

output_buf = io.BytesIO()
with pd.ExcelWriter(output_buf, engine="openpyxl") as writer:
    result_df.to_excel(writer, index=False, sheet_name="Predictions")
output_buf.seek(0)

st.download_button(
    label=f"⬇️  Download predictions (.xlsx)",
    data=output_buf,
    file_name="leak_predictions.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    type="primary",
)
st.caption(f"Output contains: `leak_no` + `{version_col}` (all predictions in lowercase)")
