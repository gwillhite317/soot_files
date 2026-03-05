# app.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Ozone vs Altitude", layout="wide")

# --- Config ---
DEFAULT_PATH = r"C:/Users/mowma/Downloads/soot_STAQS_20260212_582d0e3e665f312e6e57a44eb6bc85d9/soot_STAQS_20260212_582d0e3e665f312e6e57a44eb6bc85d9_CSV.csv"
FILL_VALUES = [-9999, -9999.0, -8888, -8888.0, -7777, -7777.0]

ALT_COL = "Altitude_m_MSL"
O3_COL  = "Ozone_ppbv"

st.title("NASA SOOT STAQS — Ozone vs Altitude")

# --- Sidebar controls ---
st.sidebar.header("Controls")
path = st.sidebar.text_input("CSV path", value=DEFAULT_PATH)
bin_m = st.sidebar.slider("Altitude bin size (m)", min_value=10, max_value=500, value=50, step=10)
window = st.sidebar.slider("Rolling window (bins)", min_value=3, max_value=51, value=11, step=2)
show_ci = st.sidebar.checkbox("Show ~95% CI band (SEM)", value=True)
show_raw = st.sidebar.checkbox("Show raw scatter", value=True)

@st.cache_data(show_spinner=False)
def load_data(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path, na_values=FILL_VALUES)

try:
    df = load_data(path)
except Exception as e:
    st.error(f"Could not read CSV. Error: {e}")
    st.stop()

# --- Force numeric & clean ---
df[ALT_COL] = pd.to_numeric(df.get(ALT_COL), errors="coerce")
df[O3_COL]  = pd.to_numeric(df.get(O3_COL),  errors="coerce")

df.loc[df[O3_COL] <= 0, O3_COL] = np.nan  # negative ozone not physical
d = df.dropna(subset=[ALT_COL, O3_COL]).copy()

if d.empty:
    st.warning("No valid rows after cleaning. Check column names and fill values.")
    st.stop()

# --- Smooth profile via altitude binning ---
d["alt_bin"] = (d[ALT_COL] / bin_m).round() * bin_m

profile = (
    d.groupby("alt_bin")[O3_COL]
      .agg(mean="mean", median="median", n="size", std="std")
      .reset_index()
      .sort_values("alt_bin")
)

profile["sem"] = profile["std"] / np.sqrt(profile["n"])
profile.loc[profile["n"] < 5, ["sem"]] = np.nan

profile["mean_smooth"] = (
    profile["mean"]
    .rolling(window=window, center=True, min_periods=3)
    .mean()
)

# --- Plot styling ---
plt.rcParams.update({
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, ax = plt.subplots(figsize=(10.5, 6))

if show_raw:
    ax.scatter(d[ALT_COL], d[O3_COL], s=6, alpha=0.12, linewidths=0, label="Raw")

ax.plot(profile["alt_bin"], profile["mean"], linewidth=1.2, alpha=0.65,
        label=f"Binned mean ({bin_m} m)")
ax.plot(profile["alt_bin"], profile["mean_smooth"], linewidth=2.4,
        label=f"Smoothed profile (rolling {window} bins)")

if show_ci:
    mask = profile["sem"].notna() & profile["mean_smooth"].notna()
    ax.fill_between(
        profile.loc[mask, "alt_bin"],
        profile.loc[mask, "mean_smooth"] - 1.96 * profile.loc[mask, "sem"],
        profile.loc[mask, "mean_smooth"] + 1.96 * profile.loc[mask, "sem"],
        alpha=0.15,
        label="~95% CI (SEM)"
    )

ax.set_title("Ozone vs Altitude (cleaned)")
ax.set_xlabel("Altitude (m MSL)")
ax.set_ylabel("Ozone (ppbv)")
ax.grid(True, alpha=0.25)
ax.legend(frameon=False)

fig.tight_layout()

# --- Display in Streamlit ---
st.pyplot(fig, clear_figure=False)

with st.expander("Preview cleaned/binned data"):
    st.write("Cleaned rows:", len(d))
    st.dataframe(profile.head(30), use_container_width=True)
