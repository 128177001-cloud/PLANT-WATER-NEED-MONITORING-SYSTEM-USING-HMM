"""
Plant Watering HMM – Streamlit interface
Run with:  streamlit run app.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from hmmlearn.hmm import CategoricalHMM

# ----------------------------------------------------------------------------
# Constants (same encodings as the notebook)
# ----------------------------------------------------------------------------
OBS_MAP = {"High": 0, "Medium": 1, "Low": 2}
STATE_MAP = {"Healthy": 0, "Drying": 1, "Very Dry": 2}
OBS_LABELS = list(OBS_MAP.keys())
STATE_LABELS = list(STATE_MAP.keys())
ID_TO_STATE = {v: k for k, v in STATE_MAP.items()}

RECOMMENDATION = {
    0: "No Watering Required",
    1: "Monitor Soil Moisture",
    2: "Water the Plant",
}
REC_ICON = {0: "🟢", 1: "🟡", 2: "🔴"}

DEFAULT_START = [0.75, 0.20, 0.05]
DEFAULT_TRANS = [[0.82, 0.17, 0.01], [0.12, 0.72, 0.16], [0.04, 0.16, 0.80]]
DEFAULT_EMIT = [[0.80, 0.18, 0.02], [0.15, 0.70, 0.15], [0.02, 0.18, 0.80]]

st.set_page_config(page_title="Plant Watering HMM", page_icon="🌱", layout="wide")


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data(file) -> pd.DataFrame:
    df = pd.read_excel(file)
    df["Time"] = pd.to_datetime(df["Time"])
    df = df.sort_values("Time").reset_index(drop=True)
    df["Encoded_Observation"] = df["Observation"].map(OBS_MAP)
    if "Actual_Hidden_State" in df.columns:
        df["Encoded_Actual_State"] = df["Actual_Hidden_State"].map(STATE_MAP)
    return df


def build_model(start, trans, emit) -> CategoricalHMM:
    model = CategoricalHMM(n_components=3, n_features=3,
                           init_params="", params="", random_state=42)
    model.startprob_ = np.asarray(start, dtype=float)
    model.transmat_ = np.asarray(trans, dtype=float)
    model.emissionprob_ = np.asarray(emit, dtype=float)
    return model


def forward_filter(model: CategoricalHMM, obs: np.ndarray) -> np.ndarray:
    """Filtering probabilities P(state_t | obs_1..t) – same logic as notebook."""
    n = len(obs)
    probs = np.zeros((n, 3))
    probs[0] = model.startprob_ * model.emissionprob_[:, obs[0]]
    probs[0] /= probs[0].sum()
    for t in range(1, n):
        pred = probs[t - 1] @ model.transmat_
        probs[t] = pred * model.emissionprob_[:, obs[t]]
        probs[t] /= probs[t].sum()
    return probs


def normalise_rows(arr: np.ndarray) -> np.ndarray:
    arr = np.clip(arr, 0, None)
    sums = arr.sum(axis=-1, keepdims=True)
    sums[sums == 0] = 1
    return arr / sums


def fig_style():
    sns.set_theme(style="whitegrid")


# ----------------------------------------------------------------------------
# Sidebar – data + model parameters
# ----------------------------------------------------------------------------
st.sidebar.title("🌱 Plant HMM")
uploaded = st.sidebar.file_uploader(
    "Upload dataset (.xlsx)",
    type=["xlsx"],
    help="Needs columns: Time, Soil_Moisture_Percent, Observation "
         "(High/Medium/Low). Optional: Actual_Hidden_State, Watering_Event.",
)

st.sidebar.markdown("### HMM parameters")
st.sidebar.caption("Edit values – rows are auto-normalised to sum to 1.")

start_df = st.sidebar.data_editor(
    pd.DataFrame([DEFAULT_START], columns=STATE_LABELS, index=["Start prob."]),
    key="start", use_container_width=True,
)
trans_df = st.sidebar.data_editor(
    pd.DataFrame(DEFAULT_TRANS, index=STATE_LABELS, columns=STATE_LABELS),
    key="trans", use_container_width=True,
)
st.sidebar.caption("↑ Transition matrix (from row → to column)")
emit_df = st.sidebar.data_editor(
    pd.DataFrame(DEFAULT_EMIT, index=STATE_LABELS, columns=OBS_LABELS),
    key="emit", use_container_width=True,
)
st.sidebar.caption("↑ Emission matrix (state row → observation column)")

start_p = normalise_rows(start_df.to_numpy(float))[0]
trans_p = normalise_rows(trans_df.to_numpy(float))
emit_p = normalise_rows(emit_df.to_numpy(float))
model = build_model(start_p, trans_p, emit_p)

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.title("🌱 Plant Watering Advisor – Hidden Markov Model")
st.write(
    "Estimate the plant's hidden moisture condition (**Healthy / Drying / "
    "Very Dry**) from soil-moisture observations and get a watering recommendation."
)

tab_live, tab_data, tab_eda, tab_hmm = st.tabs(
    ["🔮 Live predictor", "📄 Data", "📊 Exploration", "🧠 HMM results"]
)

# ----------------------------------------------------------------------------
# Tab 1 – Live predictor (works without any dataset)
# ----------------------------------------------------------------------------
with tab_live:
    st.subheader("Enter recent sensor readings")
    st.caption("Oldest → newest. Readings are taken every 3 hours in the dataset.")

    if "seq" not in st.session_state:
        st.session_state.seq = ["Medium", "Low", "Low"]

    c1, c2, c3, c4 = st.columns(4)
    if c1.button("➕ High", use_container_width=True):
        st.session_state.seq.append("High")
    if c2.button("➕ Medium", use_container_width=True):
        st.session_state.seq.append("Medium")
    if c3.button("➕ Low", use_container_width=True):
        st.session_state.seq.append("Low")
    if c4.button("🗑️ Clear", use_container_width=True):
        st.session_state.seq = []

    seq = st.session_state.seq

    st.write("**Sequence:** " + (" → ".join(seq) if seq else "_empty_"))
    if seq and st.button("↩️ Remove last reading"):
        st.session_state.seq.pop()
        st.rerun()

    if seq:
        obs = np.array([OBS_MAP[o] for o in seq])
        probs = forward_filter(model, obs)
        current = probs[-1]
        state_id = int(np.argmax(current))
        viterbi = model.predict(obs.reshape(-1, 1))

        left, right = st.columns([1, 1])
        with left:
            st.metric("Current state (filtering)", ID_TO_STATE[state_id],
                      f"{current[state_id]*100:.1f}% confidence", delta_color="off")
            msg = f"{REC_ICON[state_id]} **{RECOMMENDATION[state_id]}**"
            {0: st.success, 1: st.warning, 2: st.error}[state_id](msg)
            st.caption("Viterbi (most likely full path): "
                       + " → ".join(ID_TO_STATE[int(s)] for s in viterbi))
        with right:
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.bar(STATE_LABELS, current, color=["#4caf50", "#ffb300", "#e53935"])
            ax.set_ylim(0, 1)
            ax.set_ylabel("Probability")
            ax.set_title("State probabilities now")
            st.pyplot(fig)
            plt.close(fig)

        if len(seq) > 1:
            fig, ax = plt.subplots(figsize=(8, 3))
            for i, lab in enumerate(STATE_LABELS):
                ax.plot(range(1, len(seq) + 1), probs[:, i], marker="o", label=lab)
            ax.set_xlabel("Reading #")
            ax.set_ylabel("P(state)")
            ax.set_ylim(0, 1)
            ax.legend()
            st.pyplot(fig)
            plt.close(fig)
    else:
        st.info("Add at least one reading to get a prediction.")

# ----------------------------------------------------------------------------
# Tabs 2–4 need the dataset
# ----------------------------------------------------------------------------
if uploaded is None:
    for t in (tab_data, tab_eda, tab_hmm):
        with t:
            st.info("⬅️ Upload the Excel dataset in the sidebar to see this section.")
    st.stop()

try:
    df = load_data(uploaded)
    required = {"Time", "Soil_Moisture_Percent", "Observation"}
    missing = required - set(df.columns)
    if missing:
        st.error(f"Missing columns: {', '.join(sorted(missing))}")
        st.stop()
    if df["Encoded_Observation"].isna().any():
        st.error("Observation column must only contain High, Medium or Low.")
        st.stop()
except Exception as e:  # noqa: BLE001
    st.error(f"Could not read file: {e}")
    st.stop()

has_actual = "Encoded_Actual_State" in df.columns and df["Encoded_Actual_State"].notna().all()
has_water = "Watering_Event" in df.columns

X = df["Encoded_Observation"].to_numpy(int).reshape(-1, 1)
viterbi_states = model.predict(X)
filt_probs = forward_filter(model, X[:, 0])
filt_states = filt_probs.argmax(axis=1)

df["Predicted_Hidden_State"] = [ID_TO_STATE[s] for s in viterbi_states]
df["Filtered_Hidden_State"] = [ID_TO_STATE[s] for s in filt_states]
df["Watering_Recommendation"] = [RECOMMENDATION[s] for s in filt_states]

# ---- Data tab
with tab_data:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records", len(df))
    c2.metric("Mean moisture", f"{df['Soil_Moisture_Percent'].mean():.1f}%")
    c3.metric("Min moisture", f"{df['Soil_Moisture_Percent'].min():.1f}%")
    c4.metric("Max moisture", f"{df['Soil_Moisture_Percent'].max():.1f}%")
    st.write(f"Missing values: **{int(df.isnull().sum().sum())}** · "
             f"Duplicate rows: **{int(df.duplicated().sum())}**")
    st.dataframe(df, use_container_width=True, height=400)

# ---- EDA tab
with tab_eda:
    fig_style()
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(data=df, x="Observation", order=OBS_LABELS, ax=ax)
        ax.set_title("Soil moisture observations")
        st.pyplot(fig); plt.close(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(df["Soil_Moisture_Percent"], bins=20, kde=True, ax=ax)
        ax.set_title("Distribution of soil moisture")
        st.pyplot(fig); plt.close(fig)

    if has_actual:
        c3, c4 = st.columns(2)
        with c3:
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.boxplot(data=df, x="Actual_Hidden_State", y="Soil_Moisture_Percent",
                        order=STATE_LABELS, ax=ax)
            ax.set_title("Moisture by actual hidden state")
            st.pyplot(fig); plt.close(fig)
        with c4:
            ct = pd.crosstab(df["Actual_Hidden_State"], df["Observation"])
            ct = ct.reindex(index=STATE_LABELS, columns=OBS_LABELS, fill_value=0)
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.heatmap(ct, annot=True, fmt="d", cmap="YlGnBu", ax=ax)
            ax.set_title("Actual state vs observation")
            st.pyplot(fig); plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(df["Time"], df["Soil_Moisture_Percent"], label="Soil moisture")
    if has_water:
        w = df[df["Watering_Event"] == "Yes"]
        ax.scatter(w["Time"], w["Soil_Moisture_Percent"], color="red", marker="*",
                   s=150, label="Watering event", zorder=3)
    ax.set_ylabel("Soil moisture (%)")
    ax.set_title("Soil moisture over time")
    ax.legend()
    plt.xticks(rotation=45)
    st.pyplot(fig); plt.close(fig)

# ---- HMM tab
with tab_hmm:
    fig_style()
    if has_actual:
        actual = df["Encoded_Actual_State"].to_numpy(int)
        c1, c2 = st.columns(2)
        c1.metric("Viterbi accuracy vs actual", f"{(viterbi_states == actual).mean()*100:.1f}%")
        c2.metric("Filtering accuracy vs actual", f"{(filt_states == actual).mean()*100:.1f}%")

    st.subheader("Estimated plant condition over time")
    view = st.radio("Show", ["Viterbi path", "Filtering (online)", "Both"],
                    horizontal=True)
    fig, ax = plt.subplots(figsize=(13, 4))
    if view in ("Viterbi path", "Both"):
        ax.plot(df["Time"], viterbi_states, marker="o", markersize=3,
                label="Viterbi predicted")
    if view in ("Filtering (online)", "Both"):
        ax.plot(df["Time"], filt_states, marker="s", markersize=3, alpha=0.7,
                label="Filtered")
    if has_actual:
        ax.step(df["Time"], df["Encoded_Actual_State"], where="mid", color="gray",
                alpha=0.4, label="Actual")
    ax.set_yticks([0, 1, 2]); ax.set_yticklabels(STATE_LABELS)
    ax.set_xlabel("Time"); ax.set_ylabel("Plant condition")
    ax.legend(); plt.xticks(rotation=45); plt.tight_layout()
    st.pyplot(fig); plt.close(fig)

    st.subheader("Filtering probabilities")
    prob_df = pd.DataFrame(filt_probs, columns=STATE_LABELS, index=df["Time"])
    st.area_chart(prob_df)

    st.subheader("Latest watering recommendations")
    latest = df[["Time", "Observation", "Filtered_Hidden_State",
                 "Watering_Recommendation"]].tail(10)
    st.dataframe(latest, use_container_width=True, hide_index=True)

    last = int(filt_states[-1])
    {0: st.success, 1: st.warning, 2: st.error}[last](
        f"Latest reading ({df['Time'].iloc[-1]:%Y-%m-%d %H:%M}): "
        f"{REC_ICON[last]} **{RECOMMENDATION[last]}**"
    )

    st.download_button(
        "⬇️ Download results (CSV)",
        df.to_csv(index=False).encode("utf-8"),
        file_name="plant_hmm_results.csv",
        mime="text/csv",
    )
