import math
import joblib
import pandas as pd
import streamlit as st
from statistics import NormalDist


DATA_FILE = "rb_feature_dataset.csv"
MODEL_FILE = "rb_model.pkl"


st.set_page_config(
    page_title="Ace the Parlay Assistant",
    page_icon="🏈",
    layout="wide"
)


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_FILE)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)


def get_latest_player_rows(df):
    required = {"player_display_name", "season", "week"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    work = df.copy()
    work["season"] = pd.to_numeric(work["season"], errors="coerce")
    work["week"] = pd.to_numeric(work["week"], errors="coerce")
    work = work.dropna(subset=["player_display_name", "season", "week"])
    work = work.sort_values(["season", "week", "game_id"])
    return work.groupby("player_display_name", as_index=False).tail(1)


def calculate_leg_probability(model_bundle, player_row, line, side):
    feature_cols = model_bundle["feature_cols"]
    model = model_bundle["model"]

    X = pd.DataFrame([player_row.reindex(feature_cols)])
    X = X.apply(pd.to_numeric, errors="coerce")
    predicted_yards = float(model.predict(X)[0])

    sigma = float(model_bundle["residual_std"])
    distribution = NormalDist(mu=predicted_yards, sigma=sigma)

    probability_under = distribution.cdf(float(line))
    probability_over = 1.0 - probability_under

    probability = probability_over if side == "Over" else probability_under
    return predicted_yards, probability


st.title("🏈 ACE THE PARLAY ASSISTANT")
st.caption("Have fun, stay safe, and always remember to place with Ace")
st.write("Estimate rushing-yard prop probabilities and combine them into a parlay estimate.")

try:
    df = load_dataset()
    bundle = load_model()
    latest = get_latest_player_rows(df)
except Exception as exc:
    st.error(f"Could not load the dataset or trained model: {exc}")
    st.stop()

players = sorted(latest["player_display_name"].dropna().unique().tolist())
if not players:
    st.error("No running backs were found in the feature dataset.")
    st.stop()

st.subheader("Build your parlay")
number_of_legs = st.number_input("Number of legs", min_value=1, max_value=10, value=2, step=1)

leg_results = []
with st.form("parlay_form"):
    selections = []

    for i in range(int(number_of_legs)):
        st.markdown(f"**Leg {i + 1}**")
        c1, c2, c3 = st.columns([2, 1, 1])

        with c1:
            player = st.selectbox(
                f"Running back",
                players,
                key=f"player_{i}"
            )
        with c2:
            line = st.number_input(
                "Rushing yards line",
                min_value=0.0,
                max_value=300.0,
                value=60.5,
                step=0.5,
                key=f"line_{i}"
            )
        with c3:
            side = st.radio(
                "Pick",
                ["Over", "Under"],
                horizontal=True,
                key=f"side_{i}"
            )

        selections.append((player, line, side))

    submitted = st.form_submit_button("Analyze parlay", type="primary")

if submitted:
    probabilities = []
    st.subheader("Leg-by-leg predictions")

    for i, (player, line, side) in enumerate(selections, start=1):
        row = latest.loc[latest["player_display_name"] == player].iloc[-1]
        predicted_yards, probability = calculate_leg_probability(
            bundle, row, line, side
        )
        probabilities.append(probability)

        st.write(
            f"**Leg {i}: {player} — {side} {line:g} rushing yards**  \n"
            f"Predicted rushing yards: **{predicted_yards:.1f}**  \n"
            f"Estimated probability: **{probability:.1%}**"
        )

    # This multiplication assumes the legs are independent.
    parlay_probability = math.prod(probabilities)

    st.divider()
    st.subheader("Estimated parlay probability")
    st.metric("All legs hit", f"{parlay_probability:.2%}")
    st.caption(
        "This is a model-based estimate. Multiplying leg probabilities assumes "
        "the legs are independent; same-game or otherwise correlated legs can "
        "make the true parlay probability different. Probabilities are not guarantees."
    )

with st.expander("Model evaluation"):
    st.write(f"Chronological test season: {bundle['test_season']}")
    st.write(f"MAE: {bundle['mae']:.2f} rushing yards")
    st.write(f"RMSE: {bundle['rmse']:.2f} rushing yards")
    st.write(f"R²: {bundle['r2']:.3f}")
    st.write(
        "The model predicts rushing yards using historical player features. "
        "Over/under probabilities are approximated using the held-out prediction "
        "error distribution."
    )
