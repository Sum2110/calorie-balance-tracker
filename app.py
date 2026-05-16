import os
from datetime import date

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.linear_model import LinearRegression

# ----------------------------
# Page setup
# ----------------------------
st.set_page_config(page_title="Calorie Balance Tracker", layout="wide")

st.markdown(
    """
    <style>
    .main {
        background-color: #0e1117;
    }

    div[data-testid="metric-container"] {
        background-color: #1e2633;
        border: 1px solid #333;
        padding: 15px;
        border-radius: 12px;
    }

    .stButton>button {
        border-radius: 10px;
        height: 3em;
        width: 100%;
    }

    .stTextInput>div>div>input,
    .stNumberInput>div>div>input {
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🏋️ Calorie Balance Tracker")
st.write("Track meals, steps, weight, and calorie balance in one place.")

# ----------------------------
# File paths
# ----------------------------
DATA_DIR = "data"
MEALS_FILE = os.path.join(DATA_DIR, "meals.csv")
ACTIVITY_FILE = os.path.join(DATA_DIR, "activity.csv")
WEIGHTS_FILE = os.path.join(DATA_DIR, "weights.csv")
os.makedirs(DATA_DIR, exist_ok=True)

MEALS_COLS = ["date", "food_name", "calories", "protein", "carbs", "fat"]
ACTIVITY_COLS = ["date", "steps", "workout_minutes", "sleep_hours", "calories_burned"]
WEIGHTS_COLS = ["date", "weight"]

# ----------------------------
# Helper functions
# ----------------------------
def calculate_bmr(age: int, gender: str, height_cm: float, weight_kg: float) -> float:
    """Mifflin-St Jeor equation."""
    if gender == "Male":
        return 10 * weight_kg + 6.25 * height_cm - 5 * age + 5
    return 10 * weight_kg + 6.25 * height_cm - 5 * age - 161


def get_activity_multiplier(level: str) -> float:
    multipliers = {
        "Sedentary": 1.2,
        "Lightly Active": 1.375,
        "Moderately Active": 1.55,
        "Very Active": 1.725,
    }
    return multipliers[level]


def calculate_tdee(bmr: float, activity_level: str) -> float:
    return bmr * get_activity_multiplier(activity_level)


def calculate_target_calories(tdee: float, goal: str) -> float:
    if goal == "Weight Loss":
        return tdee - 500
    if goal == "Weight Gain":
        return tdee + 500
    return tdee


def steps_to_burn(steps: int) -> float:
    return steps * 0.04


def workout_to_burn(minutes: int) -> float:
    return minutes * 5


def load_csv(path: str, columns: list[str]) -> pd.DataFrame:
    if os.path.exists(path):
        try:
            df = pd.read_csv(path)
        except Exception:
            return pd.DataFrame(columns=columns)

        for col in columns:
            if col not in df.columns:
                df[col] = None
        return df[columns]

    return pd.DataFrame(columns=columns)


def save_csv(df: pd.DataFrame, path: str) -> None:
    df.to_csv(path, index=False)


def ensure_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0)
    return out


def clean_dates(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "date" in out.columns and not out.empty:
        out["date"] = pd.to_datetime(out["date"], errors="coerce")
        out = out.dropna(subset=["date"])
    return out


def init_session_state() -> None:
    if "meals_df" not in st.session_state:
        st.session_state.meals_df = load_csv(MEALS_FILE, MEALS_COLS)

    if "activity_df" not in st.session_state:
        st.session_state.activity_df = load_csv(ACTIVITY_FILE, ACTIVITY_COLS)

    if "weights_df" not in st.session_state:
        st.session_state.weights_df = load_csv(WEIGHTS_FILE, WEIGHTS_COLS)


def reset_all_data() -> None:
    st.session_state.meals_df = pd.DataFrame(columns=MEALS_COLS)
    st.session_state.activity_df = pd.DataFrame(columns=ACTIVITY_COLS)
    st.session_state.weights_df = pd.DataFrame(columns=WEIGHTS_COLS)

    for fp in [MEALS_FILE, ACTIVITY_FILE, WEIGHTS_FILE]:
        if os.path.exists(fp):
            os.remove(fp)


def get_daily_summary() -> pd.DataFrame:
    meals = ensure_numeric(st.session_state.meals_df, ["calories"])
    activity = ensure_numeric(st.session_state.activity_df, ["steps", "calories_burned"])
    weights = ensure_numeric(st.session_state.weights_df, ["weight"])

    meal_summary = (
        meals.groupby("date", as_index=False)["calories"].sum()
        if not meals.empty
        else pd.DataFrame(columns=["date", "calories"])
    )

    activity_summary = (
        activity.groupby("date", as_index=False).agg({"calories_burned": "sum", "steps": "sum"})
        if not activity.empty
        else pd.DataFrame(columns=["date", "calories_burned", "steps"])
    )

    weight_summary = (
        weights.groupby("date", as_index=False)["weight"].mean()
        if not weights.empty
        else pd.DataFrame(columns=["date", "weight"])
    )

    summary = pd.merge(meal_summary, activity_summary, on="date", how="outer")
    summary = pd.merge(summary, weight_summary, on="date", how="outer")
    summary = summary.fillna(0)

    if not summary.empty:
        summary = summary.sort_values("date")
    return summary


# ----------------------------
# Initialize state
# ----------------------------
init_session_state()

# ----------------------------
# Reset button
# ----------------------------
st.sidebar.divider()
if st.sidebar.button("Reset All Data"):
    reset_all_data()
    st.sidebar.success("All data cleared.")
    st.rerun()

# ----------------------------
# Sidebar: user profile
# ----------------------------
st.sidebar.header("User Profile")

age = st.sidebar.number_input("Age", min_value=10, max_value=100, value=20)
gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
height = st.sidebar.number_input("Height (cm)", min_value=100, max_value=250, value=170)
weight = st.sidebar.number_input("Weight (kg)", min_value=30, max_value=250, value=70)
activity_level = st.sidebar.selectbox(
    "Activity Level",
    ["Sedentary", "Lightly Active", "Moderately Active", "Very Active"],
)
goal = st.sidebar.selectbox("Goal", ["Weight Loss", "Maintain Weight", "Weight Gain"])

# ----------------------------
# Core calculations
# ----------------------------
bmr = calculate_bmr(age, gender, height, weight)
tdee = calculate_tdee(bmr, activity_level)
target_calories = calculate_target_calories(tdee, goal)

# ----------------------------
# Top metrics
# ----------------------------
st.header("📊 Your Health Summary")

c1, c2, c3, c4 = st.columns(4)
c1.metric("BMR", f"{int(bmr)} kcal")
c2.metric("TDEE", f"{int(tdee)} kcal")
c3.metric("Target Calories", f"{int(target_calories)} kcal")
c4.metric("Goal", goal)

st.caption("BMR = calories burned at rest. TDEE = total daily calories burned including activity.")
st.divider()

# ----------------------------
# Date selector
# ----------------------------
selected_date = st.date_input("Select date for logging and analysis", value=date.today())
selected_date_str = str(selected_date)

# ----------------------------
# Meal Logger
# ----------------------------
st.subheader("🍽️ Meal Logger")

with st.form("meal_form", clear_on_submit=True):
    m1, m2, m3 = st.columns(3)

    with m1:
        food_name = st.text_input("Food name")
        calories = st.number_input("Calories", min_value=0, value=300)

    with m2:
        protein = st.number_input("Protein (g)", min_value=0.0, value=0.0, step=0.5)
        carbs = st.number_input("Carbs (g)", min_value=0.0, value=0.0, step=0.5)

    with m3:
        fat = st.number_input("Fat (g)", min_value=0.0, value=0.0, step=0.5)

    submit_meal = st.form_submit_button("Add Meal")

if submit_meal:
    if food_name.strip() == "":
        st.error("Please enter a food name.")
    else:
        new_meal = pd.DataFrame([{
            "date": selected_date_str,
            "food_name": food_name.strip(),
            "calories": float(calories),
            "protein": float(protein),
            "carbs": float(carbs),
            "fat": float(fat),
        }])
        st.session_state.meals_df = pd.concat([st.session_state.meals_df, new_meal], ignore_index=True)
        save_csv(st.session_state.meals_df, MEALS_FILE)
        st.success("Meal saved successfully.")

# ----------------------------
# Activity Logger
# ----------------------------
st.subheader("🚶 Activity Logger")

with st.form("activity_form", clear_on_submit=True):
    a1, a2, a3 = st.columns(3)

    with a1:
        steps = st.number_input("Steps", min_value=0, value=0)
    with a2:
        workout_minutes = st.number_input("Workout minutes", min_value=0, value=0)
    with a3:
        sleep_hours = st.number_input("Sleep hours", min_value=0.0, value=0.0, step=0.5)

    submit_activity = st.form_submit_button("Add Activity")

if submit_activity:
    calories_burned = steps_to_burn(int(steps)) + workout_to_burn(int(workout_minutes))
    new_activity = pd.DataFrame([{
        "date": selected_date_str,
        "steps": int(steps),
        "workout_minutes": int(workout_minutes),
        "sleep_hours": float(sleep_hours),
        "calories_burned": float(calories_burned),
    }])
    st.session_state.activity_df = pd.concat([st.session_state.activity_df, new_activity], ignore_index=True)
    save_csv(st.session_state.activity_df, ACTIVITY_FILE)
    st.success("Activity saved successfully.")

# ----------------------------
# Weight Logger
# ----------------------------
st.subheader("⚖️ Weight Logger")

with st.form("weight_form", clear_on_submit=True):
    logged_weight = st.number_input(
        "Weight (kg)", min_value=30.0, max_value=250.0, value=float(weight), step=0.1
    )
    submit_weight = st.form_submit_button("Add Weight")

if submit_weight:
    new_weight = pd.DataFrame([{
        "date": selected_date_str,
        "weight": float(logged_weight),
    }])
    st.session_state.weights_df = pd.concat([st.session_state.weights_df, new_weight], ignore_index=True)
    save_csv(st.session_state.weights_df, WEIGHTS_FILE)
    st.success("Weight saved successfully.")

st.divider()

# ----------------------------
# Daily analysis
# ----------------------------
st.subheader(f"📅 Daily Analysis for {selected_date_str}")

meals_today = ensure_numeric(st.session_state.meals_df.copy(), ["calories", "protein", "carbs", "fat"])
activity_today = ensure_numeric(st.session_state.activity_df.copy(), ["steps", "workout_minutes", "sleep_hours", "calories_burned"])
weights_today = ensure_numeric(st.session_state.weights_df.copy(), ["weight"])

today_meals = meals_today[meals_today["date"] == selected_date_str] if not meals_today.empty else pd.DataFrame()
today_activity = activity_today[activity_today["date"] == selected_date_str] if not activity_today.empty else pd.DataFrame()
today_weights = weights_today[weights_today["date"] == selected_date_str] if not weights_today.empty else pd.DataFrame()

calories_in = float(today_meals["calories"].sum()) if not today_meals.empty else 0.0
calories_burned = float(today_activity["calories_burned"].sum()) if not today_activity.empty else 0.0
steps_done = int(today_activity["steps"].sum()) if not today_activity.empty else 0
workout_done = int(today_activity["workout_minutes"].sum()) if not today_activity.empty else 0
net_calories = calories_in - calories_burned
vs_target = calories_in - target_calories

d1, d2, d3, d4 = st.columns(4)
d1.metric("Calories Eaten", f"{calories_in:.0f} kcal")
d2.metric("Calories Burned", f"{calories_burned:.0f} kcal")
d3.metric("Net Calories", f"{net_calories:.0f} kcal")
d4.metric("Vs Target", f"{vs_target:.0f} kcal")

st.markdown("### Today's Status")
if calories_in > target_calories:
    st.error("Above target for the day.")
elif calories_in < target_calories - 300:
    st.success("Below target. Good for weight loss.")
else:
    st.info("Close to target. Balanced day.")

d5, d6 = st.columns(2)
d5.metric("Steps Today", f"{steps_done}")
d6.metric("Workout Minutes", f"{workout_done}")

if vs_target <= 0:
    st.success("You are at or below your target calories for the selected date.")
else:
    st.warning("You are above your target calories for the selected date.")

# ----------------------------
# Charts
# ----------------------------
st.divider()
st.subheader("📈 Charts")

chart1, chart2 = st.columns(2)

with chart1:
    st.write("#### Calories by Date")
    if not today_meals.empty:
        meal_chart = clean_dates(today_meals)
        if not meal_chart.empty:
            meal_chart = meal_chart.groupby("date", as_index=False)["calories"].sum().sort_values("date")
            fig1 = px.bar(meal_chart, x="date", y="calories", title="Calories Eaten Per Day")
            fig1.update_xaxes(tickformat="%Y-%m-%d")
            st.plotly_chart(fig1, use_container_width=True)
        else:
            st.info("No valid meal dates to chart yet.")
    else:
        st.info("Add meal entries to see the chart.")

with chart2:
    st.write("#### Calories Burned by Date")
    if not today_activity.empty:
        burn_chart = clean_dates(today_activity)
        if not burn_chart.empty:
            burn_chart = burn_chart.groupby("date", as_index=False)["calories_burned"].sum().sort_values("date")
            fig2 = px.bar(burn_chart, x="date", y="calories_burned", title="Calories Burned Per Day")
            fig2.update_xaxes(tickformat="%Y-%m-%d")
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("No valid activity dates to chart yet.")
    else:
        st.info("Add activity entries to see the chart.")

chart3, chart4 = st.columns(2)

with chart3:
    st.write("#### Weight Trend")
    if not weights_today.empty:
        weight_chart = clean_dates(weights_today)
        if not weight_chart.empty:
            weight_chart = weight_chart.groupby("date", as_index=False)["weight"].mean().sort_values("date")
            fig3 = px.line(weight_chart, x="date", y="weight", markers=True, title="Weight Over Time")
            fig3.update_xaxes(tickformat="%Y-%m-%d")
            st.plotly_chart(fig3, use_container_width=True)
        else:
            st.info("No valid weight dates to chart yet.")
    else:
        st.info("Add weight entries to see the chart.")

with chart4:
    st.write("#### Meals Logged Today")
    if not today_meals.empty:
        st.dataframe(today_meals, use_container_width=True)
    else:
        st.info("No meals logged for the selected date.")

st.write("#### Activity Logged Today")
if not today_activity.empty:
    st.dataframe(today_activity, use_container_width=True)
else:
    st.info("No activity logged for the selected date.")

st.write("#### Weight Logged Today")
if not today_weights.empty:
    st.dataframe(today_weights, use_container_width=True)
else:
    st.info("No weight logged for the selected date.")

# ----------------------------
# Weekly summary
# ----------------------------
st.divider()
st.subheader("📅 7-Day Summary")

summary = get_daily_summary()

if not summary.empty:
    last_7 = summary.tail(7)

    s1, s2, s3 = st.columns(3)
    s1.metric("Avg Calories In", f"{last_7['calories'].mean():.0f} kcal")
    s2.metric("Avg Calories Burned", f"{last_7['calories_burned'].mean():.0f} kcal")
    s3.metric("Avg Steps", f"{last_7['steps'].mean():.0f}")

    st.write("#### Last 7 Logged Days")
    st.dataframe(last_7, use_container_width=True)

    if last_7["calories"].mean() > target_calories:
        st.warning("Your average intake is above your target. Reduce meal calories a little.")
    elif last_7["calories"].mean() < target_calories - 300:
        st.success("Your intake is below target. Good for weight loss.")
    else:
        st.info("Your intake is close to target. Good balance.")
else:
    st.info("Add more meal and activity logs to see weekly summary.")

# ----------------------------
# Simple ML Prediction
# ----------------------------
st.subheader("🤖 Simple Weight Prediction")

weights_hist = ensure_numeric(st.session_state.weights_df.copy(), ["weight"])
weights_hist = clean_dates(weights_hist)

if not weights_hist.empty and len(weights_hist) >= 3:
    weights_hist = weights_hist.sort_values("date")
    first_date = weights_hist["date"].min()
    weights_hist["day_index"] = (weights_hist["date"] - first_date).dt.days

    X = weights_hist[["day_index"]]
    y = weights_hist["weight"]

    model = LinearRegression()
    model.fit(X, y)

    next_day_index = weights_hist["day_index"].max() + 7
    predicted_weight = float(model.predict(pd.DataFrame({"day_index": [next_day_index]}))[0])

    current_weight = float(weights_hist["weight"].iloc[-1])
    change = predicted_weight - current_weight

    p1, p2 = st.columns(2)
    p1.metric("Current Weight", f"{current_weight:.1f} kg")
    p2.metric("Predicted Weight in 7 Days", f"{predicted_weight:.1f} kg")

    if change < 0:
        st.success(f"Your weight may decrease by about {abs(change):.1f} kg in 7 days.")
    elif change > 0:
        st.info(f"Your weight may increase by about {change:.1f} kg in 7 days.")
    else:
        st.write("Your weight may stay almost the same.")

    fig_pred = px.line(weights_hist, x="date", y="weight", markers=True, title="Weight Trend Used for Prediction")
    fig_pred.update_xaxes(tickformat="%Y-%m-%d")
    st.plotly_chart(fig_pred, use_container_width=True)
elif weights_hist.empty:
    st.info("Add weight entries to see prediction.")
else:
    st.info("Add at least 3 weight entries to enable prediction.")

# ----------------------------
# Historical trends
# ----------------------------
st.subheader("📈 Historical Trends")

history = get_daily_summary()

if not history.empty:
    h1, h2 = st.columns(2)

    with h1:
        fig_cal = px.line(history, x="date", y="calories", markers=True, title="Calories Eaten Over Time")
        fig_cal.update_xaxes(tickformat="%Y-%m-%d")
        st.plotly_chart(fig_cal, use_container_width=True)

    with h2:
        fig_burn = px.line(history, x="date", y="calories_burned", markers=True, title="Calories Burned Over Time")
        fig_burn.update_xaxes(tickformat="%Y-%m-%d")
        st.plotly_chart(fig_burn, use_container_width=True)

    h3, h4 = st.columns(2)

    with h3:
        fig_steps = px.line(history, x="date", y="steps", markers=True, title="Steps Over Time")
        fig_steps.update_xaxes(tickformat="%Y-%m-%d")
        st.plotly_chart(fig_steps, use_container_width=True)

    with h4:
        fig_weight = px.line(history, x="date", y="weight", markers=True, title="Weight Trend")
        fig_weight.update_xaxes(tickformat="%Y-%m-%d")
        st.plotly_chart(fig_weight, use_container_width=True)

    st.write("#### Full History Table")
    st.dataframe(history, use_container_width=True)
else:
    st.info("Add more logs to see history charts.")

# ----------------------------
# Notes
# ----------------------------
st.subheader("📝 What this project does")
st.write(
    """
    - Calculates BMR and TDEE from user profile.
    - Stores meals, activity, and weight logs.
    - Shows calorie intake, calorie burn, and net calories.
    - Visualizes progress using charts.
    - Saves data into CSV files.
    - Predicts short-term weight trend using simple linear regression.
    """
)

st.divider()
st.caption("Built using Python, Streamlit, Pandas, Plotly and Scikit-learn")