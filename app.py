import os
from datetime import date

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from google import genai


# ----------------------------- PAGE SETTINGS -----------------------------
st.set_page_config(
    page_title="Workout & Step Consistency Coach",
    page_icon="🏃",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main { background-color: #f7f9fc; }
    .block-container { padding-top: 2rem; }
    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e8edf4;
        padding: 16px;
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🏃 Workout & Step Consistency Coach")
st.caption("Track your daily steps, understand your workout habits, and get AI-powered suggestions.")

# ----------------------------- SESSION STATE -----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "fitness_data" not in st.session_state:
    st.session_state.fitness_data = None


# ----------------------------- HELPER FUNCTIONS -----------------------------
REQUIRED_COLUMNS = ["Date", "Steps", "Workout_Minutes"]


def clean_fitness_data(uploaded_file):
    """Read, validate, and clean the uploaded CSV file."""
    data = pd.read_csv(uploaded_file)
    data.columns = data.columns.str.strip()

    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(
            "Missing required column(s): "
            + ", ".join(missing)
            + ". Required columns are Date, Steps, Workout_Minutes."
        )

    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data["Steps"] = pd.to_numeric(data["Steps"], errors="coerce")
    data["Workout_Minutes"] = pd.to_numeric(
        data["Workout_Minutes"], errors="coerce"
    )

    if "Workout_Type" not in data.columns:
        data["Workout_Type"] = "Not specified"
    data["Workout_Type"] = (
        data["Workout_Type"].fillna("Not specified").astype(str).str.strip()
    )
    data.loc[data["Workout_Type"] == "", "Workout_Type"] = "Not specified"

    data = data.dropna(subset=REQUIRED_COLUMNS)
    data = data[
        (data["Steps"] >= 0)
        & (data["Workout_Minutes"] >= 0)
    ].copy()

    if data.empty:
        raise ValueError("No valid records found. Check your dates and numeric values.")

    data["Steps"] = data["Steps"].round().astype(int)
    data["Workout_Minutes"] = data["Workout_Minutes"].round().astype(int)
    data["Date"] = data["Date"].dt.date

    # Combine multiple entries recorded on the same date.
    daily = (
        data.groupby("Date", as_index=False)
        .agg(
            Steps=("Steps", "sum"),
            Workout_Minutes=("Workout_Minutes", "sum"),
            Workout_Type=(
                "Workout_Type",
                lambda values: ", ".join(sorted(set(values))),
            ),
        )
        .sort_values("Date")
    )
    return daily


def calculate_statistics(data, steps_goal):
    """Calculate dashboard statistics using Pandas and NumPy."""
    total_steps = int(data["Steps"].sum())
    average_steps = float(np.mean(data["Steps"].to_numpy()))
    total_minutes = int(data["Workout_Minutes"].sum())
    active_days = int((data["Workout_Minutes"] > 0).sum())
    goal_days = int((data["Steps"] >= steps_goal).sum())
    goal_percentage = (goal_days / len(data)) * 100 if len(data) else 0
    best_day = data.loc[data["Steps"].idxmax()]

    return {
        "total_steps": total_steps,
        "average_steps": average_steps,
        "total_minutes": total_minutes,
        "active_days": active_days,
        "goal_days": goal_days,
        "goal_percentage": goal_percentage,
        "best_date": best_day["Date"],
        "best_steps": int(best_day["Steps"]),
        "recorded_days": len(data),
    }


def get_gemini_client():
    """Get the Gemini API key from Streamlit secrets or environment."""
    api_key = None

    try:
        api_key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        pass

    if not api_key:
        api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        return None

    return genai.Client(api_key=api_key)


def ask_gemini(question, data, stats, steps_goal, workout_goal):
    """Ask Gemini for a helpful response based on the user's fitness data."""
    client = get_gemini_client()
    if client is None:
        return (
            "Gemini API key not found. Add GEMINI_API_KEY to your environment "
            "or Streamlit secrets, then restart the app."
        )

    summary = data.to_string(index=False)
    previous_messages = st.session_state.messages[-8:]
    history_text = "\n".join(
        f"{message['role'].upper()}: {message['content']}"
        for message in previous_messages
    )

    prompt = f"""
You are a friendly Workout and Step Consistency Coach.
Use simple English and give practical, encouraging suggestions.

Rules:
- Use the fitness data supplied below. Do not invent measurements.
- If the data cannot answer a question, say so clearly.
- Do not diagnose, treat, or make medical claims.
- Recommend gradual, realistic activity changes.
- Keep the answer concise and easy to understand.
- Answer fitness-tracking questions. Politely redirect unrelated questions.

User's daily step goal: {steps_goal}
User's weekly workout goal: {workout_goal} days

Calculated statistics:
- Total steps: {stats['total_steps']}
- Average steps per recorded day: {stats['average_steps']:.0f}
- Total workout minutes: {stats['total_minutes']}
- Active days: {stats['active_days']}
- Days reaching step goal: {stats['goal_days']} of {stats['recorded_days']}
- Step goal success: {stats['goal_percentage']:.1f}%
- Best day: {stats['best_date']} ({stats['best_steps']} steps)

Fitness records:
{summary}

Recent conversation:
{history_text}

User question: {question}

Give a useful answer based only on the available information.
"""

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        return response.text or "I couldn't generate a response. Please try again."
    except Exception as error:
        return f"Gemini request failed: {error}"


# ----------------------------- SIDEBAR -----------------------------
with st.sidebar:
    st.header("⚙️ Your Goals")
    steps_goal = st.number_input(
        "Daily step goal",
        min_value=500,
        max_value=50000,
        value=8000,
        step=500,
    )
    workout_goal = st.number_input(
        "Weekly workout goal (days)",
        min_value=1,
        max_value=7,
        value=3,
        step=1,
    )

    st.divider()
    st.subheader("📁 Upload fitness CSV")
    uploaded_file = st.file_uploader(
        "Choose your fitness_log.csv file",
        type=["csv"],
        help="Required columns: Date, Steps, Workout_Minutes. Workout_Type is optional.",
    )

    if uploaded_file is not None:
        try:
            st.session_state.fitness_data = clean_fitness_data(uploaded_file)
            st.success("CSV uploaded and cleaned successfully.")
        except Exception as error:
            st.session_state.fitness_data = None
            st.error(str(error))

    st.caption("You can also use the sample data shown when no CSV is uploaded.")


# ----------------------------- SAMPLE DATA -----------------------------
if st.session_state.fitness_data is None:
    sample = pd.DataFrame(
        {
            "Date": pd.to_datetime(
                [
                    "2026-12-01", "2026-12-02", "2026-12-03",
                    "2026-12-04", "2026-12-05", "2026-12-06",
                    "2026-12-07", "2026-12-08", "2026-12-09",
                    "2026-12-10", "2026-12-11",
                ]
            ).date,
            "Steps": [5000, 6500, 7000, 4000, 8500, 9000, 6000, 7500, 8000, 3000, 9500],
            "Workout_Minutes": [20, 30, 35, 15, 45, 50, 25, 35, 40, 10, 50],
            "Workout_Type": [
                "Walking", "Running", "Walking", "Rest", "Gym", "Cycling",
                "Walking", "Running", "Gym", "Rest", "Cycling",
            ],
        }
    )
    fitness_data = sample
    st.info("Showing sample fitness data. Upload your own CSV from the sidebar to use your records.")
else:
    fitness_data = st.session_state.fitness_data.copy()

stats = calculate_statistics(fitness_data, steps_goal)

# ----------------------------- DASHBOARD METRICS -----------------------------
metric1, metric2, metric3, metric4 = st.columns(4)
metric1.metric("Total Steps", f"{stats['total_steps']:,}")
metric2.metric("Average Steps / Day", f"{stats['average_steps']:,.0f}")
metric3.metric("Workout Minutes", f"{stats['total_minutes']:,}")
metric4.metric("Active Days", f"{stats['active_days']}")

st.subheader("🎯 Step Goal Progress")
progress = min(stats["average_steps"] / steps_goal, 1.0) if steps_goal else 0
st.progress(progress)
st.write(
    f"Average daily steps: **{stats['average_steps']:,.0f}** "
    f" / Daily goal: **{steps_goal:,}**"
)
st.write(
    f"You reached your daily step goal on **{stats['goal_days']} "
    f"out of {stats['recorded_days']} recorded days** "
    f"({stats['goal_percentage']:.1f}%)."
)

# ----------------------------- CHARTS -----------------------------
st.subheader("📈 Daily Step Activity")
daily_chart = px.line(
    fitness_data,
    x="Date",
    y="Steps",
    markers=True,
    title="Steps recorded each day",
    labels={"Date": "Date", "Steps": "Number of steps"},
)
daily_chart.add_hline(
    y=steps_goal,
    line_dash="dash",
    annotation_text=f"Daily goal: {steps_goal:,}",
)
daily_chart.update_layout(hovermode="x unified")
st.plotly_chart(daily_chart, use_container_width=True)

left_chart, right_chart = st.columns(2)

with left_chart:
    weekly = (
        fitness_data.assign(Date=pd.to_datetime(fitness_data["Date"]))
        .set_index("Date")
        .resample("W")
        .agg({"Steps": "sum", "Workout_Minutes": "sum"})
        .reset_index()
    )
    weekly_chart = px.bar(
        weekly,
        x="Date",
        y="Steps",
        title="Weekly total steps",
        labels={"Date": "Week ending", "Steps": "Total steps"},
    )
    st.plotly_chart(weekly_chart, use_container_width=True)

with right_chart:
    workout_types = (
        fitness_data.groupby("Workout_Type", as_index=False)
        ["Workout_Minutes"].sum()
    )
    type_chart = px.pie(
        workout_types,
        names="Workout_Type",
        values="Workout_Minutes",
        title="Workout time by activity type",
        hole=0.35,
    )
    st.plotly_chart(type_chart, use_container_width=True)

st.subheader("📅 Fitness Records")
st.dataframe(fitness_data, use_container_width=True, hide_index=True)

csv_bytes = fitness_data.to_csv(index=False).encode("utf-8")
st.download_button(
    "⬇️ Download cleaned fitness data",
    data=csv_bytes,
    file_name="cleaned_fitness_log.csv",
    mime="text/csv",
)

# ----------------------------- AI COACH CHAT -----------------------------
st.divider()
st.subheader("🤖 Ask Your AI Fitness Coach")
st.caption("Ask about your steps, workout consistency, progress, or practical goals.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Example: How can I improve my step consistency?")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Your AI coach is thinking..."):
            answer = ask_gemini(
                question,
                fitness_data,
                stats,
                steps_goal,
                workout_goal,
            )
        st.markdown(answer)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )

if st.session_state.messages:
    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = []
        st.rerun()

st.caption(
    "Note: This application is for general activity tracking and education. "
    "It does not provide medical advice."
)
