"""Titanic Survival App. Jalankan dengan: streamlit run app.py"""
import json
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
CLASS_LABELS = {1: "1st class", 2: "2nd class", 3: "3rd class"}
PORT_LABELS = {"S": "Southampton (S)", "C": "Cherbourg (C)", "Q": "Queenstown (Q)"}

st.set_page_config(page_title="Titanic Survival App", page_icon="🚢")


@st.cache_data  # data dibaca sekali, lalu disimpan di cache
def load_data():
    return pd.read_csv(BASE / "data" / "train.csv")


@st.cache_resource  # model dimuat sekali untuk semua pengguna
def load_model():
    return joblib.load(BASE / "models" / "titanic.joblib")


@st.cache_data
def load_metrics():
    return json.loads((BASE / "models" / "metrics.json").read_text())


df = load_data()
model = load_model()
metrics = load_metrics()

st.title("🚢 Titanic Survival App")
st.write("Explore who survived the Titanic, then predict the outcome for a passenger.")

# ---------------------------------------------------------------- 1. DATA + EDA
st.header("1. Data")

col1, col2, col3 = st.columns(3)
col1.metric("Passengers", f"{len(df):,}")
col2.metric("Survival rate", f"{df['Survived'].mean():.1%}")
col3.metric("Missing values", f"{df.isna().sum().sum():,}")

missing = df.isna().sum()
missing = missing[missing > 0].sort_values(ascending=False)
st.caption(
    "Missing values by column: "
    + ", ".join(f"{name} {count}" for name, count in missing.items())
)
st.dataframe(df, hide_index=True, height=250)

st.header("2. Exploration")
tab1, tab2 = st.tabs(["Sex and class", "Age group"])

rate_axis = alt.Axis(format="%", tickCount=5)
rate_scale = alt.Scale(domain=[0, 1])

with tab1:
    by_class = (
        df.groupby(["Pclass", "Sex"])["Survived"]
        .agg(rate="mean", passengers="size")
        .reset_index()
    )
    by_class["Class"] = by_class["Pclass"].map(CLASS_LABELS)

    base = alt.Chart(by_class).encode(
        x=alt.X("Class:N", title="Ticket class", axis=alt.Axis(labelAngle=0)),
        xOffset="Sex:N",
        y=alt.Y("rate:Q", title="Survival rate", axis=rate_axis, scale=rate_scale),
        tooltip=[
            "Class:N",
            "Sex:N",
            alt.Tooltip("rate:Q", title="Survival rate", format=".1%"),
            alt.Tooltip("passengers:Q", title="Passengers"),
        ],
    )
    bars = base.mark_bar(cornerRadiusEnd=4).encode(
        color=alt.Color(
            "Sex:N",
            scale=alt.Scale(domain=["female", "male"], range=["#257de0", "#f47230"]),
            legend=alt.Legend(orient="top", title=None),
        )
    )
    labels = base.mark_text(dy=-8, color="gray").encode(text=alt.Text("rate:Q", format=".0%"))
    st.altair_chart(bars + labels)

    st.markdown(
        """
**WHY:** Sex and ticket class are known for every passenger, so we check first
whether they separate survivors from non-survivors.

**WHAT:** 74% of women survived against 19% of men. Women in 1st and 2nd class
survived at 97% and 92%, but only 50% did in 3rd class. Men in 1st class survived
at 37%, against 14% in 3rd class.

**SO WHAT:** Both columns carry a strong signal, so `Sex` and `Pclass` belong in
the model. Class changes the odds within each sex, so we use a model that can
combine features, such as a random forest.
"""
    )

with tab2:
    age_labels = ["0-11", "12-17", "18-39", "40-59", "60+"]
    ages = df.dropna(subset=["Age"]).copy()
    ages["Age group"] = pd.cut(
        ages["Age"], bins=[0, 12, 18, 40, 60, 120], labels=age_labels, right=False
    ).astype(str)
    by_age = (
        ages.groupby("Age group")["Survived"]
        .agg(rate="mean", passengers="size")
        .reset_index()
    )

    base = alt.Chart(by_age).encode(
        x=alt.X("Age group:N", title="Age (years)", sort=age_labels, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("rate:Q", title="Survival rate", axis=rate_axis, scale=rate_scale),
        tooltip=[
            "Age group:N",
            alt.Tooltip("rate:Q", title="Survival rate", format=".1%"),
            alt.Tooltip("passengers:Q", title="Passengers"),
        ],
    )
    bars = base.mark_bar(size=48, cornerRadiusEnd=4, color="#257de0")
    labels = base.mark_text(dy=-8, color="gray").encode(text=alt.Text("rate:Q", format=".0%"))
    st.altair_chart(bars + labels)

    st.markdown(
        """
**WHY:** Age is missing for 177 passengers. We need to know whether it is useful
enough to fill in rather than drop.

**WHAT:** Children under 12 had the highest survival rate at 57%. It falls to 38-39%
for ages 18-59 and 27% for ages 60 and over. The 60+ group has only 26 passengers,
so its rate is less certain.

**SO WHAT:** Age adds information, mainly for children, so we keep it and fill the
missing values with the median of the training set.
"""
    )

# ------------------------------------------------------------------- 2. PREDICT
st.header("3. Predict")

with st.form("predict_form"):
    left, right = st.columns(2)
    with left:
        pclass = st.selectbox(
            "Ticket class", list(CLASS_LABELS), index=None,
            format_func=CLASS_LABELS.get, placeholder="Choose a class",
        )
        sex = st.selectbox(
            "Sex", ["female", "male"], index=None,
            format_func=str.capitalize, placeholder="Choose a sex",
        )
        age = st.number_input(
            "Age (years)", min_value=0.0, max_value=100.0, value=None,
            step=1.0, format="%.1f", placeholder="e.g. 29",
        )
        embarked = st.selectbox(
            "Port of embarkation", list(PORT_LABELS), index=None,
            format_func=PORT_LABELS.get, placeholder="Choose a port",
        )
    with right:
        sibsp = st.number_input(
            "Siblings / spouses aboard (people)", min_value=0, max_value=10,
            value=None, step=1, placeholder="0 if none",
        )
        parch = st.number_input(
            "Parents / children aboard (people)", min_value=0, max_value=10,
            value=None, step=1, placeholder="0 if none",
        )
        fare = st.number_input(
            "Ticket fare (British pounds, £, 1912)", min_value=0.0, max_value=600.0,
            value=None, step=1.0, format="%.2f", placeholder="e.g. 14.45",
            help="Half of the passengers paid £14.45 or less. The highest fare was £512.33.",
        )
    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    inputs = {
        "Ticket class": pclass,
        "Sex": sex,
        "Age": age,
        "Port of embarkation": embarked,
        "Siblings / spouses": sibsp,
        "Parents / children": parch,
        "Ticket fare": fare,
    }
    # Pakai "is None", bukan "not value", karena angka 0 adalah isian yang sah
    empty = [name for name, value in inputs.items() if value is None]

    if empty:
        st.error("Please fill in: " + ", ".join(empty))
    else:
        row = pd.DataFrame([{
            "Pclass": pclass, "Sex": sex, "Age": age, "SibSp": sibsp,
            "Parch": parch, "Fare": fare, "Embarked": embarked,
        }])
        row = pd.get_dummies(row, columns=["Sex", "Embarked"], dtype=int)
        # Samakan kolom dan urutannya dengan data saat training
        row = row.reindex(columns=model.feature_names_in_, fill_value=0)

        survived = model.predict(row)[0] == 1
        chance = model.predict_proba(row)[0][1]  # BONUS: peluang kelas 1 (selamat)

        st.success("Survived" if survived else "Did not survive")
        st.metric("Chance of survival", f"{chance:.0%}")
        st.progress(float(chance))

        # BONUS: satu kalimat tentang arti hasil
        side = "above" if survived else "below"
        st.write(
            f"The model gives this passenger a {chance:.0%} chance of survival, "
            f"{side} the 50% cut-off, compared with {df['Survived'].mean():.0%} "
            "for all passengers in the data."
        )
        if 0.4 <= chance <= 0.6:
            st.caption("This is close to 50%, so treat the prediction as uncertain.")

# ------------------------------------------------------------- MODEL EVALUATION
with st.expander("How good is the model?"):
    st.write(
        f"The random forest is right for {metrics['accuracy']:.1%} of "
        f"{metrics['n_test']} test passengers it never saw in training. Always "
        f"guessing \"did not survive\" would be right for {metrics['baseline']:.1%}."
    )
    st.table(pd.DataFrame(
        metrics["confusion_matrix"],
        index=["Actual: did not survive", "Actual: survived"],
        columns=["Predicted: did not survive", "Predicted: survived"],
    ))
    false_neg = metrics["confusion_matrix"][1][0]
    false_pos = metrics["confusion_matrix"][0][1]
    st.write(
        f"It missed {false_neg} real survivors and wrongly predicted survival for "
        f"{false_pos} passengers, so it leans towards \"did not survive\"."
    )
