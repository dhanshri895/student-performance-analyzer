import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Student Performance Dashboard", layout="wide")
st.title("Student Performance Dashboard")

df = pd.read_csv("data/student-mat.csv", sep=";")

sex_choice = st.sidebar.selectbox("Sex", ["All", "F", "M"])
if sex_choice != "All":
    df = df[df["sex"] == sex_choice]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total students", len(df))
col2.metric("Average final grade", round(df["G3"].mean(), 1))
col3.metric("Pass percentage", str(round((df["G3"] >= 10).mean() * 100, 1)) + "%")
col4.metric("Average absences", round(df["absences"].mean(), 1))
st.subheader("Distribution of final grades")
fig, ax = plt.subplots()
sns.histplot(df["G3"], bins=20, ax=ax)
st.pyplot(fig)

st.subheader("Distribution of absences")
fig2, ax2 = plt.subplots()
sns.histplot(df["absences"], bins=20, ax=ax2)
st.pyplot(fig2)

school_choice = st.sidebar.selectbox("School", ["All", "GP", "MS"])
if school_choice != "All":
    df = df[df["school"] == school_choice]

st.subheader("Average final grade by study time")
study_avg = df.groupby("studytime")["G3"].mean()
fig3, ax3 = plt.subplots()
study_avg.plot(kind="bar", ax=ax3)
ax3.set_xlabel("Study time (1 = low, 4 = high)")
ax3.set_ylabel("Average G3")
st.pyplot(fig3)

st.subheader("Average final grade by number of past failures")
fail_avg = df.groupby("failures")["G3"].mean()
fig4, ax4 = plt.subplots()
fail_avg.plot(kind="bar", ax=ax4)
ax4.set_xlabel("Past failures")
ax4.set_ylabel("Average G3")
st.pyplot(fig4)

st.write(df["failures"].value_counts().sort_index())

import joblib

rf_model = joblib.load("data/rf_model.joblib")
model_columns = joblib.load("data/model_columns.joblib")
encoded = pd.read_csv("data/student_encoded.csv")

st.sidebar.header("Predict final grade")
p_studytime = st.sidebar.slider("Study time (1 = low, 4 = high)", 1, 4, 2)
p_failures = st.sidebar.slider("Past failures", 0, 3, 0)
p_absences = st.sidebar.slider("Absences", 0, 75, 4)
p_health = st.sidebar.slider("Health (1 = bad, 5 = good)", 1, 5, 3)
p_schoolsup = st.sidebar.selectbox("Extra school support", ["No", "Yes"])

if st.sidebar.button("Predict"):
    row = encoded[model_columns].median().to_frame().T
    row["studytime"] = p_studytime
    row["failures"] = p_failures
    row["absences"] = p_absences
    row["health"] = p_health
    row["schoolsup"] = 1 if p_schoolsup == "Yes" else 0
    prediction = rf_model.predict(row)[0]
    st.sidebar.success("Predicted final grade: " + str(round(prediction, 1)) + " / 20")

st.subheader("Student groups (K-Means clustering)")
clusters = pd.read_csv("data/student_clusters.csv")
cluster_names = {0: "At-risk", 1: "Social", 2: "Focused"}
clusters["group"] = clusters["cluster"].map(cluster_names)
summary = clusters.groupby("group")[["studytime", "failures", "absences", "goout", "Walc", "health", "G3"]].mean().round(2)
summary["students"] = clusters["group"].value_counts()
st.dataframe(summary)

fig5, ax5 = plt.subplots()
summary["G3"].plot(kind="bar", ax=ax5)
ax5.set_ylabel("Average G3")
st.pyplot(fig5)