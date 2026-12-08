"""Interactive dashboard. Run with:  streamlit run app.py"""
import pandas as pd
import streamlit as st

import analyzer as an

st.set_page_config(page_title="Student Performance Analyzer", layout="wide")
st.title("Student Performance Analyzer")
st.caption("UCI Student Performance dataset (Cortez, 2008), two Portuguese schools. CC BY 4.0.")

subject = st.sidebar.radio("Subject", list(an.SUBJECTS), format_func=str.title)
use_prior = st.sidebar.checkbox("Use G1/G2 (earlier grades) in models", value=False)


@st.cache_data
def get_df(s):
    return an.load_data(s)


@st.cache_resource
def get_models(s, prior):
    return an.train_models(get_df(s), use_prior_grades=prior)


df = get_df(subject)
tab_eda, tab_model, tab_predict = st.tabs(["Explore", "Models", "Predict a student"])

with tab_eda:
    s = an.summary(df)
    c = st.columns(4)
    c[0].metric("Students", s["students"])
    c[1].metric("Mean final grade", s["mean_final_grade"])
    c[2].metric("Pass rate", f"{s['pass_rate']}%")
    c[3].metric("Mean absences", s["mean_absences"])

    left, right = st.columns(2)
    with left:
        st.subheader("Final grade distribution")
        st.bar_chart(df["G3"].value_counts().sort_index())
    with right:
        st.subheader("Compare groups")
        feat = st.selectbox("Feature", [c for c in df.columns
                                        if c not in an.GRADE_COLS + ["passed", "absences", "age"]],
                            index=list(df.columns).index("studytime"))
        gm = an.group_means(df, feat)
        st.bar_chart(gm.set_index(feat)["mean_G3"])
        st.dataframe(gm, hide_index=True)

    st.subheader("Strongest correlations with G3")
    st.bar_chart(an.top_correlations(df))

with tab_model:
    results, fitted, _ = get_models(subject, use_prior)
    st.dataframe(results, hide_index=True, width="stretch")
    st.subheader("What the Random Forest relies on")
    st.bar_chart(an.feature_importance(fitted[("reg", "Random Forest")]))
    if use_prior:
        st.info("With G1/G2 the models mostly copy the earlier grades. Untick the "
                "sidebar option to see what habits and background add.")

with tab_predict:
    _, fitted, _ = get_models(subject, use_prior)
    X = df.drop(columns=["G3", "passed"] + ([] if use_prior else ["G1", "G2"]))
    profile, cols = {}, st.columns(4)
    for i, col in enumerate(X.columns):
        box = cols[i % 4]
        if not pd.api.types.is_numeric_dtype(X[col]):
            profile[col] = box.selectbox(col, sorted(X[col].unique()))
        else:
            profile[col] = box.slider(col, int(X[col].min()), int(X[col].max()),
                                      int(X[col].median()))
    grade, p = an.predict_student(fitted[("reg", "Random Forest")],
                                  fitted[("clf", "Random Forest")],
                                  pd.DataFrame([profile]))
    a, b = st.columns(2)
    a.metric("Predicted final grade (0-20)", f"{grade:.1f}")
    b.metric("Chance of passing", f"{p * 100:.0f}%")
