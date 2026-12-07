import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

####### 1. Build the model (same steps as the notebook)

def clean_sm(x):
    x = np.where(x == 1, 1, 0)
    return x

s = pd.read_csv("social_media_usage.csv")

ss = pd.DataFrame({
    "sm_li":     clean_sm(s["web1h"]),
    "income":    np.where(s["income"] > 9, np.nan, s["income"]),
    "education": np.where(s["educ2"] > 8, np.nan, s["educ2"]),
    "parent":    np.where(s["par"] > 2, np.nan, clean_sm(s["par"])),
    "married":   np.where(s["marital"] > 6, np.nan, clean_sm(s["marital"])),
    "female":    np.where(s["gender"] > 3, np.nan,
                          np.where(s["gender"] == 2, 1, 0)),
    "age":       np.where(s["age"] > 98, np.nan, s["age"])
})
ss = ss.dropna()

y = ss["sm_li"]
X = ss[["income", "education", "parent", "married", "female", "age"]]

X_train, X_test, y_train, y_test = train_test_split(X.values,
                                                    y,
                                                    stratify=y,
                                                    test_size=0.2,
                                                    random_state=987)

lr = LogisticRegression(class_weight="balanced")
lr.fit(X_train, y_train)

####### 2. App header

st.title("Who's a LinkedIn User?")
st.write("Built by Andrew Kemp · Programming II Final Project")
st.write("Enter a person's characteristics below to predict whether they use LinkedIn. "
         "The model is a logistic regression trained on Pew Research survey data.")

####### 3. User inputs

income_options = {
    "Less than $10,000": 1,
    "$10,000 to $20,000": 2,
    "$20,000 to $30,000": 3,
    "$30,000 to $40,000": 4,
    "$40,000 to $50,000": 5,
    "$50,000 to $75,000": 6,
    "$75,000 to $100,000": 7,
    "$100,000 to $150,000": 8,
    "$150,000 or more": 9
}

education_options = {
    "Less than high school": 1,
    "High school incomplete": 2,
    "High school graduate": 3,
    "Some college, no degree": 4,
    "Two-year associate degree": 5,
    "Four-year college degree": 6,
    "Some postgraduate schooling": 7,
    "Postgraduate or professional degree": 8
}

yes_no = {"No": 0, "Yes": 1}

"### Describe the person"

income_choice = st.selectbox("Household income", list(income_options.keys()), index=7)
education_choice = st.selectbox("Highest level of education", list(education_options.keys()), index=6)
parent_choice = st.selectbox("Parent of a child under 18 living at home?", list(yes_no.keys()))
married_choice = st.selectbox("Married?", list(yes_no.keys()), index=1)
gender_choice = st.selectbox("Gender", ["Female", "Male"])
age = st.slider("Age", 18, 98, 42)

# Convert the choices into the numbers the model uses
income = income_options[income_choice]
education = education_options[education_choice]
parent = yes_no[parent_choice]
married = yes_no[married_choice]

if gender_choice == "Female":
    female = 1
else:
    female = 0

person = [income, education, parent, married, female, age]

####### 4. Prediction

predicted_class = lr.predict([person])
probs = lr.predict_proba([person])
prob = probs[0][1]

"### Prediction"

if predicted_class[0] == 1:
    st.write("✅ This person **is predicted to be a LinkedIn user**.")
else:
    st.write("❌ This person **is predicted NOT to be a LinkedIn user**.")

st.write(f"Probability this person uses LinkedIn: **{round(prob * 100, 1)}%**")

avg = round(ss["sm_li"].mean() * 100, 1)
st.write(f"For comparison, {avg}% of all survey respondents use LinkedIn.")

####### 5. Charts for the marketing team (check box to show/hide)

"### Explore the data"

if st.checkbox("Show how age changes this person's probability"):
    ages = list(range(18, 99))
    age_probs = [lr.predict_proba([[income, education, parent, married, female, each]])[0][1]
                 for each in ages]
    age_df = pd.DataFrame({"age": ages, "probability": age_probs})
    age_plot = alt.Chart(age_df).mark_line().encode(
        x="age",
        y=alt.Y("probability", title="Probability of using LinkedIn"),
        tooltip=["age", "probability"]
    ).properties(title="Same person, different ages").interactive()
    age_plot

if st.checkbox("Show LinkedIn use by income"):
    income_plot = alt.Chart(ss.groupby("income", as_index=False)["sm_li"].mean()).mark_bar().encode(
        x=alt.X("income:O", title="Income (1 = under $10k, 9 = $150k+)"),
        y=alt.Y("sm_li", title="Share using LinkedIn"),
        tooltip=["income", "sm_li"]
    ).properties(title="LinkedIn use by income")
    income_plot

if st.checkbox("Show LinkedIn use by education"):
    edu_plot = alt.Chart(ss.groupby("education", as_index=False)["sm_li"].mean()).mark_bar().encode(
        x=alt.X("education:O", title="Education (1 = less than high school, 8 = postgraduate degree)"),
        y=alt.Y("sm_li", title="Share using LinkedIn"),
        tooltip=["education", "sm_li"]
    ).properties(title="LinkedIn use by education")
    edu_plot

if st.checkbox("Show LinkedIn use by income and education together"):
    combo_plot = alt.Chart(ss.groupby(["income", "education"], as_index=False)["sm_li"].mean()).mark_rect().encode(
        x=alt.X("income:O", title="Income"),
        y=alt.Y("education:O", title="Education"),
        color=alt.Color("sm_li", title="Share using LinkedIn"),
        tooltip=["income", "education", "sm_li"]
    ).properties(title="Where LinkedIn's audience is concentrated")
    combo_plot