import streamlit as st
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import MultinomialNB

# ---------------------- ML MODEL ----------------------
df = pd.read_csv("clean_jobs.csv")

X_text = df["Key Skills"]
Y_text = df["Job Title"]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(X_text)

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(Y_text)

model = MultinomialNB()
model.fit(X, y)

# ---------------------- STREAMLIT CONFIG ----------------------
st.set_page_config(page_title="Job Role Predictor", page_icon="💼", layout="wide")

# ---------------------- CUSTOM CSS ----------------------
st.markdown("""
    <style>
    body {
        background-color: #f8f9fa;
        font-family: 'Poppins', sans-serif;
    }
    .main-title {
        text-align: center;
        font-size: 2.5rem;
        font-weight: 600;
        color: #333;
        margin-bottom: 0.5rem;
    }
    .sub-title {
        text-align: center;
        font-size: 1.1rem;
        color: #555;
        margin-bottom: 2rem;
    }
    .skill-container {
        display: flex;
        flex-wrap: wrap;
        justify-content: center;
        gap: 1rem;
        margin-bottom: 2rem;
    }
    .stButton > button {
        border-radius: 10px;
        height: 3rem;
        width: 8rem;
        font-size: 1rem;
        border: none;
        transition: all 0.2s ease;
    }
    .stButton > button[data-baseweb="button"] {
        background-color: #e0e0e0;
        color: #333;
    }
    .stButton > button[kind="success"] {
        background-color: #00b050 !important;
        color: white !important;
    }
    .predict-btn > button {
        background-color: #007bff !important;
        color: white !important;
        border-radius: 10px;
        padding: 0.8rem 1.5rem;
        font-size: 1.1rem;
    }
    .predict-btn > button:hover {
        background-color: #0056b3 !important;
    }
    .reset-btn > button {
        background-color: #ff4b4b !important;
        color: white !important;
        border-radius: 10px;
        padding: 0.8rem 1.5rem;
        font-size: 1.1rem;
    }
    .add-btn > button {
        background-color: #28a745 !important;
        color: white !important;
        border-radius: 8px;
        font-size: 0.9rem;
        height: 2.5rem;
    }
    .results {
        text-align: center;
        margin-top: 2rem;
    }
    </style>
""", unsafe_allow_html=True)

# ---------------------- TITLES ----------------------
st.markdown("<h1 class='main-title'>💼 Job Role Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-title'>Select your skills or add new ones to discover possible job roles</p>", unsafe_allow_html=True)

# ---------------------- INITIALIZE SESSION ----------------------
if "selected_skills" not in st.session_state:
    st.session_state.selected_skills = set()
if "custom_skills" not in st.session_state:
    st.session_state.custom_skills = set()

# ---------------------- DEFAULT SKILLS ----------------------
default_skills = [
    "Python", "Java", "Solidity", "React", "Node.js", "Machine Learning",
    "Data Analysis", "HTML", "CSS", "JavaScript", "Blockchain", "C++", "SQL"
]

# ---------------------- ADD CUSTOM SKILL ----------------------
st.write("### ✏️ Add your own skill:")
custom_col1, custom_col2 = st.columns([3, 1])
with custom_col1:
    new_skill = st.text_input("Enter skill name", placeholder="e.g., Firebase, Tailwind, Next.js", label_visibility="collapsed")

with custom_col2:
    if st.button("➕ Add Skill", key="add_skill", type="primary"):
        if new_skill.strip():
            skill = new_skill.strip().title()
            st.session_state.custom_skills.add(skill)
            st.session_state.selected_skills.add(skill)
            st.rerun()

# ---------------------- DISPLAY SKILL BUTTONS ----------------------
st.write("### 👇 Click on your skills to select or deselect:")
all_skills = sorted(list(set(default_skills + list(st.session_state.custom_skills))))
cols = st.columns(4)

for i, skill in enumerate(all_skills):
    col = cols[i % 4]
    if skill in st.session_state.selected_skills:
        label = f"✅ {skill}"
        color = "success"
    else:
        label = skill
        color = "secondary"

    if col.button(label, key=f"skill_{i}"):
        if skill in st.session_state.selected_skills:
            st.session_state.selected_skills.remove(skill)
        else:
            st.session_state.selected_skills.add(skill)
        st.rerun()

# ---------------------- ACTION BUTTONS ----------------------
st.markdown("<br>", unsafe_allow_html=True)
submit_col, reset_col = st.columns([2, 1])

with submit_col:
    if st.button("🔍 Predict Job Roles", key="predict", help="Click to predict job roles", type="primary"):
        if not st.session_state.selected_skills:
            st.warning("Please select or add at least one skill.")
        else:
            user_input = [' '.join(st.session_state.selected_skills)]
            X_test = vectorizer.transform(user_input)
            probabilities = model.predict_proba(X_test)[0]
            top3_indices = np.argsort(probabilities)[-3:][::-1]
            top3_jobs = label_encoder.inverse_transform(top3_indices)

            st.markdown("<div class='results'>", unsafe_allow_html=True)
            st.success("### 🎯 Top 3 Predicted Job Roles:")
            for i, job in enumerate(top3_jobs, 1):
                st.markdown(f"**{i}. {job}**")
            st.markdown("</div>", unsafe_allow_html=True)

with reset_col:
    if st.button("🔄 Reset", key="reset", help="Clear all selected skills", type="secondary"):
        st.session_state.selected_skills.clear()
        st.session_state.custom_skills.clear()
        st.rerun()
