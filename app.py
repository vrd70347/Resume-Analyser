import streamlit as st
import spacy
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.title("AI Resume Analyzer")

nlp = spacy.load("en_core_web_sm")

def calculate_similarity(resume, job_desc):
    cv = CountVectorizer()
    matrix = cv.fit_transform([resume, job_desc])
    score = cosine_similarity(matrix)[0][1]
    return round(score * 100, 2)

resume = st.text_area("Paste your Resume")
job_desc = st.text_area("Paste Job Description")

if st.button("Analyze"):
    if resume and job_desc:
        score = calculate_similarity(resume, job_desc)
        st.write(f"ATS Match Score: {score}%")
