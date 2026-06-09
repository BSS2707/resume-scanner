import streamlit as st
import pandas as pd
from extractor import extract_text
from scorer import final_score

st.set_page_config(page_title="AI Resume Screener", layout="wide")
st.title("AI Resume Screener")

jd = st.text_area("Paste the job description here", height=200)
keywords = st.text_input("Key skills (comma-separated)", "Python, SQL, Machine Learning")
kw_list = [k.strip() for k in keywords.split(",")]

uploaded = st.file_uploader("Upload resumes (PDF or DOCX)", accept_multiple_files=True)

if st.button("Screen Resumes") and jd and uploaded:
    results = []
    for file in uploaded:
        text = extract_text(file)
        scores = final_score(text, jd, kw_list)
        scores["Candidate"] = file.name
        results.append(scores)

    df = pd.DataFrame(results).sort_values("Total", ascending=False)
    st.subheader("Ranked Candidates")
    st.dataframe(df.set_index("Candidate"), use_container_width=True)
    st.bar_chart(df.set_index("Candidate")[["TF-IDF", "Semantic", "Keywords"]])