from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import re

model = SentenceTransformer("all-MiniLM-L6-v2")

def tfidf_score(resume: str, jd: str) -> float:
    vec = TfidfVectorizer(stop_words="english")
    tfidf = vec.fit_transform([jd, resume])
    return cosine_similarity(tfidf[0], tfidf[1])[0][0]

def semantic_score(resume: str, jd: str) -> float:
    emb = model.encode([jd, resume])
    return cosine_similarity([emb[0]], [emb[1]])[0][0]

def keyword_score(resume: str, keywords: list) -> float:
    resume_lower = resume.lower()
    matched = sum(1 for k in keywords if k.lower() in resume_lower)
    return matched / len(keywords) if keywords else 0

def final_score(resume: str, jd: str, keywords: list) -> dict:
    t = tfidf_score(resume, jd)
    s = semantic_score(resume, jd)
    k = keyword_score(resume, keywords)
    total = round((t * 0.3 + s * 0.5 + k * 0.2) * 100, 2)
    return {"TF-IDF": round(t*100,1), "Semantic": round(s*100,1),
            "Keywords": round(k*100,1), "Total": total}