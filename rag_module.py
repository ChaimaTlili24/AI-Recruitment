import os
import json
import sqlite3
import logging
from textwrap import shorten
from pymongo import MongoClient
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from groq import Groq

# -----------------------------------------------------
# ✅ Setup
# -----------------------------------------------------
load_dotenv()
logging.basicConfig(level=logging.INFO)

INDEX_DIR = os.path.join(os.path.dirname(__file__), "data", "indexes")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MONGO_URI = "mongodb://localhost:27017/"
SQLITE_PATH = "jobs.db"

# -----------------------------------------------------
# ✅ Load FAISS retriever
# -----------------------------------------------------
def load_retriever(k=4):
    emb = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    db = FAISS.load_local(
        os.path.join(INDEX_DIR, "kb_faiss"),
        emb,
        allow_dangerous_deserialization=True
    )
    return db.as_retriever(search_type="similarity", search_kwargs={"k": k})

# -----------------------------------------------------
# ✅ Build context for the given skill set
# -----------------------------------------------------
def build_context(skills, retriever, k=5):
    query = ", ".join(skills)
    hits = retriever.invoke(query)[:k]
    context = "\n\n".join(h.page_content for h in hits)
    return context[:5000]

# -----------------------------------------------------
# ✅ Fetch skills from SQLite + MongoDB
# -----------------------------------------------------
def get_skills_from_db(job_id, candidate_email):
    job_skills, candidate_skills = [], []

    # === From SQLite (jobs.db)
    try:
        conn = sqlite3.connect(SQLITE_PATH)
        cur = conn.cursor()
        cur.execute("PRAGMA table_info(jobs)")
        cols = [row[1] for row in cur.fetchall()]
        if "skills" in cols:
            cur.execute("SELECT skills FROM jobs WHERE id = ?", (job_id,))
            row = cur.fetchone()
            if row and row[0]:
                job_skills = [s.strip() for s in row[0].split(",") if s.strip()]
        conn.close()
    except Exception as e:
        logging.warning(f"⚠️ Could not fetch job skills: {e}")

    # === From MongoDB (cv_database)
    try:
        client = MongoClient(MONGO_URI)
        candidate = client["cv_database"]["candidates"].find_one({"email": candidate_email})
        if candidate and "skills" in candidate:
            candidate_skills = [s.strip() for s in candidate["skills"] if s.strip()]
    except Exception as e:
        logging.warning(f"⚠️ Could not fetch candidate skills: {e}")

    # ✅ Return structured JSON object (not merged)
    return {
        "candidate_skills": candidate_skills,
        "job_skills": job_skills
    }

# -----------------------------------------------------
# ✅ Generate contextual interview questions
# -----------------------------------------------------
def generate_questions_for_skills(skills_dict, n=5):
    """
    skills_dict = {
        "candidate_skills": [...],
        "job_skills": [...]
    }
    """
    candidate_skills = skills_dict.get("candidate_skills", [])
    job_skills = skills_dict.get("job_skills", [])

    # Merge all for context building
    all_skills = list(set(candidate_skills + job_skills))

    retriever = load_retriever()
    context = build_context(all_skills, retriever)

    prompt = f"""
You are an AI interviewer.
Your task is to generate {n} technical interview questions and correct answers,
based on the candidate's and job's skill sets.

Context:
\"\"\"{context}\"\"\"

Candidate Skills: {', '.join(candidate_skills)}
Job Skills: {', '.join(job_skills)}

Rules:
- Focus on overlapping AND missing skills.
- Create concise, relevant technical questions (no HR questions).
- Each item must include a short correct answer (1–3 sentences).
- Return ONLY valid JSON in the form:
[
  {{"question": "...", "answer": "..."}}
]
"""

    try:
        client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        resp = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=1500,
        )

        text = resp.choices[0].message.content.strip()

        # Parse clean JSON
        qa_pairs = json.loads(text)
        logging.info(f"✅ Generated {len(qa_pairs)} questions successfully.")

    except Exception as e:
        logging.warning(f"⚠️ Model output error: {e}")
        qa_pairs = [{"question": "Model failed to generate valid JSON.", "answer": ""}]

    return {
        "candidate_skills": candidate_skills,
        "job_skills": job_skills,
        "qa_pairs": qa_pairs
    }
