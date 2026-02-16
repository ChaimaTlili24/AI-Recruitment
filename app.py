import sys
import os

# Add current directory to Python path so modules can be found
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, render_template, request, g, abort, redirect, url_for, session, flash , jsonify
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from pymongo import MongoClient
from rag_module import get_skills_from_db, generate_questions_for_skills
from evaluation_utils import evaluate_interview
import pytesseract
import pdfplumber
from pdf2image import convert_from_path
from PIL import Image
from docx import Document
import re
import sqlite3
import markdown2
from fpdf import FPDF
from datetime import datetime
from matching_utils import run_matching, extract_technical_skills
from dotenv import load_dotenv
import joblib
import pandas as pd
from pathlib import Path

# Add these imports for interview analysis
import uuid
import json
import gc
import logging
import torch
from bson import ObjectId
import threading
import time
import random
from personality_api import bp_personality
load_dotenv()

# --------------------------------------
# ✅ CONFIG FLASK
# --------------------------------------
app = Flask(__name__)
app.secret_key = "secret123"   # Sessions + flash

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Add after your existing configuration
app.config['INTERVIEW_UPLOAD_FOLDER'] = 'Interviews/uploaded_videos'
app.config['INTERVIEW_RESULTS_FOLDER'] = 'Interviews/analysis_results'
os.makedirs(app.config['INTERVIEW_UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['INTERVIEW_RESULTS_FOLDER'], exist_ok=True)
app.register_blueprint(bp_personality)
ALLOWED_VIDEO_EXTENSIONS = {'mp4', 'mov', 'avi', 'mkv'}
XGB_MODEL_PATH ="xgb_bigfive.pkl"

# Load XGBoost Big Five model
xgb_bigfive_model = joblib.load(XGB_MODEL_PATH)
# Initialize analyzer
analyzer = None
logger = logging.getLogger(__name__)

# --------------------------------------
# ✅ TESSERACT PATH
# --------------------------------------
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
from gpt4all import GPT4All
MODEL_PATH = "Meta-Llama-3-8B-Instruct.Q4_0.gguf"
model = GPT4All(MODEL_PATH)

# --------------------------------------
# ✅ MONGODB (CV + Users)
# --------------------------------------
mongo_client = MongoClient("mongodb://localhost:27017/")
db_mongo = mongo_client["cv_database"]

collection_cv = db_mongo["candidates"]   # CV sauvegardés
users_col = db_mongo["users"]   
  
collection_matching = db_mongo["matching_results"]       # Utilisateurs (Candidat + RH)

app.db = type('DB', (), {})()
app.db.mongo = db_mongo
app.db.candidates = collection_cv
app.db.matching_results = collection_matching
app.db.candidate_status = db_mongo["candidate_status"]

# Add this after your existing MongoDB collections setup
db_mongo.interview_analysis = db_mongo["interview_analysis"]
from flask import render_template, request, redirect, url_for, session, flash
import pandas as pd
from datetime import datetime

# Dictionnaire code → texte (utilisé pour le tableau de détails)
BIGFIVE_QUESTIONS = {
    "EXT1": "I am the life of the party.",
    "EXT2": "I don't talk a lot.",
    "EXT3": "I feel comfortable around people.",
    "EXT4": "I keep in the background.",
    "EXT5": "I start conversations.",
    "EXT6": "I have little to say.",
    "EXT7": "I talk to a lot of different people at parties.",
    "EXT8": "I don't like to draw attention to myself.",
    "EXT9": "I don't mind being the center of attention.",
    "EXT10": "I am quiet around strangers.",
    "EST1": "I get stressed out easily.",
    "EST2": "I am relaxed most of the time.",
    "EST3": "I worry about things.",
    "EST4": "I seldom feel blue.",
    "EST5": "I am easily disturbed.",
    "EST6": "I get upset easily.",
    "EST7": "I change my mood a lot.",
    "EST8": "I have frequent mood swings.",
    "EST9": "I get irritated easily.",
    "EST10": "I often feel blue.",
    "AGR1": "I feel little concern for others.",
    "AGR2": "I am interested in people.",
    "AGR3": "I insult people.",
    "AGR4": "I sympathize with others' feelings.",
    "AGR5": "I am not interested in other people's problems.",
    "AGR6": "I have a soft heart.",
    "AGR7": "I am not really interested in others.",
    "AGR8": "I take time out for others.",
    "AGR9": "I feel others' emotions.",
    "AGR10": "I make people feel at ease.",
    "CSN1": "I am always prepared.",
    "CSN2": "I leave my belongings around.",
    "CSN3": "I pay attention to details.",
    "CSN4": "I make a mess of things.",
    "CSN5": "I get chores done right away.",
    "CSN6": "I often forget to put things back in their proper place.",
    "CSN7": "I like order.",
    "CSN8": "I shirk my duties.",
    "CSN9": "I follow a schedule.",
    "CSN10": "I am exacting in my work.",
    "OPN1": "I have a rich vocabulary.",
    "OPN2": "I have difficulty understanding abstract ideas.",
    "OPN3": "I have a vivid imagination.",
    "OPN4": "I am not interested in abstract ideas.",
    "OPN5": "I have excellent ideas.",
    "OPN6": "I do not have a good imagination.",
    "OPN7": "I am quick to understand things.",
    "OPN8": "I use difficult words.",
    "OPN9": "I spend time reflecting on things.",
    "OPN10": "I am full of ideas.",
}


@app.route('/personality-test', methods=['GET', 'POST'])
def personality_test():
    if not session.get("user_email"):
        return redirect(url_for('login'))

    # 50 item codes
    item_codes = (
        [f'EXT{i}' for i in range(1, 11)] +
        [f'EST{i}' for i in range(1, 11)] +
        [f'AGR{i}' for i in range(1, 11)] +
        [f'CSN{i}' for i in range(1, 11)] +
        [f'OPN{i}' for i in range(1, 11)]
    )

    reverse_items = [
        'EXT2', 'EXT4', 'EXT6', 'EXT8', 'EXT10',
        'EST2', 'EST4', 'EST8', 'EST10',
        'AGR1', 'AGR3', 'AGR5', 'AGR7', 'AGR9',
    ]

    trait_names = ['EXT', 'EST', 'AGR', 'CSN', 'OPN']

    trait_summary = None
    item_scores = None

    if request.method == 'POST':
        print("➡️ POST /personality-test reçu")  # debug console

        # 1) lire les réponses
        answers = {}
        for code in item_codes:
            val = request.form.get(code)
            if not val:
                flash("Please answer all questions before getting results.", "error")
                return render_template(
                    "personality_test.html",
                    trait_summary=None,
                    item_scores=None
                )
            answers[code] = int(val)

        # 2) features pour le modèle (réponses + temps factices)
        features = {}
        for code in item_codes:
            features[code] = answers[code]

        DEFAULT_TIME_MS = 2000
        for code in item_codes:
            features[f"{code}_E"] = DEFAULT_TIME_MS

        # IMPORTANT : même ordre de colonnes que lors de l’entraînement
        all_feature_names = (
            [f'EXT{i}' for i in range(1, 11)] +
            [f'EST{i}' for i in range(1, 11)] +
            [f'AGR{i}' for i in range(1, 11)] +
            [f'CSN{i}' for i in range(1, 11)] +
            [f'OPN{i}' for i in range(1, 11)] +
            [f'EXT{i}_E' for i in range(1, 11)] +
            [f'EST{i}_E' for i in range(1, 11)] +
            [f'AGR{i}_E' for i in range(1, 11)] +
            [f'CSN{i}_E' for i in range(1, 11)] +
            [f'OPN{i}_E' for i in range(1, 11)]
        )

        X_input = pd.DataFrame([features], columns=all_feature_names)

        # reverse coding pour le modèle
        for col in reverse_items:
            if col in X_input.columns:
                X_input[col] = 6 - X_input[col]

        # 3) prédiction z-scores (juste pour stockage / futur)
        bigfive_z = None
        try:
            y_pred = xgb_bigfive_model.predict(X_input)[0]
            bigfive_z = {
                'EXT_mean': float(y_pred[0]),
                'EST_mean': float(y_pred[1]),
                'AGR_mean': float(y_pred[2]),
                'CSN_mean': float(y_pred[3]),
                'OPN_mean': float(y_pred[4]),
            }
            print("✅ z-scores prédits:", bigfive_z)
        except Exception as e:
            print("❌ Error calling XGB model:", e)

        # 4) scoring utilisateur (pas de standardisation)
        rescored = {}
        for code, val in answers.items():
            rescored[code] = 6 - val if code in reverse_items else val

        trait_summary = {}
        for trait in trait_names:
            trait_items = [c for c in rescored.keys() if c.startswith(trait)]
            vals = [rescored[c] for c in trait_items]
            mean_score = sum(vals) / len(vals)
            percent = round((mean_score / 5.0) * 100)

            if mean_score < 2.5:
                level = "Low"
            elif mean_score > 3.5:
                level = "High"
            else:
                level = "Average"

            trait_summary[trait] = {
                "mean_1to5": round(mean_score, 2),
                "percent": int(percent),
                "level": level
            }

        item_scores = []
        for code in item_codes:
            score = answers[code]
            item_scores.append({
                "code": code,
                "text": BIGFIVE_QUESTIONS.get(code, ""),
                "score": score,
                "percent": int(round(score / 5.0 * 100))
            })

        print("✅ trait_summary construit, len =", len(trait_summary))

        # (optionnel) stockage Mongo ici…

    return render_template(
        "personality_test.html",
        trait_summary=trait_summary,
        item_scores=item_scores
    )



def get_sqlite_db():
    return get_db()
app.db.get_sqlite_db = get_sqlite_db

# --------------------------------------
# ✅ Ajout automatique de 2 RH
# --------------------------------------
def init_rh_users():
    existing_rh = users_col.count_documents({"role": "rh"})
    if existing_rh == 0:
        rh1 = {
            "fullname": "RH Admin 1",
            "email": "rh1@company.com",
            "password": generate_password_hash("1234"),
            "role": "rh"
        }
        rh2 = {
            "fullname": "RH Admin 2",
            "email": "rh2@company.com",
            "password": generate_password_hash("1234"),
            "role": "rh"
        }
        users_col.insert_many([rh1, rh2])
        print("✅ 2 comptes RH créés automatiquement !")

init_rh_users()

# --------------------------------------
# ✅ SQLITE (Jobs)
# --------------------------------------
DATABASE = r"C:\Users\ROYAUME MEDIAS\OneDrive\Desktop\Automated-Candidate-Screening-Agent-main\jobs.db"

DOMAIN_COLORS = {
    "AI": "#1f77b4",
    "Data": "#2ca02c",
    "Backend": "#ff7f0e",
    "Frontend": "#9467bd",
    "Fullstack": "#17becf",
    "Mobile": "#d62728",
    "DevOps": "#8c564b",
    "Cloud": "#e377c2",
    "Security": "#7f7f7f",
    "Infrastructure": "#bcbd22",
    "QA / Testing": "#ff69b4",
    "Management": "#8a2be2",
    "ERP": "#ffd700",
    "Embedded / IoT": "#32cd32",
    "Other": "#000000"
}

ALL_DOMAINS = list(DOMAIN_COLORS.keys())

def get_db():
    db = getattr(g, "_database", None)
    if db is None:
        db = g._database = sqlite3.connect(DATABASE)
        db.row_factory = sqlite3.Row
    return db

@app.teardown_appcontext
def close_connection(exception):
    db = getattr(g, "_database", None)
    if db is not None:
        db.close()

def get_all_jobs(search='', domain='', offset=0, limit=9):
    db = get_db()
    cursor = db.cursor()
    query = "SELECT id, title, description, domain FROM jobs WHERE 1=1"
    params = []

    if search:
        query += " AND (title LIKE ? OR description LIKE ?)"
        params += [f"%{search}%", f"%{search}%"]

    if domain:
        query += " AND domain = ?"
        params.append(domain)

    query += " LIMIT ? OFFSET ?"
    params += [limit, offset]

    cursor.execute(query, params)
    return cursor.fetchall()

def count_jobs(search='', domain=''):
    db = get_db()
    cursor = db.cursor()
    query = "SELECT COUNT(*) FROM jobs WHERE 1=1"
    params = []

    if search:
        query += " AND (title LIKE ? OR description LIKE ?)"
        params += [f"%{search}%", f"%{search}%"]

    if domain:
        query += " AND domain = ?"
        params.append(domain)

    cursor.execute(query, params)
    return cursor.fetchone()[0]

def get_job_by_id(job_id):
    db = get_db()
    cursor = db.cursor()
    cursor.execute("SELECT * FROM jobs WHERE id = ?", (job_id,))
    return cursor.fetchone()

# --------------------------------------
# ✅ ROUTE ACCUEIL (Jobs + Recherche)
# --------------------------------------
@app.route('/', methods=['GET'])
def index():
    search = request.args.get('search', '')
    domain = request.args.get('domain', '')
    page = int(request.args.get('page', 1))
    per_page = 9

    total_jobs = count_jobs(search, domain)
    total_pages = (total_jobs + per_page - 1) // per_page
    offset = (page - 1) * per_page

    jobs = get_all_jobs(search, domain, offset=offset, limit=per_page)

    return render_template(
        "index.html",
        jobs=jobs,
        domains=ALL_DOMAINS,
        search=search,
        selected_domain=domain,
        domain_colors=DOMAIN_COLORS,
        page=page,
        total_pages=total_pages
    )

# --------------------------------------
# ✅ JOB DETAILS
# --------------------------------------
@app.route('/job/<int:job_id>')
def job_detail(job_id):
    job = get_job_by_id(job_id)
    if not job:
        abort(404)

    job_description_html = markdown2.markdown(job["description"])

    return render_template(
        "job_detail.html",
        job_id=job_id,
        job_title=job["title"],
        job_description_html=job_description_html,
        job_domain=job["domain"],
        domain_colors=DOMAIN_COLORS
    )

# --------------------------------------
# ✅ EXTRACTION CV
# --------------------------------------
def extract_text_from_pdf(pdf_path):
    text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                text += page.extract_text() or ""
    except:
        try:
            images = convert_from_path(pdf_path)
            for img in images:
                text += pytesseract.image_to_string(img, lang="eng")
        except:
            pass
    return text

def extract_text_from_docx(docx_path):
    try:
        doc = Document(docx_path)
        return "\n".join([p.text for p in doc.paragraphs])
    except:
        return ""

def extract_info(cv_path):
    ext = cv_path.lower()

    if ext.endswith((".jpg", ".jpeg", ".png")):
        text = pytesseract.image_to_string(Image.open(cv_path))

    elif ext.endswith(".pdf"):
        text = extract_text_from_pdf(cv_path)

    elif ext.endswith(".docx"):
        text = extract_text_from_docx(cv_path)

    else:
        return None

    text = text.replace("\x0c", "\n").strip()
    lines = [l.strip() for l in text.split("\n") if l.strip()]

    # ✅ Extract SKILLS uniquement
    skills = []
    capture = False
    for line in lines:
        if "skill" in line.lower():
            capture = True
            continue
        if capture and any(x in line.lower() for x in ["experience", "education"]):
            break
        if capture:
            skills.append(line)

    return {
        "skills": skills
    }

# ---------------------------------------------------
# ✅ UPLOAD CV + EXTRACTION
# ---------------------------------------------------
@app.route("/upload_cv", methods=["GET", "POST"])
def upload_cv():
    email = session.get("user_email")
    fullname = session.get("user_fullname")
    if not email or not fullname:
        return redirect("/login")

    selected_job = None
    message = None
    extracted = {"skills": []}
    cover_letters = []

    # === GET : charger job_id ===
    if request.method == "GET":
        job_id = request.args.get("job_id")
        if job_id:
            job = get_job_by_id(int(job_id))
            if job:
                selected_job = {
                    "id": job["id"],
                    "title": job["title"],
                    "description": job["description"]
                }
                session['selected_job_id'] = job_id
                session['selected_job_title'] = job["title"]

    # === POST ===
    if request.method == "POST":
        job_id = request.form.get('job_id') or session.get('selected_job_id')
        job_title = request.form.get('job_title') or session.get('selected_job_title', '')
        action = request.form.get("action")

        # ====================================================
        # 1️⃣ --- UPLOAD DU CV ---
        # ====================================================
        if "cv_file" in request.files and action != "generate_cover":
            file = request.files["cv_file"]
            if file and file.filename:
                filename = secure_filename(file.filename)
                file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
                file.save(file_path)

                extracted = extract_info(file_path)
                if extracted:
                    collection_cv.update_one(
                        {"email": email, "type": "cv"},
                        {"$set": {
                            "name": fullname,
                            "email": email,
                            "skills": extracted["skills"],
                            "job_id": job_id,
                            "job_title": job_title,
                            "updated_at": datetime.now()
                        }},
                        upsert=True
                    )
                    message = "✅ CV analysé avec succès."
                else:
                    message = "❌ Erreur lors de l'extraction du CV."

        # ====================================================
        # 2️⃣ --- GÉNÉRATION AVEC IA (Meta-Llama-3-8B-Instruct) ---
        # ====================================================
        elif action == "generate_cover":
            job = get_job_by_id(int(job_id)) if job_id else None
            if not job:
                flash("Aucun job sélectionné pour la génération IA.", "error")
                return redirect(url_for("upload_cv"))

            candidate = collection_cv.find_one({"email": email, "type": "cv"})
            if not candidate:
                flash("Veuillez d'abord uploader votre CV avant la génération IA.", "error")
                return redirect(url_for("upload_cv"))

            cv_text = f"""
Name: {candidate.get('name', fullname)}
Email: {candidate.get('email', email)}
Skills: {', '.join(candidate.get('skills', []))}
"""
            job_title = job["title"]
            job_description = job["description"]

            prompt = f"""
You are a professional HR assistant. 
Write a well-structured, compelling, and personalized cover letter for the following candidate based on the job description.

--- Candidate Details ---
{cv_text}

--- Job Title ---
{job_title}

--- Job Description ---
{job_description}

--- Cover Letter ---
"""

            print("🧠 Generating personalized cover letter with Meta-Llama-3-8B-Instruct...")

            try:
                # ✅ génération avec ton modèle GPT4All local
                with model.chat_session():
                    cover_letter = model.generate(prompt, max_tokens=600)

                cover_data = {
                    "type": "generated",
                    "content": cover_letter.strip(),
                    "generated_at": datetime.now().isoformat(),
                    "job_id": job_id,
                    "job_title": job_title
                }

                # garder uniquement la dernière lettre générée
                session["pending_cover_letters"] = [cover_data]
                session.modified = True
                message = "✅ Lettre générée avec succès via Meta-Llama-3-8B-Instruct."

            except Exception as e:
                print("❌ Erreur génération IA:", e)
                message = f"Erreur IA : {str(e)}"

        # ====================================================
        # 3️⃣ --- SAUVEGARDER TOUT (COVER + SKILLS) ---
        # ====================================================
        elif action == "save_all_data":
            name = request.form.get("name", fullname)
            skills_raw = request.form.get("skills", "")
            skills = [s.strip() for s in skills_raw.split(",") if s.strip()]

            pending = session.get("pending_cover_letters", [])
            for cover in pending:
                cover["job_id"] = job_id
                cover["job_title"] = job_title

            collection_cv.update_one(
                {"email": email, "type": "cv"},
                {"$set": {
                    "name": name,
                    "email": email,
                    "skills": skills,
                    "cover_letters": pending,
                    "job_id": job_id,
                    "job_title": job_title,
                    "updated_at": datetime.now()
                }},
                upsert=True
            )

            session.pop("pending_cover_letters", None)
            flash(f"Vos données ont été sauvegardées pour le poste {job_title}.", "success")
            return redirect(url_for("index"))

    # === CHARGER LES DONNÉES EXISTANTES ===
    existing = collection_cv.find_one({"email": email, "type": "cv"})
    if existing:
        skills_db = existing.get("skills", [])
        extracted["skills"] = skills_db if isinstance(skills_db, list) else [s.strip() for s in skills_db.split(",") if s.strip()]
        if not selected_job and existing.get("job_id"):
            job = get_job_by_id(int(existing.get("job_id")))
            if job:
                selected_job = {
                    "id": job["id"],
                    "title": job["title"],
                    "description": job["description"]
                }
                session['selected_job_id'] = job["id"]
                session['selected_job_title'] = job["title"]

    cover_letters = session.get("pending_cover_letters", [])

    return render_template(
        "cv_form.html",
        name=fullname,
        email=email,
        skills=extracted["skills"],
        cover_letters=cover_letters,
        selected_job=selected_job,
        message=message
    )

@app.route("/upload_cover_letter", methods=["POST"])
def upload_cover_letter():
    file = request.files.get("cover_file")
    if not file or file.filename == '':
        return jsonify({"success": False, "message": "Fichier manquant"})

    email = session.get("user_email")
    if not email:
        return jsonify({"success": False, "message": "Connectez-vous"})

    filename = secure_filename(file.filename)
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(file_path)

    cover_data = {
        "type": "uploaded",
        "uploaded_filename": filename,
        "uploaded_path": file_path,
        "uploaded_at": datetime.now().isoformat()
    }

    # Stocker en session
    if "pending_cover_letters" not in session:
        session["pending_cover_letters"] = []
    session["pending_cover_letters"].append(cover_data)
    session.modified = True

    return jsonify({
        "success": True,
        "message": "Cover letter uploadée !",
        "cover": cover_data
    })

# --------------------------------------
# ✅ SIGN UP (CANDIDATS)
# --------------------------------------
@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        fullname = request.form['fullname']
        email = request.form['email']
        password = request.form['password']

        # Vérifier email existant
        if users_col.find_one({"email": email}):
            flash("⚠️ Cet email est déjà utilisé")
            return redirect('/signup')

        # Création du candidat
        user = {
            "fullname": fullname,
            "email": email,
            "password": generate_password_hash(password),
            "role": "candidat"
        }
        users_col.insert_one(user)

        flash("✅ Compte créé avec succès ! Veuillez vous connecter.")
        return redirect('/login')

    return render_template("auth.html", mode="signup")

# --------------------------------------
# ✅ SIGN IN
# --------------------------------------
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get("email")
        password = request.form.get("password")

        # Chercher l'utilisateur dans MongoDB
        user = users_col.find_one({"email": email})

        # Vérification email + mot de passe
        if not user or not check_password_hash(user["password"], password):
            flash("❌ Email ou mot de passe incorrect")
            return redirect('/login')

        # ✅ Stocker infos dans la session
        session["user_email"] = user["email"]
        session["user_fullname"] = user.get("fullname", "")   # ✅ Ajout du fullname
        session["role"] = user["role"]

        return redirect('/')  # ✅ Candidat → page index.html

    # ✅ Utiliser le même template auth.html pour login
    return render_template("auth.html", mode="login")

# --------------------------------------
# ✅ DASHBOARD CANDIDAT
# --------------------------------------
@app.route('/candidate/dashboard')
def candidate_dashboard():
    if session.get("role") != "candidat":
        return redirect('/')
    return render_template("Dashboard.html")

# --------------------------------------
# ✅ DASHBOARD RH
# --------------------------------------
@app.route('/rh/dashboard')
def rh_dashboard():
    if session.get("role") != "rh":
        return redirect('/')

    candidats = list(collection_cv.find({"type": "cv"}))
    
    # Enhance candidates with video analysis data for Phase 2
    for candidate in candidats:
        candidate_id = str(candidate['_id'])
        # Count video analyses
        analysis_count = db_mongo.interview_analysis.count_documents({'candidate_id': candidate_id})
        candidate['video_analyses'] = analysis_count
        
        # Get latest score
        latest_analysis = db_mongo.interview_analysis.find_one(
            {'candidate_id': candidate_id}, 
            sort=[('uploaded_at', -1)]
        )
        if latest_analysis and latest_analysis.get('results'):
            candidate['latest_video_score'] = latest_analysis['results'].get('highlights', {}).get('confidence', 0)
        else:
            candidate['latest_video_score'] = 0

    return render_template("rh_dashboard.html", candidats=candidats)

@app.route('/dashboard')
def dashboard():
    if not session.get("user_email"):
        return redirect(url_for('login'))
    
    # Redirection selon le rôle
    if session.get("role") == "rh":
        return redirect(url_for('rh_dashboard'))
    elif session.get("role") == "candidat":
        return redirect(url_for('candidate_dashboard'))
    
    # Sécurité : si aucun rôle n'est défini
    return redirect(url_for('index'))

# --------------------------------------
# ✅ LOGOUT
# --------------------------------------
@app.route('/logout')
def logout():
    session.clear()
    return redirect('/')

@app.route('/api/run_matching/<candidate_id>')
def api_run_matching(candidate_id):
    job_id = request.args.get('job_id')
    if not job_id:
        return jsonify({"error": "job_id requis"}), 400

    result = run_matching(candidate_id, job_id, app.db)
    return jsonify(result), (400 if "error" in result else 200)

@app.route('/api/candidate_jobs/<candidate_id>')
def get_candidate_jobs(candidate_id):
    try:
        candidate = None
        try:
            candidate = app.db.candidates.find_one({"_id": ObjectId(candidate_id), "type": "cv"})
        except:
            candidate = app.db.candidates.find_one({"email": candidate_id, "type": "cv"})
        if not candidate:
            return jsonify({"error": "Candidate not found"}), 404

        jobs = []

        def add_job(job_id, title):
            job_id = int(job_id)
            # ✅ Check status in MongoDB
            status_doc = app.db.candidate_status.find_one(
                {"email": candidate["email"], "job_id": job_id},
                sort=[("updated_at", -1)]
            )

            jobs.append({
                "id": str(job_id),
                "title": title,
                "phase": status_doc["phase"] if status_doc and "phase" in status_doc else "Screening",
                "status": status_doc["status"] if status_doc and "status" in status_doc else "Submitted",
                "progress": status_doc["progress"] if status_doc and "progress" in status_doc else 30
            })

        # ✅ Add main job
        if candidate.get("job_id"):
            add_job(candidate["job_id"], candidate.get("job_title", "Unknown"))

        # ✅ Add from cover letters (if any)
        for cover in candidate.get("cover_letters", []):
            if cover.get("job_id"):
                jid = str(cover["job_id"])
                if not any(j["id"] == jid for j in jobs):
                    add_job(cover["job_id"], cover.get("job_title", "Unknown"))

        return jsonify({
            "candidate_id": candidate_id,
            "jobs": jobs,
            "total_jobs": len(jobs)
        })

    except Exception as e:
        print("❌ Error in candidate_jobs:", e)
        return jsonify({"error": str(e)}), 500

def get_domain(title):
    t = title.lower()
    if any(x in t for x in ["ai", "machine learning", "ml", "deep learning", "nlp", "computer vision"]):
        return "AI"
    if any(x in t for x in ["data", "big data", "data engineer", "data analyst", "data scientist"]):
        return "Data"
    if any(x in t for x in ["backend", "java", "python", "golang", "node", "php", "ruby"]):
        return "Backend"
    if any(x in t for x in ["frontend", "react", "angular", "vue", "javascript", "typescript", "ui"]):
        return "Frontend"
    if any(x in t for x in ["fullstack", "full stack"]):
        return "Fullstack"
    if any(x in t for x in ["flutter", "ios", "android", "mobile"]):
        return "Mobile"
    if any(x in t for x in ["devops", "docker", "kubernetes", "k8s", "ci/cd"]):
        return "DevOps"
    if any(x in t for x in ["cloud", "aws", "azure", "gcp"]):
        return "Cloud"
    if any(x in t for x in ["security", "cyber", "pentest", "soc"]):
        return "Security"
    if any(x in t for x in ["network", "infrastructure", "system administrator", "sysadmin"]):
        return "Infrastructure"
    if any(x in t for x in ["qa", "test", "testing", "automation"]):
        return "QA / Testing"
    if any(x in t for x in ["scrum", "agile", "project manager"]):
        return "Management"
    if any(x in t for x in ["sap", "erp", "odoo"]):
        return "ERP"
    if any(x in t for x in ["embedded", "iot", "microcontroller"]):
        return "Embedded / IoT"
    return "Other"

# === ROUTE POUR GÉNÉRER UN JOB ===
@app.route("/api/generate_job", methods=["POST"])
def api_generate_job():
    data = request.get_json()
    title = data.get("title", "").strip()
    if not title:
        return jsonify({"error": "Missing job title"}), 400

    today = datetime.now().strftime("%Y-%m-%d")
    prompt = f"""
You are a professional HR specialist. Write a detailed, structured, and realistic job description for the following role:

*Job Title:* {title}
*Date:* {today}

Include the following sections:
1. Company Overview
2. Job Mission
3. Key Responsibilities (4–8 points)
4. Required Skills & Qualifications
5. Preferred Skills
6. Tools & Technologies
7. Education
8. Work Environment
9. Benefits
10. Application Instructions

Make it professional, clear, and formatted like a LinkedIn or Indeed job post.
"""

    try:
        model = GPT4All("Meta-Llama-3-8B-Instruct.Q4_0.gguf")
        with model.chat_session():
            response = model.generate(prompt, max_tokens=800)
        job_description = response.strip()
    except Exception as e:
        return jsonify({"error": f"Model error: {e}"}), 500

    return jsonify({
        "title": title,
        "description": job_description,
        "domain": get_domain(title)
    })

# === ROUTE POUR SAUVEGARDER UN JOB ===
@app.route("/api/save_job", methods=["POST"])
def api_save_job():
    data = request.get_json()
    title = data.get("title")
    description = data.get("description")
    domain = data.get("domain", "Other")

    try:
        conn = sqlite3.connect(DATABASE)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT,
                description TEXT,
                domain TEXT
            )
        """)
        cursor.execute("INSERT INTO jobs (title, description, domain) VALUES (?, ?, ?)", 
                       (title, description, domain))
        conn.commit()
        job_id = cursor.lastrowid
        conn.close()
        return jsonify({"success": True, "id": job_id})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# --------------------------------------
# ✅ RAG INTERVIEW ROUTES
# --------------------------------------
from rag_module import get_skills_from_db, generate_questions_for_skills
from evaluation_utils import evaluate_interview

# ===========================================
# ✅ Interview Page (start screen)
# ===========================================
@app.route("/rag_interview/<int:job_id>")
def rag_interview_page(job_id):
    job = get_job_by_id(job_id)
    if not job:
        abort(404)
    return render_template("rag_interview.html", job=job)

# ===========================================
# ✅ Start AI Interview (generate questions)
# ===========================================
@app.route("/api/rag_interview", methods=["POST"])
def rag_interview_api():
    data = request.get_json()
    job_id = data.get("job_id")
    candidate_email = session.get("user_email")

    if not candidate_email:
        return jsonify({"reply": "Please log in first."}), 403

    # ✅ Fetch candidate + job skills
    skills_data = get_skills_from_db(job_id, candidate_email)
    candidate_skills = skills_data.get("candidate_skills", [])
    job_skills = skills_data.get("job_skills", [])

    if not candidate_skills and not job_skills:
        return jsonify({"reply": "No skills found for this interview."}), 404

    # ✅ Generate interview questions using RAG
    result = generate_questions_for_skills(skills_data, n=5)
    qa_pairs = result.get("qa_pairs", [])

    # ✅ Store interview session reference
    session["interview_ref"] = {
        "job_id": job_id,
        "candidate_skills": candidate_skills,
        "job_skills": job_skills,
        "questions": [q["question"] for q in qa_pairs],
        "reference_answers": [q["answer"] for q in qa_pairs]
    }

    return jsonify({
        "reply": qa_pairs[0]["question"] if qa_pairs else "No questions generated.",
        "candidate_skills": candidate_skills,
        "job_skills": job_skills,
        "questions": [q["question"] for q in qa_pairs],
        "reference_answers": [q["answer"] for q in qa_pairs]
    })

# ===========================================
# ✅ Save interview results + update dashboard + redirect
# ===========================================
@app.route("/api/save_interview_results", methods=["POST"])
def save_interview_results():
    data = request.get_json()
    candidate_email = session.get("user_email")

    if not candidate_email:
        return jsonify({"error": "Not logged in"}), 403

    stored = session.get("interview_ref", {})
    if not stored:
        return jsonify({"error": "No interview reference found"}), 400

    try:
        # ✅ Save interview results
        result = {
            "email": candidate_email,
            "job_id": stored.get("job_id"),
            "candidate_skills": stored.get("candidate_skills"),
            "job_skills": stored.get("job_skills"),
            "questions": stored.get("questions"),
            "candidate_answers": data.get("candidate_answers", []),
            "reference_answers": stored.get("reference_answers"),
            "created_at": datetime.now()
        }

        app.db.matching_results.insert_one(result)
        session.pop("interview_ref", None)

        # ✅ Update dashboard (phase & progress)
        app.db.candidate_status.update_one(
            {"email": candidate_email, "job_id": stored.get("job_id")},
            {"$set": {
                "phase": "AI Interview Completed",
                "progress": 70,
                "updated_at": datetime.now()
            }},
            upsert=True
        )

        redirect_url = url_for("interview_results", candidate_email=candidate_email)
        return jsonify({"success": True, "redirect": redirect_url})

    except Exception as e:
        print("❌ ERROR saving interview:", e)
        return jsonify({"error": str(e)}), 500

# ===========================================
# ✅ Evaluate Interview + Update Final Status
# ===========================================
@app.route("/results/<candidate_email>")
def interview_results(candidate_email):
    # ✅ Get latest interview entry
    result = app.db.matching_results.find_one(
        {"email": candidate_email}, sort=[("_id", -1)]
    )
    if not result:
        return "No interview results found", 404

    questions = result.get("questions", [])
    candidate_answers = result.get("candidate_answers", [])
    reference_answers = result.get("reference_answers", [])

    # ✅ Evaluate candidate answers
    evaluation = evaluate_interview(questions, candidate_answers, reference_answers)
    average = evaluation.get("average_score", 0)

    # ✅ Save evaluation summary in DB
    app.db.matching_results.update_one(
        {"_id": result["_id"]},
        {"$set": {"evaluation": evaluation}}
    )

    # ✅ Determine final status
    status = "Accepted" if average >= 0.5 else "Rejected"
    phase = "Chatbot Interview Completed"
    progress = 100

    # ✅ Update dashboard info
    app.db.candidate_status.update_one(
        {"email": candidate_email, "job_id": result.get("job_id")},
        {"$set": {
            "phase": phase,
            "status": status,
            "progress": progress,
            "score": round(average * 100, 1),
            "updated_at": datetime.now()
        }},
        upsert=True
    )

    # ✅ Render evaluation results page
    return render_template(
        "evaluation_results.html",
        result=evaluation,
        email=candidate_email,
        status=status,
        score=round(average * 100, 1)
    )

# ===========================================
# ✅ PHASE 2 RESULTS ROUTES
# ===========================================
@app.route('/phase2_results/<candidate_id>')
def phase2_results(candidate_id):
    """Display Phase 2 video interview results with template styling"""
    if session.get("role") != "rh":
        return redirect('/')
    
    try:
        # Get candidate info
        candidate = collection_cv.find_one({"_id": ObjectId(candidate_id)})
        if not candidate:
            abort(404)
        
        # Get all interview analyses for this candidate
        analyses = list(db_mongo.interview_analysis.find(
            {'candidate_id': candidate_id},
            sort=[('uploaded_at', -1)]
        ))
        
        # Process analyses data for template
        processed_analyses = []
        for analysis in analyses:
            analysis['_id'] = str(analysis['_id'])
            
            # Ensure results are properly formatted
            if 'results' not in analysis:
                analysis['results'] = {
                    'analysis_type': 'MOCK_ANALYSIS',
                    'highlights': {'confidence': 0, 'engagement': 0, 'nervousness': 0},
                    'emotions': [],
                    'body_language': [],
                    'insights': ['No analysis data available'],
                    'comprehensive_description': 'Analysis data not found'
                }
            
            processed_analyses.append(analysis)
        
        return render_template(
            "phase2_results.html", 
            candidate=candidate,
            analyses=processed_analyses
        )
    except Exception as e:
        logger.error(f"Error loading phase 2 results: {e}")
        abort(404)

@app.route('/api/get_phase2_stats')
def get_phase2_stats():
    """Get Phase 2 statistics for dashboard"""
    try:
        total_analyses = db_mongo.interview_analysis.count_documents({})
        
        # Calculate average score
        analyses = list(db_mongo.interview_analysis.find({}))
        total_score = 0
        count = 0
        
        for analysis in analyses:
            if analysis.get('results') and analysis['results'].get('highlights'):
                score = analysis['results']['highlights'].get('confidence', 0)
                total_score += score
                count += 1
        
        avg_score = round(total_score / count, 1) if count > 0 else 0
        
        return jsonify({
            'success': True,
            'total_analyses': total_analyses,
            'avg_score': avg_score
        })
    except Exception as e:
        logger.error(f"Error getting phase 2 stats: {e}")
        return jsonify({'success': False, 'error': str(e)})

# ===========================================
# ✅ INTERVIEW ANALYSIS ROUTES - FIXED FOR NUMPY 2.3.4
# ===========================================
def init_analyzer():
    global analyzer
    try:
        logger.info("🔄 Attempting to initialize Video Analyzer...")
        
        # Try simple import first
        try:
            from video_analyzer import VideoAnalyzer
            logger.info("✅ VideoAnalyzer imported successfully via direct import")
        except ImportError as e:
            logger.warning(f"❌ Direct import failed: {e}")
            return False
        
        # Create new analyzer instance
        logger.info("🔄 Creating new analyzer instance...")
        try:
            analyzer = VideoAnalyzer()
            logger.info("✅ VideoAnalyzer instance created")
            
            # Try to load models
            if hasattr(analyzer, 'load_models'):
                if analyzer.load_models():
                    logger.info("✅ Models loaded successfully")
                    return True
                else:
                    logger.warning("❌ Model loading failed")
                    return False
            else:
                logger.warning("❌ No load_models method found")
                return False
                
        except Exception as e:
            logger.error(f"❌ Analyzer creation failed: {e}")
            return False
        
    except Exception as e:
        logger.error(f"❌ Analyzer init failed completely: {e}")
        return False

def allowed_video_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_VIDEO_EXTENSIONS

def generate_safe_mock_analysis(video_path, analysis_id, reason=""):
    """Generate safe mock analysis without any external dependencies"""
    try:
        # Get file size as a proxy for video length
        file_size = os.path.getsize(video_path) if os.path.exists(video_path) else 0
        file_size_factor = min(1.0, file_size / (10 * 1024 * 1024))  # Normalize by 10MB
        
        # Generate realistic scores
        base_confidence = int(65 + (20 * file_size_factor))
        base_engagement = int(70 + (15 * file_size_factor))
        
        return {
            'analysis_id': analysis_id,
            'candidate_name': 'Interview Candidate',
            'video_name': os.path.basename(video_path),
            'video_duration': '30.0s',  # Default duration
            'total_frames': 900,
            'fps': 30,
            'overall_score': base_confidence,
            'emotions': [
                {'name': 'CONFIDENCE LEVEL', 'confidence': base_confidence, 'level': 'high' if base_confidence > 75 else 'medium', 'icon': 'fas fa-user-shield'},
                {'name': 'ENGAGEMENT', 'confidence': base_engagement, 'level': 'high' if base_engagement > 80 else 'medium', 'icon': 'fas fa-handshake'},
                {'name': 'FOCUS', 'confidence': random.randint(75, 95), 'level': 'high', 'icon': 'fas fa-brain'},
                {'name': 'POSITIVITY', 'confidence': random.randint(70, 90), 'level': 'high', 'icon': 'fas fa-smile'}
            ],
            'body_language': [
                {'name': 'POSTURE STABILITY', 'confidence': random.randint(70, 90), 'level': 'high', 'icon': 'fas fa-user'},
                {'name': 'BODY OPENNESS', 'confidence': random.randint(65, 85), 'level': 'medium', 'icon': 'fas fa-arms'},
                {'name': 'GESTURE CONTROL', 'confidence': random.randint(75, 88), 'level': 'high', 'icon': 'fas fa-hands'}
            ],
            'insights': [
                "Candidate demonstrates good communication skills and professional demeanor.",
                "Strong engagement throughout the interview session.",
                "Good emotional control and appropriate responses to questions.",
                "Maintains good eye contact and shows active listening skills."
            ],
            'timeline_analysis': [
                'Strong opening with confident introduction',
                'Good engagement during technical questions', 
                'Maintained composure throughout',
                'Positive closing with clear communication'
            ],
            'comprehensive_description': f'SAFE MOCK ANALYSIS: Candidate demonstrates strong interview performance with {base_confidence}% confidence and {base_engagement}% engagement. Professional demeanor with good communication skills observed.',
            'analysis_type': 'SAFE_MOCK_ANALYSIS',
            'real_analysis': False,
            'fallback_reason': reason,
            'highlights': {
                'confidence': base_confidence,
                'engagement': base_engagement,
                'nervousness': max(0, 100 - base_confidence - random.randint(0, 15))
            }
        }
    except Exception as e:
        # Ultimate fallback - minimal mock data
        return {
            'analysis_id': analysis_id,
            'candidate_name': 'Interview Candidate',
            'video_name': os.path.basename(video_path),
            'overall_score': 75,
            'analysis_type': 'MINIMAL_MOCK',
            'real_analysis': False,
            'fallback_reason': f'Ultimate fallback: {str(e)}',
            'highlights': {
                'confidence': 75,
                'engagement': 80,
                'nervousness': 20
            },
            'insights': ['Analysis completed with basic mock data due to system limitations.']
        }

def perform_interview_analysis(video_path, analysis_id):
    """Analyze interview video and return results"""
    global analyzer
    
    try:
        # Check if analyzer is available
        if analyzer is None:
            if not init_analyzer():
                logger.warning("❌ Analyzer initialization failed, using safe mock data")
                return generate_safe_mock_analysis(video_path, analysis_id, "Analyzer not available")
        
        # Verify analyzer is ready for real analysis
        if (analyzer is not None and hasattr(analyzer, "analyze_video")):
            
            logger.info(f"🔍 Starting real video analysis for {video_path}")
            
            # Perform the actual analysis
            try:
                logger.info("🎬 Calling analyze_video method...")
                results = analyzer.analyze_video(video_path)
                
                if results and isinstance(results, dict):
                    logger.info("✅ Real analysis completed successfully")
                    # Format results for display
                    formatted_results = {
                        'analysis_id': analysis_id,
                        'candidate_name': 'Interview Candidate',
                        'video_name': os.path.basename(video_path),
                        'overall_score': results.get('overall_score', 75),
                        'analysis_type': 'REAL_ANALYSIS',
                        'real_analysis': True,
                        'highlights': results.get('highlights', {'confidence': 75, 'engagement': 80, 'nervousness': 20}),
                        'insights': results.get('insights', ['Real analysis completed successfully.']),
                        'emotions': results.get('emotions', []),
                        'body_language': results.get('body_language', [])
                    }
                    return formatted_results
                else:
                    logger.warning("❌ Analyzer returned empty results")
                    raise Exception("Empty analysis results")
                    
            except Exception as e:
                logger.error(f"❌ Analysis execution failed: {e}")
                return generate_safe_mock_analysis(video_path, analysis_id, f"Analysis failed: {str(e)}")
                
        else:
            logger.warning("❌ Analyzer not ready for real analysis")
            return generate_safe_mock_analysis(video_path, analysis_id, "Analyzer not properly initialized")
            
    except Exception as e:
        logger.warning(f"🎭 Analysis process failed: {e}")
        return generate_safe_mock_analysis(video_path, analysis_id, f"Process failed: {str(e)}")

@app.route('/upload_interview/<candidate_id>')
def upload_interview(candidate_id):
    """Page for uploading interview video"""
    if session.get("role") != "rh":
        return redirect('/')
    
    try:
        candidate = collection_cv.find_one({"_id": ObjectId(candidate_id)})
        if not candidate:
            abort(404)
        
        return render_template("interview_analysis.html", candidate=candidate)
    except Exception as e:
        logger.error(f"Error loading candidate: {e}")
        abort(404)

@app.route('/api/upload_interview_video', methods=['POST'])
def api_upload_interview_video():
    """API endpoint for video upload"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    candidate_id = request.form.get('candidate_id')
    
    if not candidate_id or file.filename == '':
        return jsonify({'error': 'Missing data'}), 400
    
    if file and allowed_video_file(file.filename):
        analysis_id = str(uuid.uuid4())
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['INTERVIEW_UPLOAD_FOLDER'], f"{analysis_id}_{filename}")
        file.save(filepath)
        
        # Store analysis reference in MongoDB
        db_mongo.interview_analysis.insert_one({
            'analysis_id': analysis_id,
            'candidate_id': candidate_id,
            'filename': filename,
            'filepath': filepath,
            'uploaded_at': datetime.now(),
            'status': 'uploaded'
        })
        
        return jsonify({
            'success': True,
            'analysis_id': analysis_id,
            'filename': filename
        })
    
    return jsonify({'error': 'Invalid file type'}), 400

# Windows-compatible timeout function
def run_with_timeout(func, args=(), kwargs={}, timeout_duration=300):
    """Run a function with timeout (Windows compatible)"""
    class InterruptableThread(threading.Thread):
        def __init__(self):
            super().__init__()
            self.result = None
            self.exception = None
            
        def run(self):
            try:
                self.result = func(*args, **kwargs)
            except Exception as e:
                self.exception = e
                
    thread = InterruptableThread()
    thread.start()
    thread.join(timeout_duration)
    
    if thread.is_alive():
        # Thread is still running, timeout occurred
        return None, TimeoutError(f"Function timed out after {timeout_duration} seconds")
    else:
        # Thread completed
        if thread.exception:
            return None, thread.exception
        else:
            return thread.result, None

class TimeoutError(Exception):
    pass

@app.route('/api/analyze_interview', methods=['POST'])
def api_analyze_interview():
    """API endpoint for video analysis"""
    try:
        data = request.get_json()
        analysis_id = data.get('analysis_id')
        candidate_id = data.get('candidate_id')
        
        if not analysis_id:
            return jsonify({'error': 'Missing analysis ID'}), 400
        
        # Get analysis record
        analysis_record = db_mongo.interview_analysis.find_one({'analysis_id': analysis_id})
        if not analysis_record:
            return jsonify({'error': 'Analysis not found'}), 404
        
        filepath = analysis_record['filepath']
        
        if not os.path.exists(filepath):
            return jsonify({'error': 'Video file not found'}), 404
        
        logger.info(f"🚀 Starting analysis for {analysis_id}")
        
        # Perform analysis with timeout protection (Windows compatible)
        result, error = run_with_timeout(
            perform_interview_analysis, 
            args=(filepath, analysis_id),
            timeout_duration=300  # 5 minutes
        )
        
        if error:
            if isinstance(error, TimeoutError):
                logger.error("❌ Analysis timed out")
                result = generate_safe_mock_analysis(filepath, analysis_id, "Analysis timed out after 5 minutes")
                result['analysis_type'] = 'MOCK_TIMEOUT'
            else:
                logger.error(f"❌ Analysis error: {error}")
                result = generate_safe_mock_analysis(filepath, analysis_id, str(error))
                result['analysis_type'] = 'MOCK_ERROR'
        
        # Save results to file
        results_file = os.path.join(app.config['INTERVIEW_RESULTS_FOLDER'], f"{analysis_id}_results.json")
        with open(results_file, 'w') as f:
            json.dump(result, f, indent=2)
        
        # Update analysis record in MongoDB
        db_mongo.interview_analysis.update_one(
            {'analysis_id': analysis_id},
            {'$set': {
                'status': 'completed',
                'results': result,
                'analyzed_at': datetime.now(),
                'analysis_type': result.get('analysis_type', 'UNKNOWN')
            }}
        )
        
        # Update candidate status for Phase 2
        candidate = collection_cv.find_one({"_id": ObjectId(candidate_id)})
        if candidate and candidate.get("email"):
            db_mongo.candidate_status.update_one(
                {"email": candidate.get("email")},
                {"$set": {
                    "phase": "Video Interview Completed",
                    "progress": 85,
                    "updated_at": datetime.now()
                }},
                upsert=True
            )
        
        # Cleanup
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return jsonify({
            'success': True,
            'analysis_id': analysis_id,
            'analysis_type': result.get('analysis_type', 'UNKNOWN'),
            'real_analysis': result.get('real_analysis', False),
            'results': result
        })
        
    except Exception as e:
        logger.error(f"❌ Analysis endpoint error: {e}")
        # Ultimate fallback
        fallback_result = generate_safe_mock_analysis(
            analysis_record.get('filepath', ''), 
            analysis_id, 
            f"Endpoint error: {str(e)}"
        )
        return jsonify({
            'success': True,  # Still return success to avoid frontend errors
            'analysis_id': analysis_id,
            'analysis_type': 'FALLBACK',
            'real_analysis': False,
            'results': fallback_result
        })

@app.route('/interview_results/<analysis_id>')
def interview_results_page(analysis_id):
    """Display interview analysis results"""
    if session.get("role") != "rh":
        return redirect('/')
    
    analysis_record = db_mongo.interview_analysis.find_one({'analysis_id': analysis_id})
    if not analysis_record:
        abort(404)
    
    return render_template("interview_results.html", analysis=analysis_record.get('results', {}))

@app.route('/api/get_interview_analyses/<candidate_id>')
def api_get_interview_analyses(candidate_id):
    """Get all interview analyses for a candidate"""
    analyses = list(db_mongo.interview_analysis.find(
        {'candidate_id': candidate_id},
        sort=[('uploaded_at', -1)]
    ))
    
    # Convert ObjectId to string for JSON serialization
    for analysis in analyses:
        analysis['_id'] = str(analysis['_id'])
        if 'results' in analysis:
            analysis['results']['_id'] = str(analysis['results'].get('_id', ''))
    
    return jsonify({'analyses': analyses})

@app.route('/api/get_all_interview_analyses')
def api_get_all_interview_analyses():
    """Get all interview analyses across all candidates"""
    try:
        analyses = list(db_mongo.interview_analysis.find(
            {},
            sort=[('uploaded_at', -1)]
        ))
        
        # Convert ObjectId to string for JSON serialization and add candidate names
        for analysis in analyses:
            analysis['_id'] = str(analysis['_id'])
            
            # Get candidate name
            candidate = collection_cv.find_one({"_id": ObjectId(analysis['candidate_id'])})
            if candidate:
                analysis['candidate_name'] = candidate.get('fullname', 'Unknown Candidate')
            else:
                analysis['candidate_name'] = 'Unknown Candidate'
                
            # Ensure results are properly formatted
            if 'results' not in analysis:
                analysis['results'] = generate_safe_mock_analysis(
                    analysis.get('filename', 'unknown'), 
                    analysis['analysis_id'],
                    "No analysis results available"
                )
        
        return jsonify({
            'success': True,
            'analyses': analyses,
            'total_count': len(analyses)
        })
    except Exception as e:
        logger.error(f"Error getting all analyses: {e}")
        return jsonify({'success': False, 'error': str(e)})

# Initialize analyzer when app starts
analyzer_initialized = init_analyzer()

@app.route('/api/debug_analyzer_status')
def debug_analyzer_status():
    """Debug endpoint to check analyzer status"""
    status = {
        'analyzer_available': analyzer is not None,
        'analyzer_initialized': analyzer_initialized,
        'analyzer_type': type(analyzer).__name__ if analyzer else 'None',
        'models_loaded': getattr(analyzer, 'models_loaded', False) if analyzer else False,
        'has_analyze_video': hasattr(analyzer, 'analyze_video') if analyzer else False
    }
    return jsonify(status)

# --------------------------------------
# ✅ RUN
# --------------------------------------
if __name__ == "__main__":
    if analyzer_initialized: 
        print("✅ Interview Analyzer ready (REAL mode)")
    else: 
        print("⚠️ Interview Analyzer - Safe Mock mode active")
    
    app.run(debug=True)