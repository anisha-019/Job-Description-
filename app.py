"""AI-Powered Resume and Job Description Matching (PS-HN-04)
Run:  pip install -r requirements.txt && python app.py  ->  http://127.0.0.1:5001
"""
import io, re
from datetime import date
from flask import Flask, request, jsonify, render_template
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

# ---------- Skill taxonomy: Canonical|alias|alias ----------
_RAW = """Python|python|py
Java|java
JavaScript|javascript|js|ecmascript
TypeScript|typescript
C++|c++
C#|c#|c sharp
Go|golang
Rust|rust
SQL|sql|t-sql|pl/sql
NoSQL|nosql
HTML|html|html5
CSS|css|css3
React|react|reactjs|react.js
Angular|angular|angularjs
Vue|vue|vuejs|vue.js
Node.js|node.js|nodejs|node
Flask|flask
FastAPI|fastapi
Django|django
Spring Boot|spring boot|spring
REST APIs|rest|restful|rest api|rest apis
GraphQL|graphql
PostgreSQL|postgresql|postgres
MySQL|mysql
MongoDB|mongodb|mongo
Redis|redis
Docker|docker
Kubernetes|kubernetes|k8s
AWS|aws|amazon web services
Azure|azure
GCP|gcp|google cloud
Git|git|github|gitlab
CI/CD|ci/cd|jenkins|github actions
Linux|linux|unix
Machine Learning|machine learning|ml
Deep Learning|deep learning
NLP|nlp|natural language processing
Computer Vision|computer vision|opencv
Scikit-learn|scikit-learn|sklearn|scikit learn
TensorFlow|tensorflow
PyTorch|pytorch
Pandas|pandas
NumPy|numpy
Data Analysis|data analysis|data analytics
Data Visualization|data visualization|tableau|power bi|matplotlib
Statistics|statistics|statistical analysis
Excel|excel|microsoft excel
Spark|spark|pyspark
Hadoop|hadoop
Kafka|kafka
Airflow|airflow
ETL|etl
Agile|agile|scrum|kanban
Project Management|project management
Communication|communication|communication skills
Leadership|leadership|team lead
Problem Solving|problem solving|problem-solving
Teamwork|teamwork|collaboration
Testing|testing|unit testing|pytest|junit|selenium
Cybersecurity|cybersecurity|information security
Figma|figma
UI/UX|ui/ux|ux|user experience
Android|android|kotlin
iOS|ios|swift
Microservices|microservices
Data Structures|data structures|algorithms|dsa
OOP|oop|object-oriented|object oriented
LLMs|llm|llms|large language models|generative ai
"""
SKILLS = {}
for line in _RAW.strip().splitlines():
    canon, *aliases = line.split("|")
    SKILLS[canon] = [a for a in aliases]
_PATTERNS = {c: re.compile(r"(?<![\w+#.])(?:%s)(?![\w+#])" % "|".join(re.escape(a) for a in al), re.I)
             for c, al in SKILLS.items()}

DEGREES = [  # (label, level, regex)
    ("PhD / Doctorate", 4, r"\bph\.?d\b|doctorate|doctoral"),
    ("Master's", 3, r"\bm\.?\s?tech\b|\bm\.?sc\b|\bmba\b|\bm\.?e\b\.?|\bmca\b|master"),
    ("Bachelor's", 2, r"\bb\.?\s?tech\b|\bb\.?sc\b|\bb\.?e\b\.?|\bbca\b|\bb\.?a\b\.?|bachelor|undergraduate"),
    ("Diploma", 1, r"diploma|associate degree"),
]

# Lines containing these are never used for matching (fairness: job-related signals only)
SENSITIVE = re.compile(r"\b(gender|sex|male|female|dob|date of birth|born|age\s*:|marital|married|single|"
                       r"religion|nationality|caste|race|ethnicity|father'?s name|mother'?s name|passport|"
                       r"photo|disabled|disability|pregnan)\b", re.I)
CONTACT = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+|\+?\d[\d\s().-]{8,}\d|https?://\S+|linkedin\.com\S*")


def read_pdf(stream):
    reader = PdfReader(stream)
    return "\n".join((p.extract_text() or "") for p in reader.pages)


def sanitize(text):
    def scrub(m):  # keep date ranges like "2019 - 2023"; drop only real phone numbers (10+ digits)
        return " " if len(re.sub(r"\D", "", m.group())) >= 10 or "@" in m.group() or "http" in m.group() or "linkedin" in m.group() else m.group()
    kept = [CONTACT.sub(scrub, l) for l in text.splitlines() if not SENSITIVE.search(l)]
    return "\n".join(kept)


def find_skills(text):
    return [c for c, p in _PATTERNS.items() if p.search(text)]


def find_education(text):
    t = text.lower()
    return [lbl for lbl, _, rx in DEGREES if re.search(rx, t)]


def edu_level(labels):
    return max([lvl for lbl, lvl, _ in DEGREES if lbl in labels], default=0)


def find_years(text):
    """Explicit '5+ years' claims, else sum of date ranges like 2019-2022 / 2021 - Present."""
    explicit = [int(x) for x in re.findall(r"(\d{1,2})\+?\s*(?:years|yrs)", text, re.I)]
    now = date.today().year
    spans = []
    for a, b in re.findall(r"\b((?:19|20)\d\d)\s*(?:-|–|—|to)\s*((?:19|20)\d\d|present|current|now)\b", text, re.I):
        end = now if b.lower() in ("present", "current", "now") else int(b)
        if int(a) <= end <= now + 1:
            spans.append((int(a), end))
    total = 0
    if spans:  # merge overlaps
        spans.sort()
        cur_s, cur_e = spans[0]
        for s, e in spans[1:]:
            if s <= cur_e:
                cur_e = max(cur_e, e)
            else:
                total += cur_e - cur_s
                cur_s, cur_e = s, e
        total += cur_e - cur_s
    return max(explicit + [total]) if (explicit or total) else 0


def split_jd(jd):
    """Required vs preferred skills, based on section headings / keywords."""
    required, preferred, mode = [], [], "req"
    for line in jd.splitlines():
        low = line.lower()
        if len(line) > 60:
            pass  # long lines are content, not headings
        elif re.search(r"nice to have|preferred|bonus|good to have|plus\b|desirable", low):
            mode = "pref"
        elif re.search(r"required|requirements|must have|qualifications|responsibilities|you will", low):
            mode = "req"
        (required if mode == "req" else preferred).append(line)
    req = find_skills("\n".join(required))
    pref = [s for s in find_skills("\n".join(preferred)) if s not in req]
    return req, pref


def jd_requirements(jd):
    req, pref = split_jd(jd)
    years = [int(x) for x in re.findall(r"(\d{1,2})\+?\s*(?:years|yrs)", jd, re.I)]
    return {"required": req, "preferred": pref, "years": min(years) if years else 0,
            "edu_level": edu_level(find_education(jd))}


def similarity(a, b):
    try:
        m = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit_transform([a, b])
        return float(cosine_similarity(m[0], m[1])[0][0])
    except ValueError:
        return 0.0


@app.errorhandler(Exception)
def on_error(e):
    from werkzeug.exceptions import HTTPException
    if isinstance(e, HTTPException):
        return jsonify(error=f"{e.name}: {e.description}"), e.code
    app.logger.exception("Unhandled error")
    return jsonify(error=f"Server error: {type(e).__name__}: {e}"), 500


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/parse-resume")
def parse_resume():
    f = request.files.get("file")
    if not f or not f.filename.lower().endswith(".pdf"):
        return jsonify(error="Upload a PDF file."), 400
    try:
        text = read_pdf(io.BytesIO(f.read()))
    except Exception:
        return jsonify(error="Could not read this PDF. It may be corrupted or password-protected."), 400
    if len(text.strip()) < 50:
        return jsonify(error="No text found. This looks like a scanned PDF; upload a text-based PDF."), 400
    clean = sanitize(text)
    return jsonify(text=clean, skills=find_skills(clean), education=find_education(clean),
                   years=find_years(clean))


@app.post("/api/jd-file")
def jd_file():
    f = request.files.get("file")
    if not f:
        return jsonify(error="No file."), 400
    name = f.filename.lower()
    try:
        text = read_pdf(io.BytesIO(f.read())) if name.endswith(".pdf") else f.read().decode("utf-8", "ignore")
    except Exception:
        return jsonify(error="Could not read this file."), 400
    return jsonify(text=text)


@app.post("/api/match")
def match():
    d = request.get_json(force=True)
    jd, resume_text = d.get("jd", ""), d.get("resume_text", "")
    skills = {s.strip() for s in d.get("skills", []) if s.strip()}
    edu, years = d.get("education", []), float(d.get("years") or 0)
    if len(jd.strip()) < 30:
        return jsonify(error="Enter a job description first."), 400
    req = jd_requirements(jd)
    low = {s.lower() for s in skills}
    have = lambda lst: [s for s in lst if s.lower() in low]
    miss = lambda lst: [s for s in lst if s.lower() not in low]

    # (name, weight, fraction 0-1, explanation); None fraction = not in the JD, weight redistributed
    parts = []
    if req["required"]:
        f = len(have(req["required"])) / len(req["required"])
        parts.append(("Required skills", 50, f, f"{len(have(req['required']))} of {len(req['required'])} required skills found"))
    if req["preferred"]:
        f = len(have(req["preferred"])) / len(req["preferred"])
        parts.append(("Preferred skills", 10, f, f"{len(have(req['preferred']))} of {len(req['preferred'])} preferred skills found"))
    sim = similarity(sanitize(jd), resume_text) if resume_text else 0
    parts.append(("Content similarity", 20, min(1, sim * 2.5), f"TF-IDF cosine similarity {sim:.2f} (scaled)"))
    if req["edu_level"]:
        lvl = edu_level(edu)
        parts.append(("Education", 10, min(1, lvl / req["edu_level"]), "Meets the required level" if lvl >= req["edu_level"] else "Below the level the job asks for"))
    if req["years"]:
        parts.append(("Experience", 10, min(1, years / req["years"]), f"{years:g} years vs {req['years']} requested"))

    total_w = sum(p[1] for p in parts)
    breakdown = [{"name": n, "weight": round(w / total_w * 100), "score": round(f * 100), "note": note}
                 for n, w, f, note in parts]
    score = round(sum(w * f for _, w, f, _ in parts) / total_w * 100)
    return jsonify(score=score, breakdown=breakdown,
                   matched=have(req["required"] + req["preferred"]),
                   missing_required=miss(req["required"]), missing_preferred=miss(req["preferred"]),
                   extra=sorted(s for s in skills if s.lower() not in {x.lower() for x in req["required"] + req["preferred"]}))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=True)
