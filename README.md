# Resume ↔ Job Description Matcher (PS-HN-04)

    pip install -r requirements.txt
    python app.py        # open http://127.0.0.1:5001

Flow: upload PDF → review/correct extracted skills, education, experience → paste JD → match.

Score (weights re-normalise to whatever the JD actually asks for):
- Required skills 50 · Preferred skills 10 · TF-IDF similarity 20 · Education 10 · Experience 10

Fairness: lines mentioning gender, age/DOB, religion, nationality, marital status etc. and contact details are stripped before any matching. Only skills, education and experience feed the score.

Extend: add rows to `_RAW` in app.py to teach it more skills.
