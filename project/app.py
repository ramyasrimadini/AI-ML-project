import os 
import tempfile
from flask import Flask, request, render_template, send_file, redirect, url_for, flash
import pandas as pd
import re, fitz
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from textblob import TextBlob

app = Flask(__name__)
app.secret_key = "supersecretkey"

# ----------------------------
# Helper functions
# ----------------------------
def extract_pdf_text(file_bytes):
    """Extract text from uploaded PDF (PyMuPDF)."""
    text = ""
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        for page in doc:
            text += page.get_text("text") + "\n"
    return text

def split_by_pattern(text):
    """Split content into answers/questions using Q1., Question 1:, etc."""
    parts = re.split(r'(?:Q\s*\d+\.|Question\s*\d+:)', text, flags=re.IGNORECASE)
    return [p.strip() for p in parts if len(p.strip()) > 0]

def normalize(text):
    return str(text).strip().lower() if pd.notna(text) else ""

def grammar_score(text):
    """Simple TextBlob-based 'grammar' score (fast, no Java)."""
    blob = TextBlob(text)
    words = blob.words
    errors = sum(1 for w in words if not w.isalpha())
    return max(0.0, 1.0 - errors / max(len(words), 1))

def completeness_score(text):
    """Completeness heuristic based on word count."""
    words = len(text.split())
    if words >= 50:
        return 1.0
    elif words >= 25:
        return 0.75
    elif words >= 10:
        return 0.5
    else:
        return 0.2

def keyword_match_details(student_text, keywords_str):
    """Return matched and missing keywords (lists) and keyword score."""
    if not keywords_str or str(keywords_str).strip() == "":
        return [], [], 0.0
    kws = [k.strip() for k in re.split(r'[;,]', keywords_str) if k.strip()]
    student_l = student_text.lower()
    matched = []
    missing = []
    for k in kws:
        kl = k.lower()
        if kl in student_l or fuzz.partial_ratio(kl, student_l) >= 80:
            matched.append(k)
        else:
            missing.append(k)
    score = len(matched) / len(kws) if kws else 0.0
    return matched, missing, round(score, 3)

# ----------------------------
# Routes
# ----------------------------
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/evaluate", methods=["POST"])
def evaluate():
    dataset_file = request.files.get("dataset")
    question_file = request.files.get("question_paper")
    student_file = request.files.get("student_script")

    if not student_file:
        flash("Please upload at least a student answer script.")
        return redirect(url_for("index"))

    # Read student answers (PDF or text)
    if student_file.filename.lower().endswith(".pdf"):
        student_text = extract_pdf_text(student_file.read())
    else:
        student_text = student_file.read().decode("utf-8", errors="ignore")

    answers = split_by_pattern(student_text)
    if not answers:
        flash("No answers found! Make sure answers are prefixed with Q1., Q2., etc.")
        return redirect(url_for("index"))

    # PHASE 1: Quick evaluation (preliminary scores)
    quick_results = []
    for i, ans in enumerate(answers):
        gs = grammar_score(ans)
        cs = completeness_score(ans)
        prelim = round((0.7 * gs) + (0.3 * cs), 3)
        quick_results.append({
            "Question": f"Q{i+1}",
            "Student_Answer": ans,
            "Grammar_Score": round(gs, 3),
            "Completeness_Score": round(cs, 3),
            "Preliminary_Final_Score": prelim
        })

    # If dataset or question paper not uploaded, show quick results
    if not dataset_file or not question_file:
        quick_df = pd.DataFrame(quick_results)
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
        quick_df.to_csv(tmp.name, index=False)
        tmp.close()
        return render_template(
            "results.html",
            tables=[quick_df.to_html(classes='table table-striped table-bordered', index=False, escape=False)],
            download_path=tmp.name,
            phase="quick"
        )

    # PHASE 2: Full Evaluation (dataset + question paper provided)
    # Load dataset (xlsx or csv)
    try:
        if dataset_file.filename.lower().endswith(".xlsx"):
            df = pd.read_excel(dataset_file)
        else:
            df = pd.read_csv(dataset_file)
    except Exception as e:
        flash(f"Could not read dataset: {e}")
        return redirect(url_for("index"))

    df.columns = [c.strip().lower() for c in df.columns]
    required = {'question_text', 'model_answer', 'keywords_list'}
    if not required.issubset(set(df.columns)):
        flash(f"Dataset must contain columns: {required}. Found: {list(df.columns)}")
        return redirect(url_for("index"))
    df = df.fillna("")

    # Read question paper
    if question_file.filename.lower().endswith(".pdf"):
        question_text = extract_pdf_text(question_file.read())
    else:
        question_text = question_file.read().decode("utf-8", errors="ignore")
    question_list = split_by_pattern(question_text)

    # Limit dataset to number of questions in question paper (or answers)
    limit = len(question_list) if len(question_list) > 0 else len(answers)
    df = df.head(limit)

    # Prepare TF-IDF corpus (model answers + student answers)
    corpus = df['model_answer'].astype(str).tolist() + answers
    vectorizer = TfidfVectorizer(ngram_range=(1,2), stop_words='english', max_features=5000)
    tfidf = vectorizer.fit_transform(corpus)
    tfidf_model = tfidf[:len(df)]
    tfidf_student = tfidf[len(df):]

    def semantic_similarity(i):
        if i >= len(answers): return 0.0
        return float(cosine_similarity(tfidf_model[i], tfidf_student[i])[0,0])

    # Build results with keyword details
    results = []
    for i, row in df.iterrows():
        if i >= len(answers): break
        student_ans = answers[i]
        ks_matched, ks_missing, ks = keyword_match_details(student_ans, row.get('keywords_list', ""))
        ss = semantic_similarity(i)
        gs = grammar_score(student_ans)
        final = round((0.5 * ss) + (0.3 * ks) + (0.2 * gs), 3)
        label = "Correct" if final >= 0.75 else "Partial" if final >= 0.45 else "Incorrect"

        results.append({
            "Question": question_list[i] if i < len(question_list) else f"Q{i+1}",
            "Model_Answer": row['model_answer'],
            "Student_Answer": student_ans,
            "Matched_Keywords": ks_matched,
            "Missing_Keywords": ks_missing,
            "Keyword_Score": ks,
            "Semantic_Score": round(ss, 3),
            "Grammar_Score": round(gs, 3),
            "Final_Score": final,
            "Predicted_Label": label
        })

    # Save summary CSV
    result_df = pd.DataFrame(results)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
    result_df.to_csv(tmp.name, index=False)
    tmp.close()

    # Save detailed feedback to a temporary pickle file (so /feedback can load it)
    feedback_path = tempfile.NamedTemporaryFile(delete=False, suffix=".pkl").name
    pd.DataFrame(results).to_pickle(feedback_path)

    return render_template(
        "results.html",
        tables=[result_df.to_html(classes='table table-striped table-bordered', index=False, escape=False)],
        download_path=tmp.name,
        phase="full",
        evaluated=len(df),
        feedback_path=feedback_path
    )

@app.route("/feedback")
def feedback():
    feedback_path = request.args.get("path")
    if not feedback_path or not os.path.exists(feedback_path):
        flash("No feedback data found.")
        return redirect(url_for("index"))

    df = pd.read_pickle(feedback_path)
    feedback_data = df.to_dict(orient="records")
    return render_template("feedback.html", feedback=feedback_data)

@app.route("/download")
def download_file():
    path = request.args.get('path')
    if not path or not os.path.exists(path):
        flash("File not found.")
        return redirect(url_for("index"))
    return send_file(path, as_attachment=True, download_name="evaluation_results.csv")

if __name__ == "__main__":
    app.run(debug=True)
