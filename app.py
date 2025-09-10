import streamlit as st
import pickle
import nltk
from sklearn.metrics.pairwise import cosine_similarity
from googleapiclient.discovery import build
import os
from dotenv import load_dotenv
import matplotlib.pyplot as plt
from collections import Counter
from io import BytesIO
import sqlite3
import time
import pandas as pd
from fpdf import FPDF
import tempfile
from docx import Document  # For handling .docx files
import PyPDF2  # For handling .pdf files
from sentence_transformers import SentenceTransformer, util  # For semantic similarity
import numpy as np

# Load environment variables
load_dotenv(override=True)
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GOOGLE_CSE_ID = os.getenv("GOOGLE_CSE_ID")

# Configure Streamlit Page
st.set_page_config(
    page_title="PlagiShield - Plagiarism Checker",
    page_icon="🛡️",
    layout="wide"
)

# Download necessary NLTK data
nltk.download('stopwords')
nltk.download('punkt')

# Load models
MODELS_FOLDER = "models"
try:
    vectorizer = pickle.load(open(f"{MODELS_FOLDER}/vectorizer.pkl", "rb"))
    tfidf_matrix = pickle.load(open(f"{MODELS_FOLDER}/tfidf_model.pkl", "rb"))
except FileNotFoundError:
    st.error("Model files not found! Please ensure 'vectorizer.pkl' and 'tfidf_model.pkl' are in the 'models' folder.")
    st.stop()

# Load SentenceTransformer model for semantic similarity
try:
    semantic_model = SentenceTransformer('all-MiniLM-L6-v2')
except Exception as e:
    st.error(f"Failed to load semantic model: {e}")
    semantic_model = None

# Initialize SQLite database for history
conn = sqlite3.connect("plagiarism_history.db", check_same_thread=False)
cursor = conn.cursor()
cursor.execute("""
    CREATE TABLE IF NOT EXISTS history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        input_text TEXT,
        similarity_score FLOAT,
        timestamp TEXT,
        result_type TEXT
    )
""")
conn.commit()

# Preprocessing function (retains more context for semantic analysis)
def preprocess_input_text(text):
    sentences = nltk.sent_tokenize(text)  # Keep sentences intact
    stop_words = set(nltk.corpus.stopwords.words("english"))
    tokens = nltk.word_tokenize(text.lower())
    processed_tokens = [word for word in tokens if word.isalnum()]  # Keep all alphanumeric words
    processed_text = " ".join(processed_tokens)
    return processed_text, tokens, sentences

# Local plagiarism check function with semantic similarity
def check_plagiarism_local(input_text):
    input_text_processed, tokens, sentences = preprocess_input_text(input_text)
    input_tfidf = vectorizer.transform([input_text_processed])
    similarities = cosine_similarity(input_tfidf, tfidf_matrix)
    max_tfidf_similarity = max(similarities[0]) * 100

    # Add semantic similarity check (assuming original texts are available)
    max_semantic_similarity = 0.0
    if semantic_model and hasattr(tfidf_matrix, 'original_texts'):  # Requires original texts to be stored
        input_embedding = semantic_model.encode(input_text, convert_to_tensor=True)
        stored_embeddings = semantic_model.encode(tfidf_matrix.original_texts, convert_to_tensor=True)
        semantic_similarities = util.pytorch_cos_sim(input_embedding, stored_embeddings)
        max_semantic_similarity = semantic_similarities.max().item() * 100

    final_similarity = max(max_tfidf_similarity, max_semantic_similarity)
    print(f"Local TF-IDF similarity: {max_tfidf_similarity:.2f}%, Semantic similarity: {max_semantic_similarity:.2f}%")
    return final_similarity, tokens

# Updated web plagiarism check function (single query)
def check_plagiarism_web(input_text):
    try:
        service = build("customsearch", "v1", developerKey=GOOGLE_API_KEY)
        processed_text, _, sentences = preprocess_input_text(input_text)
        
        # Use the entire input text (or truncate to 500 chars) as a single query
        query = input_text[:500] if len(input_text) > 500 else input_text
        print(f"Web search query: {query}")
        res = service.cse().list(q=query, cx=GOOGLE_CSE_ID, num=10).execute()
        
        sentence_matches = {}
        snippets = []
        urls = []
        
        if "items" in res:
            snippets = [item["snippet"] for item in res["items"] if "snippet" in item]
            urls = [item["link"] for item in res["items"] if "link" in item]
            print(f"Snippets: {snippets}")
            
            if snippets and semantic_model:
                input_embeddings = semantic_model.encode(sentences, convert_to_tensor=True)
                snippet_embeddings = semantic_model.encode(snippets, convert_to_tensor=True)
                
                for i, sentence in enumerate(sentences):
                    sim_scores = util.pytorch_cos_sim(input_embeddings[i], snippet_embeddings)
                    max_sim = sim_scores.max().item() * 100
                    
                    if max_sim > 70:  # Strong similarity
                        best_match_idx = sim_scores.argmax().item()
                        match_type = "Paraphrased" if max_sim < 90 else "Exact"
                        sentence_matches[sentence] = (urls[best_match_idx], max_sim, match_type)
                    elif max_sim > 50:  # Possible paraphrasing
                        best_match_idx = sim_scores.argmax().item()
                        sentence_matches[sentence] = (urls[best_match_idx], max_sim, "Possible Paraphrase")
                    print(f"Sentence: '{sentence}' - Max similarity: {max_sim:.2f}%")
        else:
            print("No web results found.")
        
        # Overall TF-IDF similarity
        processed_snippets = [preprocess_input_text(snippet)[0] for snippet in snippets] if snippets else []
        all_texts = [processed_text] + processed_snippets
        tfidf_vectors = vectorizer.transform(all_texts)
        input_vector = tfidf_vectors[0]
        snippet_vectors = tfidf_vectors[1:]
        similarities = cosine_similarity(input_vector, snippet_vectors)
        max_similarity = max(similarities[0]) * 100 if similarities.size > 0 else 0.0
        matching_sources = [urls[idx] for idx, sim in enumerate(similarities[0]) if sim >= 0.5 and idx < len(urls)]
        
        return max_similarity, matching_sources, sentence_matches
    
    except Exception as e:
        st.error(f"Error during web plagiarism check: {e}")
        return 0.0, [], {}

# Combined plagiarism check function
def check_plagiarism(input_text):
    local_score, tokens = check_plagiarism_local(input_text)
    web_score, matching_sources, sentence_matches = check_plagiarism_web(input_text)
    final_score = max(local_score, web_score)
    
    # Determine result type based on sentence matches
    has_paraphrase = any(match[2] in ["Paraphrased", "Possible Paraphrase"] for match in sentence_matches.values())
    result_type = "Paraphrased Content" if has_paraphrase else ("Plagiarized Content" if sentence_matches else "Original Content")
    
    print(f"Final score: {final_score:.2f}%, Result type: {result_type}")
    return final_score, tokens, matching_sources, sentence_matches

# Function to calculate word statistics
def calculate_word_stats(text):
    tokens = nltk.word_tokenize(text)
    word_count = len(tokens)
    unique_words = len(set(tokens))
    sentence_count = len(nltk.sent_tokenize(text))
    return word_count, unique_words, sentence_count

# Function to save check to history
def save_to_history(input_text, similarity_score, result_type):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute(
        "INSERT INTO history (input_text, similarity_score, timestamp, result_type) VALUES (?, ?, ?, ?)",
        (input_text[:500], similarity_score, timestamp, result_type)
    )
    conn.commit()

# Function to generate a bar graph of common words
def plot_common_words(tokens, title="Common Words"):
    word_counts = Counter(tokens)
    common_words = word_counts.most_common(10)
    if not common_words:
        st.warning("No common words found to plot.")
        return None
    
    words, counts = zip(*common_words)
    plt.figure(figsize=(10, 5))
    plt.bar(words, counts, color='#1E88E5')
    plt.title(title)
    plt.xlabel("Words")
    plt.ylabel("Frequency")
    plt.xticks(rotation=45)
    buf = BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight")
    plt.close()
    buf.seek(0)
    return buf

# Simple AI-based rewriting suggestion
def suggest_rewrite(text):
    tokens = nltk.word_tokenize(text)
    stop_words = set(nltk.corpus.stopwords.words("english"))
    synonyms = {
        "good": "excellent", "bad": "poor", "help": "assist", "make": "create",
        "big": "large", "small": "tiny", "say": "state", "think": "consider"
    }
    rewritten_tokens = [synonyms.get(token, token) if token not in stop_words else token for token in tokens]
    return " ".join(rewritten_tokens)

# Enhanced PDF report generation with paraphrasing info
def generate_pdf_report(input_text, similarity_score, result_type, common_words_graph, word_stats, sources, sentence_matches):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    
    def clean_text(text):
        return text.encode('latin-1', 'replace').decode('latin-1').replace('\uf0b7', '.')
    
    input_text_cleaned = clean_text(input_text)
    sources_cleaned = [clean_text(source) if source else "" for source in sources]
    
    pdf.cell(200, 10, txt="PlagiShield Plagiarism Check Report", ln=True, align='C')
    pdf.ln(10)
    
    pdf.cell(200, 10, txt=f"Similarity Score: {similarity_score:.2f}%", ln=True)
    pdf.cell(200, 10, txt=f"Result: {result_type}", ln=True)
    pdf.ln(10)
    
    pdf.cell(200, 10, txt="Input Text:", ln=True)
    pdf.multi_cell(0, 10, input_text_cleaned[:500] + ("..." if len(input_text_cleaned) > 500 else ""))
    pdf.ln(10)
    
    pdf.cell(200, 10, txt="Word Statistics:", ln=True)
    pdf.cell(200, 10, txt=f"Total Words: {word_stats[0]}", ln=True)
    pdf.cell(200, 10, txt=f"Unique Words: {word_stats[1]}", ln=True)
    pdf.cell(200, 10, txt=f"Sentences: {word_stats[2]}", ln=True)
    pdf.ln(10)
    
    if sentence_matches:
        pdf.cell(200, 10, txt="Sentence-Level Matches:", ln=True)
        for sentence, (url, sim, match_type) in sentence_matches.items():
            pdf.multi_cell(0, 10, f"- '{clean_text(sentence)}' matches {url} ({sim:.2f}% similarity, {match_type})")
    else:
        pdf.cell(200, 10, txt="No specific sentence-level matches found.", ln=True)
    pdf.ln(10)
    
    if similarity_score > 50:
        pdf.cell(200, 10, txt="Rewrite Suggestion:", ln=True)
        suggestion = suggest_rewrite(input_text_cleaned[:500])
        pdf.multi_cell(0, 10, suggestion)
    pdf.ln(10)
    
    if common_words_graph:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp_file:
            common_words_graph.seek(0)
            tmp_file.write(common_words_graph.read())
            tmp_file_path = tmp_file.name
        pdf.image(tmp_file_path, x=10, w=190)
        os.unlink(tmp_file_path)
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        pdf.output(tmp_file.name, 'F')
        tmp_file_path = tmp_file.name
    
    pdf_file = BytesIO()
    with open(tmp_file_path, 'rb') as f:
        pdf_file.write(f.read())
    pdf_file.seek(0)
    os.unlink(tmp_file_path)
    return pdf_file

# Updated CSS with Animate.css and fadeInDown for all text
st.markdown("""
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/animate.css/4.1.1/animate.css" />
    <style>
    .main .block-container {
        max-width: 1200px !important;
        padding: 1rem 2rem !important;
        margin: 0 auto !important;
    }
    .main {
        display: flex;
        justify-content: center;
        align-items: center;
        width: 100%;
    }
    .navbar {
        background: linear-gradient(to right, #1E88E5, #42A5F5);
        padding: 1rem 2rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        position: sticky;
        top: 0;
        z-index: 1000;
        width: 100%;
        max-width: 1200px;
    }
    .navbar a {
        color: white;
        text-decoration: none;
        margin: 0 1rem;
        font-size: 1rem;
        transition: all 0.3s ease;
        animation: fadeInDown 1s ease;
    }
    .navbar a:hover {
        opacity: 0.8;
    }
    .logo {
        font-size: 1.5rem;
        font-weight: 700;
        animation: fadeInDown 1s ease;
    }
    .section {
        padding: 2rem 0;
        margin-bottom: 1rem;
        width: 100%;
        max-width: 1200px;
        margin-left: auto;
        margin-right: auto;
    }
    h1 {
        color: #1E88E5;
        font-size: 2.5rem;
        margin-bottom: 1rem;
        text-align: center;
        animation: fadeInDown 1s ease;
    }
    h2 {
        color: #1E88E5;
        font-size: 1.8rem;
        margin-bottom: 1rem;
        animation: fadeInDown 1s ease;
    }
    .description {
        font-size: 1.1rem;
        color: #666;
        margin-bottom: 1.5rem;
        text-align: center;
        animation: fadeInDown 1s ease;
    }
    .text-area {
        width: 100%;
        max-width: 800px;
        padding: 1rem;
        border-radius: 8px;
        border: 2px solid #1E88E5;
        font-size: 1rem;
        margin: 0 auto;
        display: block;
    }
    .file-upload {
        margin: 1rem 0;
        text-align: center;
    }
    .check-plagiarism-container {
        display: flex;
        flex-direction: column;
        gap: 1rem;
        margin-bottom: 1rem;
    }
    .check-plagiarism-card {
        background-color: #2D3748;
        border-radius: 10px;
        padding: 1.5rem;
        text-align: center;
        transition: all 0.3s ease;
        border: 1px solid #4A5568;
    }
    .check-plagiarism-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 5px 15px rgba(0, 0, 0, 0.3);
        border-color: #1E88E5;
    }
    .check-plagiarism-card h3 {
        color: white;
        font-size: 1.2rem;
        margin-bottom: 0.5rem;
        animation: fadeInDown 1s ease;
    }
    .check-plagiarism-card p {
        color: #A0AEC0;
        font-size: 0.9rem;
        margin-bottom: 1rem;
        animation: fadeInDown 1s ease;
    }
    .check-plagiarism-card .icon {
        background-color: #4A5568;
        border-radius: 50%;
        width: 40px;
        height: 40px;
        display: flex;
        align-items: center;
        justify-content: center;
        margin: 0 auto 1rem auto;
    }
    .button-below {
        display: flex;
        justify-content: center;
        margin-top: 15px;
    }
    .button-container {
        display: flex;
        justify-content: center;
        margin: 1rem 0;
    }
    .result-container {
        display: flex;
        justify-content: center;
        align-items: center;
        margin: 1rem auto;
        width: 100%;
        max-width: 1200px;
    }
    .result-box {
        padding: 0.5rem 3rem;
        font-size: 1.2rem;
        border-radius: 8px;
        width: 800px;
        height: 40px;
        font-weight: 500;
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.1);
        transition: all 0.3s ease;
        white-space: nowrap;
    }
    .result-box:hover {
        transform: translateY(-3px);
        box-shadow: 0 6px 15px rgba(0, 0, 0, 0.2);
    }
    .success {
        background-color: #C8E6C9;
        color: #2E7D32;
        border: 2px solid #2E7D32;
    }
    .error {
        background-color: #FFCDD2;
        color: #C62828;
        border: 2px solid #C62828;
    }
    .result-text {
        margin-right: 1rem;
        animation: fadeInDown 1s ease;
    }
    .result-status {
        font-weight: 600;
        animation: fadeInDown 1s ease;
    }
    .status-plagiarized {
        color: #C62828;
    }
    .status-original {
        color: #2E7D32;
    }
    .graph-container {
        display: flex;
        justify-content: center;
        margin: 2rem 0;
    }
    .dark-section {
        background-color: #1A1F2B;
        border-radius: 15px;
        padding: 2rem;
        margin-bottom: 1rem;
        color: white;
        width: 100%;
        max-width: 1200px;
        margin-left: auto;
        margin-right: auto;
    }
    .dark-section h2 {
        color: white;
        font-size: 2rem;
        margin-bottom: 0.5rem;
        animation: fadeInDown 1s ease;
    }
    .dark-section .description {
        color: #A0AEC0;
        font-size: 1rem;
        margin-bottom: 2rem;
        animation: fadeInDown 1s ease;
    }
    .how-it-works-container {
        display: flex;
        justify-content: space-between;
        gap: 1rem;
    }
    .how-it-works-card {
        background-color: #2D3748;
        border-radius: 10px;
        padding: 1.5rem;
        flex: 1;
        text-align: left;
        transition: all 0.3s ease;
        border: 1px solid #4A5568;
    }
    .how-it-works-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 5px 15px rgba(0, 0, 0, 0.3);
        border-color: #1E88E5;
    }
    .how-it-works-card h3 {
        color: white;
        font-size: 1.2rem;
        margin-bottom: 0.5rem;
        animation: fadeInDown 1s ease;
    }
    .how-it-works-card p {
        color: #A0AEC0;
        font-size: 0.9rem;
        animation: fadeInDown 1s ease;
    }
    .how-it-works-card .icon {
        background-color: #4A5568;
        border-radius: 50%;
        width: 40px;
        height: 40px;
        display: flex;
        align-items: center;
        justify-content: center;
        margin-bottom: 1rem;
    }
    .faq-container {
        display: flex;
        flex-direction: column;
        gap: 1rem;
    }
    .faq-card {
        background-color: #2D3748;
        border-radius: 10px;
        padding: 1.5rem;
        transition: all 0.3s ease;
        border: 1px solid #4A5568;
    }
    .faq-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 5px 15px rgba(0, 0, 0, 0.3);
        border-color: #1E88E5;
    }
    .faq-card h3 {
        color: white;
        font-size: 1.2rem;
        margin-bottom: 0.5rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
        animation: fadeInDown 1s ease;
    }
    .faq-card h3::before {
        content: "❓";
        font-size: 1.2rem;
    }
    .faq-card p {
        color: #A0AEC0;
        font-size: 0.9rem;
        line-height: 1.5;
        animation: fadeInDown 1s ease;
    }
    .contact-form input, .contact-form textarea {
        width: 100%;
        background-color: #2D3748;
        border: none;
        border-radius: 8px;
        padding: 1rem;
        margin-bottom: 1rem;
        color: white;
        font-size: 1rem;
    }
    .contact-form textarea {
        height: 150px;
        resize: none;
    }
    .contact-form button {
        background-color: #1E88E5;
        color: white;
        border: none;
        padding: 0.75rem 1.5rem;
        border-radius: 8px;
        cursor: pointer;
        font-size: 1rem;
        animation: fadeInDown 1s ease;
    }
    .contact-form button:hover {
        background-color: #42A5F5;
    }
    .footer {
        background-color: #1E88E5;
        color: white;
        text-align: center;
        padding: 1rem;
        margin-top: 2rem;
        width: 100%;
        max-width: 1200px;
        margin-left: auto;
        margin-right: auto;
        animation: fadeInDown 1s ease;
    }
    /* Add animation to Streamlit-specific elements */
    .stButton > button {
        animation: fadeInDown 1s ease;
    }
    .stMarkdown p, .stMarkdown li {
        animation: fadeInDown 1s ease;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state for navigation
if 'page' not in st.session_state:
    st.session_state.page = "home"

# Navbar with navigation
st.markdown("""
    <div class="navbar">
        <div class="logo">PlagiShield</div>
        <div>
            <a href="#home" onclick="window.location.reload()">Home</a>
            <a href="#check">Check Plagiarism</a>
            <a href="#how-it-works">How It Works</a>
            <a href="#tips">Tips</a>
            <a href="#faq">FAQ</a>
            <a href="#history">History</a>
            <a href="#contact">Contact</a>
        </div>
    </div>
""", unsafe_allow_html=True)

# Page Navigation Logic
if st.session_state.page == "home":
    st.markdown('<div class="section" id="home">', unsafe_allow_html=True)
    st.markdown("<h1>PlagiShield - Plagiarism Checker</h1>", unsafe_allow_html=True)
    st.markdown("<p class='description'>Ensure the originality of your work with our advanced plagiarism detection tool.</p>", unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section" id="check">', unsafe_allow_html=True)
    st.markdown("<h2>Check Plagiarism</h2>", unsafe_allow_html=True)
    st.markdown("<p class='description'>Choose a method to check for plagiarism.</p>", unsafe_allow_html=True)

    st.markdown('<div class="check-plagiarism-container">', unsafe_allow_html=True)
    st.markdown("""
        <div class="check-plagiarism-card">
            <div class="icon">📝</div>
            <h3>Check via Text</h3>
            <p>Enter your text to check for plagiarism.</p>
        </div>
    """, unsafe_allow_html=True)
    st.markdown('<div class="button-below">', unsafe_allow_html=True)
    if st.button("Text Check", key="text-check"):
        st.session_state.page = "text_plagiarism"
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("""
        <div class="check-plagiarism-card">
            <div class="icon">📂</div>
            <h3>Check via File</h3>
            <p>Upload a .txt, .docx, or .pdf file to check for plagiarism.</p>
        </div>
    """, unsafe_allow_html=True)
    st.markdown('<div class="button-below">', unsafe_allow_html=True)
    if st.button("File Check", key="file-check"):
        st.session_state.page = "file_plagiarism"
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section" id="about">', unsafe_allow_html=True)
    st.markdown("<h2>About Us</h2>", unsafe_allow_html=True)
    st.markdown("""
        PlagiShield is a cutting-edge plagiarism detection system designed to ensure originality and academic integrity. Leveraging machine learning and semantic analysis, it accurately detects similarities, including paraphrased content, while minimizing false positives. Unlike traditional tools, PlagiShield offers both offline and online checks with a focus on data privacy and security.

With an intuitive interface, detailed similarity reports, and actionable suggestions, PlagiShield empowers students, educators, and professionals to maintain authenticity in their work. Committed to innovation, we aim to make content verification efficient, reliable, and insightful.
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="dark-section" id="how-it-works">', unsafe_allow_html=True)
    st.markdown("<h2>How It Works</h2>", unsafe_allow_html=True)
    st.markdown("<p class='description'>Transform your text into originality insights in just a few simple steps.</p>", unsafe_allow_html=True)
    st.markdown("""
        <div class="how-it-works-container">
            <div class="how-it-works-card">
                <div class="icon">📝</div>
                <h3>Enter Your Text</h3>
                <p>Input your text directly into our checker to begin the process.</p>
            </div>
            <div class="how-it-works-card">
                <div class="icon">🔍</div>
                <h3>Analyze</h3>
                <p>Our advanced models compare your text against local and web sources.</p>
            </div>
            <div class="how-it-works-card">
                <div class="icon">📊</div>
                <h3>Get Results</h3>
                <p>Receive a detailed similarity report with source breakdowns.</p>
            </div>
            <div class="how-it-works-card">
                <div class="icon">✅</div>
                <h3>Ensure Originality</h3>
                <p>Use insights and suggestions to enhance your content's authenticity.</p>
            </div>
        </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="dark-section" id="tips">', unsafe_allow_html=True)
    st.markdown("<h2>Plagiarism Prevention Tips</h2>", unsafe_allow_html=True)
    st.markdown("<p class='description'>Learn how to avoid plagiarism with these helpful tips.</p>", unsafe_allow_html=True)
    st.markdown("""
        <div class="faq-container">
            <div class="faq-card">
                <h3>Cite Your Sources</h3>
                <p>Always give credit to the original author by citing your sources properly using formats like APA or MLA.</p>
            </div>
            <div class="faq-card">
                <h3>Paraphrase Effectively</h3>
                <p>Rewrite ideas in your own words and avoid copying exact phrases without quotation marks.</p>
            </div>
            <div class="faq-card">
                <h3>Use Plagiarism Checkers</h3>
                <p>Regularly check your work with tools like PlagiShield to ensure originality before submission.</p>
            </div>
        </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="dark-section" id="faq">', unsafe_allow_html=True)
    st.markdown("<h2>Frequently Asked Questions</h2>", unsafe_allow_html=True)
    st.markdown("<p class='description'>Find answers to common questions about our plagiarism detection tool.</p>", unsafe_allow_html=True)
    st.markdown("""
        <div class="faq-container">
            <div class="faq-card">
                <h3>What types of text can I check?</h3>
                <p>You can check essays, articles, reports, research papers, and more. PlagiShield supports both short and long-form content.</p>
            </div>
            <div class="faq-card">
                <h3>How is my data processed?</h3>
                <p>Your data is processed locally for offline checks and securely queried via Google API for web checks, prioritizing privacy.</p>
            </div>
            <div class="faq-card">
                <h3>Is my data secure?</h3>
                <p>Yes, offline checks keep your data on-device, and web checks use secure APIs without storing your text externally.</p>
            </div>
        </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="dark-section" id="history">', unsafe_allow_html=True)
    st.markdown("<h2>Check History</h2>", unsafe_allow_html=True)
    cursor.execute("SELECT * FROM history ORDER BY timestamp DESC")
    history = cursor.fetchall()
    if history:
        history_df = pd.DataFrame(history, columns=["ID", "Input Text", "Similarity Score", "Timestamp", "Result"])
        st.dataframe(history_df)
    else:
        st.info("No history available. Perform a plagiarism check to see your history here.")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="dark-section" id="contact">', unsafe_allow_html=True)
    st.markdown("<h2>Contact Us</h2>", unsafe_allow_html=True)
    st.markdown("<p class='description'>Have questions? We're here to help. Send us a message and we'll respond as soon as possible.</p>", unsafe_allow_html=True)
    st.markdown("""
        <div class="contact-form">
            <input type="email" placeholder="your@email.com" />
            <textarea placeholder="Type your message here..."></textarea>
            <button>Send Message</button>
        </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="footer">© 2025 PlagiShield. All rights reserved.</div>', unsafe_allow_html=True)

elif st.session_state.page == "text_plagiarism":
    st.markdown('<div class="section">', unsafe_allow_html=True)
    st.markdown("<h1>Check Plagiarism via Text</h1>", unsafe_allow_html=True)
    st.markdown("<p class='description'>Enter your text below to check for plagiarism.</p>", unsafe_allow_html=True)

    text = st.text_area("Enter your text to check for plagiarism", height=150, key="text_input")

    st.markdown('<div class="button-container">', unsafe_allow_html=True)
    if st.button("Check Plagiarism"):
        if text:
            with st.spinner("Checking for plagiarism..."):
                word_count, unique_words, sentence_count = calculate_word_stats(text)
                st.markdown(f"**Word Statistics:** Total Words: {word_count} | Unique Words: {unique_words} | Sentences: {sentence_count}")

                plagiarism_score, tokens, sources, sentence_matches = check_plagiarism(text)
                result_type = "Paraphrased Content" if any(match[2] in ["Paraphrased", "Possible Paraphrase"] for match in sentence_matches.values()) else ("Plagiarized Content" if sentence_matches else "Original Content")

                save_to_history(text, plagiarism_score, result_type)

                st.markdown('<div class="result-container">', unsafe_allow_html=True)
                if result_type == "Paraphrased Content":
                    st.markdown(
                        f'<div class="result-box error">'
                        f'<span class="result-text">⚠️ Paraphrased Content Detected: {plagiarism_score:.2f}%</span>'
                        f'<span class="result-status status-plagiarized">Paraphrased Content</span>'
                        f'</div>',
                        unsafe_allow_html=True
                    )
                elif result_type == "Plagiarized Content":
                    st.markdown(
                        f'<div class="result-box error">'
                        f'<span class="result-text">❌ Plagiarism Detected: {plagiarism_score:.2f}%</span>'
                        f'<span class="result-status status-plagiarized">Plagiarized Content</span>'
                        f'</div>',
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        f'<div class="result-box success">'
                        f'<span class="result-text">✅ Original Content: {plagiarism_score:.2f}% Similarity</span>'
                        f'<span class="result-status status-original">Original Content</span>'
                        f'</div>',
                        unsafe_allow_html=True
                    )
                
                if sentence_matches:
                    st.markdown("**Sentence-Level Matches:**")
                    for sentence, (url, sim, match_type) in sentence_matches.items():
                        st.markdown(f"- '{sentence}' matches [{url}]({url}) ({sim:.2f}% similarity, {match_type})")
                else:
                    st.markdown("**Matching Sources:** No specific sentence-level matches found.")
                st.markdown('</div>', unsafe_allow_html=True)

                graph = plot_common_words(tokens, "Common Words in Your Text")
                if graph:
                    st.markdown('<div class="graph-container">', unsafe_allow_html=True)
                    st.image(graph, use_container_width=True)
                    st.markdown('</div>', unsafe_allow_html=True)

                word_stats = (word_count, unique_words, sentence_count)
                pdf_file = generate_pdf_report(text, plagiarism_score, result_type, graph, word_stats, sources, sentence_matches)
                st.download_button(
                    label="Download Enhanced Report as PDF",
                    data=pdf_file,
                    file_name="plagiarism_report_enhanced.pdf",
                    mime="application/pdf"
                )
        else:
            st.warning("⚠️ Please enter some text to analyze.")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="button-container">', unsafe_allow_html=True)
    if st.button("Back to Home"):
        st.session_state.page = "home"
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

elif st.session_state.page == "file_plagiarism":
    st.markdown('<div class="section">', unsafe_allow_html=True)
    st.markdown("<h1>Check Plagiarism via File</h1>", unsafe_allow_html=True)
    st.markdown("<p class='description'>Upload a .txt, .docx, or .pdf file below to check for plagiarism.</p>", unsafe_allow_html=True)

    uploaded_file = st.file_uploader("Upload a file to check for plagiarism", type=["txt", "docx", "pdf"], key="file_input")
    text = ""
    if uploaded_file is not None:
        try:
            file_extension = uploaded_file.name.split('.')[-1].lower()
            if file_extension == "txt":
                text = uploaded_file.read().decode("utf-8")
            elif file_extension == "docx":
                doc = Document(uploaded_file)
                text = "\n".join([para.text for para in doc.paragraphs if para.text.strip()])
            elif file_extension == "pdf":
                pdf_reader = PyPDF2.PdfReader(uploaded_file)
                text = ""
                for page in pdf_reader.pages:
                    text += page.extract_text() or ""
            st.success(f"File '{uploaded_file.name}' uploaded successfully!")
        except Exception as e:
            st.error(f"Error reading the file: {e}")
            text = ""

    st.markdown('<div class="button-container">', unsafe_allow_html=True)
    if st.button("Check Plagiarism"):
        if text:
            with st.spinner("Checking for plagiarism..."):
                word_count, unique_words, sentence_count = calculate_word_stats(text)
                st.markdown(f"**Word Statistics:** Total Words: {word_count} | Unique Words: {unique_words} | Sentences: {sentence_count}")

                plagiarism_score, tokens, sources, sentence_matches = check_plagiarism(text)
                result_type = "Paraphrased Content" if any(match[2] in ["Paraphrased", "Possible Paraphrase"] for match in sentence_matches.values()) else ("Plagiarized Content" if sentence_matches else "Original Content")

                save_to_history(text, plagiarism_score, result_type)

                st.markdown('<div class="result-container">', unsafe_allow_html=True)
                if result_type == "Paraphrased Content":
                    st.markdown(
                        f'<div class="result-box error">'
                        f'<span class="result-text">⚠️ Paraphrased Content Detected: {plagiarism_score:.2f}%</span>'
                        f'<span class="result-status status-plagiarized">Paraphrased Content</span>'
                        f'</div>',
                        unsafe_allow_html=True
                    )
                elif result_type == "Plagiarized Content":
                    st.markdown(
                        f'<div class="result-box error">'
                        f'<span class="result-text">❌ Plagiarism Detected: {plagiarism_score:.2f}%</span>'
                        f'<span class="result-status status-plagiarized">Plagiarized Content</span>'
                        f'</div>',
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        f'<div class="result-box success">'
                        f'<span class="result-text">✅ Original Content: {plagiarism_score:.2f}% Similarity</span>'
                        f'<span class="result-status status-original">Original Content</span>'
                        f'</div>',
                        unsafe_allow_html=True
                    )
                
                if sentence_matches:
                    st.markdown("**Sentence-Level Matches:**")
                    for sentence, (url, sim, match_type) in sentence_matches.items():
                        st.markdown(f"- '{sentence}' matches [{url}]({url}) ({sim:.2f}% similarity, {match_type})")
                else:
                    st.markdown("**Matching Sources:** No specific sentence-level matches found.")
                st.markdown('</div>', unsafe_allow_html=True)

                graph = plot_common_words(tokens, "Common Words in Your File")
                if graph:
                    st.markdown('<div class="graph-container">', unsafe_allow_html=True)
                    st.image(graph, use_container_width=True)
                    st.markdown('</div>', unsafe_allow_html=True)

                word_stats = (word_count, unique_words, sentence_count)
                pdf_file = generate_pdf_report(text, plagiarism_score, result_type, graph, word_stats, sources, sentence_matches)
                st.download_button(
                    label="Download Enhanced Report as PDF",
                    data=pdf_file,
                    file_name="plagiarism_report_enhanced.pdf",
                    mime="application/pdf"
                )
        else:
            st.warning("⚠️ Please upload a valid .txt, .docx, or .pdf file to analyze.")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="button-container">', unsafe_allow_html=True)
    if st.button("Back to Home"):
        st.session_state.page = "home"
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# Close database connection
conn.close()