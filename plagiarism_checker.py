import pickle
import nltk
from sklearn.metrics.pairwise import cosine_similarity
from googleapiclient.discovery import build
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GOOGLE_CSE_ID = os.getenv("GOOGLE_CSE_ID")

# Download necessary NLTK data
nltk.download('stopwords')
nltk.download('punkt')

# Load local models
MODELS_FOLDER = "models"
try:
    vectorizer = pickle.load(open(f"{MODELS_FOLDER}/vectorizer.pkl", "rb"))
    tfidf_matrix = pickle.load(open(f"{MODELS_FOLDER}/tfidf_model.pkl", "rb"))
except FileNotFoundError:
    print("Model files not found! Please ensure 'vectorizer.pkl' and 'tfidf_model.pkl' are in the 'models' folder.")
    exit(1)

# Preprocessing function
def preprocess_input_text(text):
    stop_words = set(nltk.corpus.stopwords.words("english"))
    tokens = nltk.word_tokenize(text.lower())
    tokens = [word for word in tokens if word.isalnum() and word not in stop_words]
    return " ".join(tokens)

# Local plagiarism check function
def check_plagiarism_local(input_text):
    input_text_processed = preprocess_input_text(input_text)
    input_tfidf = vectorizer.transform([input_text_processed])
    similarities = cosine_similarity(input_tfidf, tfidf_matrix)
    max_similarity = max(similarities[0]) * 100
    return max_similarity

# Web plagiarism check function using Google Custom Search API
def check_plagiarism_web(input_text):
    try:
        # Build the Google Custom Search service
        service = build("customsearch", "v1", developerKey=GOOGLE_API_KEY)
        
        # Preprocess the input text for search
        processed_text = preprocess_input_text(input_text)
        # Use a longer snippet of text (up to 200 characters) to improve matching
        query = processed_text[:200] if len(processed_text) > 200 else processed_text
        
        # Perform the search
        res = service.cse().list(q=query, cx=GOOGLE_CSE_ID, num=10).execute()
        
        # If no results are found, return 0% similarity and empty sources
        if "items" not in res:
            return 0.0, []
        
        # Collect snippets and their corresponding URLs
        snippets = [item["snippet"] for item in res["items"] if "snippet" in item]
        urls = [item["link"] for item in res["items"] if "link" in item]
        if not snippets:
            return 0.0, []
        
        # Preprocess snippets
        processed_snippets = [preprocess_input_text(snippet) for snippet in snippets]
        
        # Vectorize the input text and snippets
        all_texts = [processed_text] + processed_snippets
        tfidf_vectors = vectorizer.transform(all_texts)
        
        # Compute similarity between input text and each snippet
        input_vector = tfidf_vectors[0]
        snippet_vectors = tfidf_vectors[1:]
        similarities = cosine_similarity(input_vector, snippet_vectors)
        
        # Find the maximum similarity and corresponding sources
        max_similarity = max(similarities[0]) * 100 if similarities.size > 0 else 0.0
        matching_sources = []
        threshold = 0.7  # Similarity threshold to consider a match (70%)
        for idx, sim in enumerate(similarities[0]):
            if sim >= threshold and idx < len(urls):
                matching_sources.append(urls[idx])
        
        return max_similarity, matching_sources
    
    except Exception as e:
        print(f"Error during web plagiarism check: {e}")
        return 0.0, []

# Combined plagiarism check function
def check_plagiarism(input_text):
    # Check against local dataset
    local_score = check_plagiarism_local(input_text)
    # Check against the web
    web_score, matching_sources = check_plagiarism_web(input_text)
    # Return the higher score and sources
    final_score = max(local_score, web_score)
    return final_score, matching_sources

if __name__ == "__main__":
    input_text = input("Enter the text to check for plagiarism:\n")
    plagiarism_score, sources = check_plagiarism(input_text)
    
    print(f"🔍 Plagiarism Score: {plagiarism_score:.2f}%")
    print("❌ Plagiarized Content" if plagiarism_score > 70 else "✅ Original Content")
    if sources:
        print("Matching Sources:")
        for source in sources:
            print(f"- {source}")
    else:
        print("No significant online matches found.")