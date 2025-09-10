import os
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle

nltk.download('stopwords')
nltk.download('punkt')

DATASET_FOLDER = "dataset"
MODELS_FOLDER = "models"

# Create models folder if not exists
os.makedirs(MODELS_FOLDER, exist_ok=True)

def load_text_files(folder):
    texts, filenames = [], []
    for filename in os.listdir(folder):
        if filename.endswith(".txt"):
            with open(os.path.join(folder, filename), "r", encoding="utf-8") as file:
                texts.append(file.read())
                filenames.append(filename)
    return texts, filenames

documents, file_names = load_text_files(DATASET_FOLDER)

stop_words = set(stopwords.words("english"))

def preprocess_text(text):
    tokens = nltk.word_tokenize(text.lower())
    tokens = [word for word in tokens if word.isalnum() and word not in stop_words]
    return " ".join(tokens)

processed_documents = [preprocess_text(doc) for doc in documents]

vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(processed_documents)

pickle.dump(vectorizer, open(os.path.join(MODELS_FOLDER, "vectorizer.pkl"), "wb"))
pickle.dump(tfidf_matrix, open(os.path.join(MODELS_FOLDER, "tfidf_model.pkl"), "wb"))

print("✅ Model trained and saved in models/ folder.")