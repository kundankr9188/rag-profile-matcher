import os
import fitz
import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import re

# Load model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Initialize DB with persistent storage
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.create_collection(name="resumes")


def extract_text_from_pdf(file_path):
    doc = fitz.open(file_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text


def chunk_resume(text):
    sections = re.split(r'\n(?=[A-Z][a-z]+)', text)
    return [s.strip() for s in sections if len(s.strip()) > 50]


def extract_metadata(text):
    name = text.split('\n')[0]

    skills = re.findall(r'Python|Java|SQL|Machine Learning|Deep Learning|React', text, re.IGNORECASE)

    experience = re.findall(r'(\d+)\+?\s+years', text.lower())
    experience_years = max([int(x) for x in experience], default=0)

    education = "Unknown"
    if "bachelor" in text.lower():
        education = "Bachelor"
    elif "master" in text.lower():
        education = "Master"

    return {
        "name": name,
        "skills": ", ".join(set(skills)),  # Convert list to comma-separated string
        "experience_years": experience_years,
        "education": education
    }


def process_resumes(resume_folder):
    files = os.listdir(resume_folder)
    print("Files found:", files)

    for file in tqdm(files):
        if not file.endswith(".pdf"):
            continue

        print(f"Processing: {file}")

        file_path = os.path.join(resume_folder, file)
        text = extract_text_from_pdf(file_path)

        chunks = chunk_resume(text)
        metadata = extract_metadata(text)

        for i, chunk in enumerate(chunks):
            embedding = model.encode(chunk).tolist()

            collection.add(
                documents=[chunk],
                embeddings=[embedding],
                metadatas=[{
                    **metadata,
                    "file_path": file_path
                }],
                ids=[f"{file}_{i}"]
            )



if __name__ == "__main__":
    process_resumes("resumes")
    print("✅ All resumes processed and stored in vector DB")