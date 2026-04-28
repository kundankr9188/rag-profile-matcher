import chromadb
from sentence_transformers import SentenceTransformer
import re

model = SentenceTransformer('all-MiniLM-L6-v2')

# Initialize DB with persistent storage
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(name="resumes")

def load_job_description():
    return """
    Looking for a Python developer with 3+ years experience in Machine Learning,
    Deep Learning, and NLP. Must have experience with TensorFlow or PyTorch.
    """

def extract_keywords(text):
    keywords = [
        "Python", "Java", "Machine Learning", "Deep Learning",
        "NLP", "React", "TensorFlow", "PyTorch", "SQL"
    ]
    return [k for k in keywords if k.lower() in text.lower()]

def semantic_search(jd, top_k=10):
    query_embedding = model.encode(jd).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    return results

def calculate_score(jd, metadata, document):
    jd_keywords = extract_keywords(jd)
    score = 0
    matched_skills = []

    # Keyword matching
    for skill in jd_keywords:
        if skill.lower() in document.lower():
            score += 10
            matched_skills.append(skill)

    # Experience scoring
    required_exp = 3
    candidate_exp = metadata.get("experience_years", 0)

    if candidate_exp >= required_exp:
        score += 20
    else:
        score -= 10

    # Normalize score
    score = max(0, min(score, 100))

    return score, matched_skills

def filter_candidates(metadata):
    skills = metadata.get("skills", "")
    if isinstance(skills, str):
        skills = [s.strip() for s in skills.split(",")]
    return any("python" in s.lower() for s in skills)

def match_candidates(jd):
    results = semantic_search(jd)

    final_results = []

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    for doc, meta in zip(documents, metadatas):
        # MUST-HAVE filter
        if not filter_candidates(meta):
            continue

        score, matched_skills = calculate_score(jd, meta, doc)

        final_results.append({
            "candidate_name": meta.get("name"),
            "resume_path": meta.get("file_path"),
            "match_score": score,
            "matched_skills": matched_skills,
            "relevant_excerpts": [doc[:200]],
            "reasoning": f"""
Strong match because candidate has {len(matched_skills)} matching skills: {matched_skills}.
Experience: {meta.get('experience_years')} years.
Relevant section matched: {doc[:100]}
"""
        })

    # Sort by score
    final_results = sorted(final_results, key=lambda x: x["match_score"], reverse=True)

    return {
        "job_description": jd,
        "top_matches": final_results[:10]
    }

if __name__ == "__main__":
    jd = load_job_description()
    result = match_candidates(jd)

    from pprint import pprint
    pprint(result)