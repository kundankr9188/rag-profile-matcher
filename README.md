# RAG Based Profile Matching System

## 📌 Project Overview

This project implements a Retrieval-Augmented Generation (RAG) based system to match candidate resumes with job descriptions using semantic search and hybrid scoring.

---

## 🎯 Features

* Resume parsing and intelligent chunking
* Embedding generation using Sentence Transformers
* Vector database using ChromaDB
* Semantic + keyword-based hybrid search
* Candidate ranking with scoring (0–100)
* Match reasoning and relevant excerpts

---

## 🛠️ Tech Stack

* Python
* Sentence Transformers (HuggingFace)
* ChromaDB
* PyMuPDF

---

## 📂 Project Structure

```
rag-profile-matcher/
│
├── resumes/              # Resume PDFs
├── jobs/                 # Job descriptions
├── resume_rag.py         # RAG pipeline
├── job_matcher.py        # Matching engine
├── notebook.ipynb        # Analysis
├── requirements.txt
└── README.md
```

---

## ⚙️ How It Works

### Step 1: Resume Processing

* Extract text from PDF resumes
* Chunk into sections (Skills, Experience, Education)
* Generate embeddings
* Store in ChromaDB with metadata

### Step 2: Job Matching

* Convert job description into embedding
* Retrieve top similar resumes
* Apply hybrid scoring (semantic + keyword)
* Filter candidates based on requirements

---

## 📊 Sample Output

```
{
  "candidate_name": "Priya Sharma",
  "match_score": 95,
  "matched_skills": ["Python", "Machine Learning"],
  "reasoning": "Strong match with relevant experience"
}
```

---

## 🚀 How to Run

### 1. Activate Virtual Environment

```
.\venv\Scripts\Activate.ps1
```

### 2. Process Resumes

```
python resume_rag.py
```

### 3. Run Job Matcher

```
python job_matcher.py
```

---

## 📹 Demo

Uploaded the video on aritribe

---
