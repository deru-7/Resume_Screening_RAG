# ⚡ RecruitRAG — Smart Resume Screening with RAG

End-to-end NLP project using **spaCy · NLTK · Qdrant · FastEmbed** and a Streamlit front-end.

---

## 📁 Project Structure

```
resume_rag/
├── app.py            ← Streamlit front-end (run this)
├── rag_pipeline.py   ← Full RAG backend (embed → store → retrieve → rank)
├── sample_data.py    ← 5 sample resumes + 3 sample JDs
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Create & activate a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the spaCy English model
```bash
python -m spacy download en_core_web_sm
```

### 4. Run the app
```bash
streamlit run app.py
```

The app opens at **http://localhost:8501**

> **First run** downloads the FastEmbed model (~60 MB) automatically.  
> Subsequent runs are instant (cached).

---

## 🏗️ RAG Pipeline Flow

```
Job Description ──► spaCy/NLTK ──► FastEmbed ──► Query Vector
                                                         │
Resumes ────────► spaCy/NLTK ──► FastEmbed ──► Qdrant (in-memory)
                                                         │
                                              Cosine ANN Retrieval
                                                         │
                                           Multi-factor Re-ranker
                                    (skills 40% + semantic 35% + exp 15% + edu 10%)
                                                         │
                                              Ranked Results + Explanations
```

### Components

| Tool | Role |
|------|------|
| **spaCy** `en_core_web_sm` | NER (orgs, persons), tokenisation |
| **NLTK** | Lemmatisation, stopword removal, sentence splitting |
| **FastEmbed** `bge-small-en-v1.5` | 384-d dense embeddings (CPU-fast) |
| **Qdrant** in-memory | Vector store + cosine ANN retrieval |
| Multi-factor scorer | Skill gap + experience + education re-ranking |

---

## 🔧 Scaling to Production

Replace in-memory Qdrant with a persistent instance:
```python
# rag_pipeline.py – change one line
self.qdrant = QdrantClient(url="http://localhost:6333")
```

Run Qdrant with Docker:
```bash
docker run -p 6333:6333 qdrant/qdrant
```

---

## 📊 Screening Logic

Each candidate gets a composite score:

| Factor | Default Weight | How Calculated |
|--------|---------------|----------------|
| Skill Match | 40% | Intersection of extracted skills vs JD skills |
| Semantic (RAG) | 35% | Qdrant cosine similarity of embeddings |
| Experience | 15% | Candidate years / required years (capped at 1.0) |
| Education | 10% | Education level matching via keyword hierarchy |

All weights are adjustable in real-time via the sidebar sliders.
