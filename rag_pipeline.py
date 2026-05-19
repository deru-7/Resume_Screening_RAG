"""
rag_pipeline.py
────────────────────────────────────────────────────────────────────────────
Smart Resume Screening – RAG backend
Tools: spaCy · NLTK · Qdrant (in-memory) · FastEmbed
────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import re
import uuid
import math
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple

# ── spaCy ─────────────────────────────────────────────────────────────────
import spacy

# ── NLTK ──────────────────────────────────────────────────────────────────
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize, sent_tokenize

# ── Qdrant (in-memory) ────────────────────────────────────────────────────
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    SearchRequest,
)

# ── FastEmbed ─────────────────────────────────────────────────────────────
from fastembed import TextEmbedding


# ══════════════════════════════════════════════════════════════════════════
# NLP initialisation
# ══════════════════════════════════════════════════════════════════════════

def ensure_nltk():
    for resource in ["punkt", "punkt_tab", "stopwords", "wordnet", "averaged_perceptron_tagger"]:
        try:
            if resource in ("punkt", "punkt_tab"):
                nltk.data.find(f"tokenizers/{resource}")
            else:
                nltk.data.find(f"corpora/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)


def load_spacy():
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        from spacy.cli import download as spacy_download
        spacy_download("en_core_web_sm")
        return spacy.load("en_core_web_sm")


# ══════════════════════════════════════════════════════════════════════════
# Skill taxonomy
# ══════════════════════════════════════════════════════════════════════════

SKILL_TAXONOMY: Dict[str, List[str]] = {
    "Programming Languages": [
        "python", "java", "javascript", "typescript", "c++", "c#", "go", "rust",
        "scala", "kotlin", "swift", "r", "matlab", "ruby", "perl", "php",
    ],
    "ML / AI": [
        "machine learning", "deep learning", "nlp", "natural language processing",
        "computer vision", "reinforcement learning", "llm", "large language model",
        "rag", "retrieval augmented generation", "transfer learning", "fine-tuning",
        "prompt engineering", "generative ai",
    ],
    "Frameworks & Libraries": [
        "tensorflow", "pytorch", "keras", "scikit-learn", "huggingface", "transformers",
        "langchain", "llamaindex", "spacy", "nltk", "gensim", "xgboost", "lightgbm",
        "fastapi", "flask", "django", "react", "node.js", "vue", "angular",
        "pandas", "numpy", "scipy", "matplotlib", "seaborn", "plotly",
    ],
    "Databases & Vector Stores": [
        "sql", "postgresql", "mysql", "sqlite", "mongodb", "redis", "elasticsearch",
        "qdrant", "pinecone", "weaviate", "chroma", "faiss", "milvus",
        "cassandra", "dynamodb", "firebase",
    ],
    "Cloud & DevOps": [
        "aws", "gcp", "azure", "docker", "kubernetes", "terraform", "ansible",
        "ci/cd", "github actions", "jenkins", "mlflow", "airflow", "kubeflow",
        "sagemaker", "vertex ai", "azure ml",
    ],
    "Data Engineering": [
        "spark", "hadoop", "kafka", "flink", "dbt", "data pipeline", "etl",
        "data warehouse", "data lake", "bigquery", "snowflake", "databricks",
    ],
    "Soft Skills": [
        "communication", "leadership", "teamwork", "problem solving", "agile",
        "scrum", "project management", "mentoring", "collaboration",
    ],
}

ALL_SKILLS: List[str] = [s for skills in SKILL_TAXONOMY.values() for s in skills]


# ══════════════════════════════════════════════════════════════════════════
# Data classes
# ══════════════════════════════════════════════════════════════════════════

@dataclass
class Candidate:
    name: str
    resume_text: str
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    extracted_skills: List[str] = field(default_factory=list)
    experience_years: float = 0.0
    education: List[str] = field(default_factory=list)
    organizations: List[str] = field(default_factory=list)
    embedding: Optional[List[float]] = None


@dataclass
class JobDescription:
    title: str
    jd_text: str
    required_skills: List[str] = field(default_factory=list)
    preferred_skills: List[str] = field(default_factory=list)
    min_experience: float = 0.0
    education_req: List[str] = field(default_factory=list)
    embedding: Optional[List[float]] = None


@dataclass
class ScreeningResult:
    candidate: Candidate
    total_score: float
    semantic_score: float
    skill_match_score: float
    experience_score: float
    education_score: float
    matched_skills: List[str]
    missing_skills: List[str]
    bonus_skills: List[str]
    rank: int = 0
    explanation: str = ""


# ══════════════════════════════════════════════════════════════════════════
# Feature extractors
# ══════════════════════════════════════════════════════════════════════════

EXP_PATTERN = re.compile(
    r"(\d+\.?\d*)\s*\+?\s*(?:years?|yrs?)(?:\s+of)?\s*(?:experience|exp|work)?",
    re.I,
)

EDUCATION_KEYWORDS = {
    "phd": 5, "ph.d": 5, "doctorate": 5,
    "mtech": 4, "m.tech": 4, "m.e.": 4, "master": 4, "msc": 4, "m.sc": 4, "mba": 4, "ms": 3,
    "btech": 3, "b.tech": 3, "b.e.": 3, "bachelor": 3, "bsc": 3, "b.sc": 3, "be": 3, "bs": 3,
    "diploma": 2, "associate": 2,
    "high school": 1, "12th": 1, "10+2": 1,
}


class FeatureExtractor:
    def __init__(self, nlp, lemmatizer: WordNetLemmatizer, stop_words: set):
        self.nlp = nlp
        self.lemmatizer = lemmatizer
        self.stop_words = stop_words

    # ── text cleaning ──────────────────────────────────────────────────
    def clean_text(self, text: str) -> str:
        text = re.sub(r'[^\w\s\.\+\#]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    def lemmatize_text(self, text: str) -> str:
        tokens = word_tokenize(text.lower())
        return " ".join(
            self.lemmatizer.lemmatize(t) for t in tokens if t not in self.stop_words
        )

    # ── skill extraction ───────────────────────────────────────────────
    def extract_skills(self, text: str) -> List[str]:
        text_lower = text.lower()
        found = []
        for skill in ALL_SKILLS:
            # Build a flexible pattern (handles c++, c#, etc.)
            escaped = re.escape(skill)
            pattern = r'(?<!\w)' + escaped + r'(?!\w)'
            if re.search(pattern, text_lower):
                found.append(skill)
        return list(dict.fromkeys(found))  # deduplicate, preserve order

    # ── experience ─────────────────────────────────────────────────────
    def extract_experience(self, text: str) -> float:
        matches = EXP_PATTERN.findall(text)
        if matches:
            return max(float(m) for m in matches)
        return 0.0

    # ── education ──────────────────────────────────────────────────────
    def extract_education(self, text: str) -> List[str]:
        text_lower = text.lower()
        found = []
        for kw in EDUCATION_KEYWORDS:
            if re.search(r'\b' + re.escape(kw) + r'\b', text_lower):
                found.append(kw)
        return found

    def education_level(self, edu_list: List[str]) -> int:
        return max((EDUCATION_KEYWORDS.get(e, 0) for e in edu_list), default=0)

    # ── NER ────────────────────────────────────────────────────────────
    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        doc = self.nlp(text[:100_000])
        result: Dict[str, List[str]] = {"ORG": [], "PERSON": [], "GPE": []}
        for ent in doc.ents:
            if ent.label_ in result:
                result[ent.label_].append(ent.text)
        return result


# ══════════════════════════════════════════════════════════════════════════
# RAG Pipeline
# ══════════════════════════════════════════════════════════════════════════

COLLECTION_NAME = "resumes"
VECTOR_DIM = 384   # BAAI/bge-small-en-v1.5


class ResumeRAGPipeline:
    """
    End-to-end RAG pipeline for resume screening.

    Flow:
        1. Embed JD → query vector
        2. Store candidate embeddings in Qdrant
        3. Semantic retrieval (cosine similarity)
        4. Re-rank with multi-factor scoring
        5. Return ordered ScreeningResult list
    """

    def __init__(self):
        ensure_nltk()
        self.nlp = load_spacy()
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words("english"))
        self.extractor = FeatureExtractor(self.nlp, self.lemmatizer, self.stop_words)

        # FastEmbed model
        self.embed_model = TextEmbedding("BAAI/bge-small-en-v1.5")

        # Qdrant in-memory
        self.qdrant = QdrantClient(":memory:")
        self._init_collection()

        self._candidates: Dict[str, Candidate] = {}

    # ── Qdrant setup ───────────────────────────────────────────────────
    def _init_collection(self):
        # recreate_collection removed in Qdrant >= 1.10
        existing = [c.name for c in self.qdrant.get_collections().collections]
        if COLLECTION_NAME in existing:
            self.qdrant.delete_collection(COLLECTION_NAME)
        self.qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
        )

    def _embed(self, texts: List[str]) -> List[List[float]]:
        return [list(v) for v in self.embed_model.embed(texts)]

    # ── ingest candidates ──────────────────────────────────────────────
    def ingest_candidates(self, candidates: List[Candidate]) -> None:
        """Extract features, embed, and upsert into Qdrant."""
        self._init_collection()   # reset on every new batch
        self._candidates.clear()

        texts = []
        for c in candidates:
            c.extracted_skills = self.extractor.extract_skills(c.resume_text)
            c.experience_years = self.extractor.extract_experience(c.resume_text)
            c.education = self.extractor.extract_education(c.resume_text)
            entities = self.extractor.extract_entities(c.resume_text)
            c.organizations = list(set(entities["ORG"]))
            self._candidates[c.id] = c
            # Build enriched text for embedding
            skill_str = " ".join(c.extracted_skills) * 3   # repeat for emphasis
            texts.append(f"{c.resume_text} {skill_str}")

        embeddings = self._embed(texts)
        points = []
        for c, emb in zip(candidates, embeddings):
            c.embedding = emb
            points.append(PointStruct(
                id=str(uuid.uuid4()),
                vector=emb,
                payload={"candidate_id": c.id, "name": c.name},
            ))

        self.qdrant.upsert(collection_name=COLLECTION_NAME, points=points)

    # ── process JD ─────────────────────────────────────────────────────
    def process_jd(self, jd: JobDescription) -> None:
        jd.required_skills = self.extractor.extract_skills(jd.jd_text)
        jd.min_experience = self.extractor.extract_experience(jd.jd_text)
        jd.education_req = self.extractor.extract_education(jd.jd_text)
        skill_str = " ".join(jd.required_skills) * 3
        emb = self._embed([f"{jd.jd_text} {skill_str}"])
        jd.embedding = emb[0]

    # ── semantic retrieval ─────────────────────────────────────────────
    def _semantic_retrieve(self, jd: JobDescription, top_k: int) -> List[Tuple[str, float]]:
        try:
            # Qdrant >= 1.10 uses query_points
            result = self.qdrant.query_points(
                collection_name=COLLECTION_NAME,
                query=jd.embedding,
                limit=top_k,
                with_payload=True,
            )
            hits = result.points
        except AttributeError:
            # Qdrant < 1.10 fallback
            hits = self.qdrant.search(
                collection_name=COLLECTION_NAME,
                query_vector=jd.embedding,
                limit=top_k,
                with_payload=True,
            )
        return [(h.payload["candidate_id"], float(h.score)) for h in hits]

    # ── multi-factor scoring ───────────────────────────────────────────
    def _score(
        self,
        candidate: Candidate,
        jd: JobDescription,
        semantic_score: float,
        weights: Dict[str, float],
    ) -> ScreeningResult:
        req = set(jd.required_skills)
        cand = set(candidate.extracted_skills)

        matched = sorted(req & cand)
        missing = sorted(req - cand)
        bonus   = sorted(cand - req)

        skill_score = len(matched) / max(len(req), 1)

        if jd.min_experience == 0:
            exp_score = 1.0 if candidate.experience_years >= 1 else 0.5
        else:
            exp_score = min(candidate.experience_years / jd.min_experience, 1.0)

        req_edu_level = self.extractor.education_level(jd.education_req)
        cand_edu_level = self.extractor.education_level(candidate.education)
        if req_edu_level == 0:
            edu_score = 1.0
        else:
            edu_score = min(cand_edu_level / req_edu_level, 1.0)

        total = (
            weights["semantic"]   * semantic_score
            + weights["skills"]   * skill_score
            + weights["experience"] * exp_score
            + weights["education"]  * edu_score
        )
        total = round(min(total, 1.0) * 100, 1)

        explanation = self._generate_explanation(
            candidate, jd, matched, missing,
            total, semantic_score, skill_score, exp_score
        )

        return ScreeningResult(
            candidate=candidate,
            total_score=total,
            semantic_score=round(semantic_score * 100, 1),
            skill_match_score=round(skill_score * 100, 1),
            experience_score=round(exp_score * 100, 1),
            education_score=round(edu_score * 100, 1),
            matched_skills=matched,
            missing_skills=missing,
            bonus_skills=bonus[:10],
            explanation=explanation,
        )

    # ── explanation generator ──────────────────────────────────────────
    def _generate_explanation(
        self,
        c: Candidate, jd: JobDescription,
        matched: List[str], missing: List[str],
        total: float, sem: float, skill: float, exp: float,
    ) -> str:
        lines = []
        if total >= 80:
            lines.append(f"**{c.name}** is an excellent match for the {jd.title} role.")
        elif total >= 60:
            lines.append(f"**{c.name}** is a good match with some gaps.")
        elif total >= 40:
            lines.append(f"**{c.name}** partially matches the requirements.")
        else:
            lines.append(f"**{c.name}** does not strongly match this role.")

        if matched:
            lines.append(f"Key matching skills: {', '.join(matched[:5])}.")
        if missing:
            lines.append(f"Missing: {', '.join(missing[:5])}.")
        if c.experience_years:
            lines.append(f"Experience: {c.experience_years:.0f} yrs vs {jd.min_experience:.0f} required.")
        return " ".join(lines)

    # ── main pipeline entry point ──────────────────────────────────────
    def screen(
        self,
        candidates: List[Candidate],
        jd: JobDescription,
        weights: Dict[str, float] | None = None,
        top_k: int | None = None,
    ) -> List[ScreeningResult]:
        if weights is None:
            weights = {"semantic": 0.35, "skills": 0.40, "experience": 0.15, "education": 0.10}
        if top_k is None:
            top_k = len(candidates)

        self.ingest_candidates(candidates)
        self.process_jd(jd)

        retrieved = self._semantic_retrieve(jd, top_k=len(candidates))
        results = []
        for cid, sem_score in retrieved:
            c = self._candidates.get(cid)
            if c:
                r = self._score(c, jd, sem_score, weights)
                results.append(r)

        results.sort(key=lambda x: x.total_score, reverse=True)
        for i, r in enumerate(results, 1):
            r.rank = i

        return results[:top_k]
