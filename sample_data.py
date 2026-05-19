"""
sample_data.py – Realistic sample resumes & job descriptions
"""

SAMPLE_JDS = {
    "Senior ML Engineer": {
        "title": "Senior ML Engineer",
        "text": """
We are hiring a Senior Machine Learning Engineer with 5+ years of experience.

Requirements:
- Expert-level Python and PyTorch or TensorFlow
- Deep knowledge of NLP, transformers, BERT, and large language models (LLM)
- Hands-on experience with RAG (Retrieval-Augmented Generation) pipelines
- Strong knowledge of vector databases: Qdrant, Pinecone, or Weaviate
- Proficiency in SQL, PostgreSQL, and MongoDB
- Cloud experience: AWS or GCP, Docker, Kubernetes
- MLflow for experiment tracking and model registry
- FastAPI for serving ML models as REST APIs
- B.Tech / M.Tech in Computer Science or related field
- Strong communication and teamwork skills

Nice to have:
- LangChain or LlamaIndex experience
- Kafka / Spark for streaming pipelines
- Fine-tuning experience with HuggingFace
""",
    },
    "Data Engineer": {
        "title": "Data Engineer",
        "text": """
Data Engineer with 3+ years of experience in building scalable data pipelines.

Requirements:
- Strong Python and SQL skills
- Apache Spark and Kafka for distributed data processing
- Experience with Airflow, dbt for orchestration and transformation
- Cloud data warehouses: BigQuery, Snowflake, or Databricks
- AWS or GCP (S3, Glue, Redshift / BigQuery)
- Docker and Kubernetes for containerisation
- PostgreSQL and MongoDB
- ETL / ELT pipeline design
- B.Tech in Computer Science or Information Technology
- Agile / Scrum methodology

Bonus:
- Terraform for infrastructure as code
- Experience with data lake architectures
""",
    },
    "NLP Research Engineer": {
        "title": "NLP Research Engineer",
        "text": """
NLP Research Engineer to develop state-of-the-art language models. 3+ years experience.

Must have:
- PhD or M.Tech in Computer Science / AI / Linguistics
- Python, PyTorch, HuggingFace Transformers
- Experience with NLP, BERT, GPT-style architectures
- Fine-tuning and prompt engineering for LLMs
- RAG systems and vector store integration (Qdrant / FAISS)
- spaCy and NLTK for text processing pipelines
- Research publication record preferred
- Machine learning, deep learning fundamentals
- FAISS or Qdrant for similarity search
- Git, Docker

Good to have:
- Multilingual NLP experience
- Reinforcement learning from human feedback (RLHF)
""",
    },
}

SAMPLE_CANDIDATES = [
    {
        "name": "Ananya Krishnan",
        "resume": """
Ananya Krishnan | Senior ML Engineer | 7 years of experience
Email: ananya.k@email.com | LinkedIn: linkedin.com/in/ananyak

EDUCATION
M.Tech in Computer Science, IIT Madras, 2017

SKILLS
Python, PyTorch, TensorFlow, NLP, BERT, LLM, RAG, Retrieval-Augmented Generation,
LangChain, HuggingFace, Transformers, Qdrant, Pinecone, FAISS,
FastAPI, REST API, Docker, Kubernetes, AWS, GCP, PostgreSQL, MongoDB, SQL,
MLflow, spaCy, NLTK, Kafka, Spark, Airflow, git
Soft skills: communication, leadership, mentoring, teamwork

EXPERIENCE
Senior ML Engineer – Zoho (3 years)
- Designed and deployed RAG pipeline for internal knowledge base using Qdrant and LangChain
- Fine-tuned BERT and GPT-2 models on domain-specific corpora using HuggingFace
- Built FastAPI microservices serving ML models at scale on AWS (EKS/ECS)
- Led team of 5 engineers; mentored junior data scientists

ML Engineer – TCS Research (4 years)
- Developed NLP pipelines using spaCy and NLTK for information extraction
- Built deep learning models using PyTorch and TensorFlow (computer vision + NLP)
- MLflow for experiment tracking; Docker for containerisation
- Collaborated cross-functionally with product and data engineering teams
""",
    },
    {
        "name": "Rohan Mehta",
        "resume": """
Rohan Mehta | ML Engineer | 4 years experience
rohan.mehta@email.com

EDUCATION
B.Tech Computer Science, VIT Vellore, 2020

SKILLS
Python, TensorFlow, scikit-learn, machine learning, deep learning,
NLP, BERT (basic), SQL, MySQL, GCP, Docker, Flask, FastAPI,
pandas, numpy, matplotlib, git, Agile, Scrum, communication, teamwork

EXPERIENCE
ML Engineer – Infosys (4 years)
- Built text classification and sentiment analysis models with TensorFlow and scikit-learn
- Created REST APIs using Flask and FastAPI; deployed on GCP (Cloud Run)
- Wrote SQL queries against MySQL and PostgreSQL databases
- Participated in Agile sprints; collaborated with product managers
- Some exposure to BERT for text classification, basic transformers usage
- Docker containerisation; basic CI/CD pipelines
""",
    },
    {
        "name": "Divya Nair",
        "resume": """
Divya Nair | Data Engineer | 5 years experience | Bangalore
divya.nair@email.com

EDUCATION
B.Tech Information Technology, NIT Trichy, 2019

SKILLS
Python, SQL, PostgreSQL, MongoDB, Apache Spark, Kafka, Airflow, dbt,
AWS (S3, Glue, Redshift), GCP (BigQuery), Docker, Kubernetes, Terraform,
Databricks, Snowflake, git, Agile, problem solving, communication, leadership

EXPERIENCE
Senior Data Engineer – Swiggy (3 years)
- Built end-to-end ETL pipelines using Spark and Kafka (10M+ events/day)
- Orchestrated workflows with Apache Airflow; data transformations via dbt
- Managed data warehouse on Databricks and BigQuery
- Infrastructure as code with Terraform; container deployments (Docker, Kubernetes)
- Mentored 2 junior engineers

Data Engineer – Wipro (2 years)
- Designed data lake architecture on AWS (S3 + Glue + Redshift)
- PostgreSQL and MongoDB for operational databases
- Snowflake migrations; built monitoring dashboards with Python
""",
    },
    {
        "name": "Karthik Venkatesh",
        "resume": """
Karthik Venkatesh | NLP Research Engineer | 6 years
karthik.v@email.com

EDUCATION
PhD Computer Science (NLP focus), IISc Bangalore, 2019

SKILLS
Python, PyTorch, HuggingFace, Transformers, BERT, GPT, LLM,
fine-tuning, prompt engineering, RAG, FAISS, Qdrant, spaCy, NLTK,
gensim, machine learning, deep learning, NLP, natural language processing,
reinforcement learning, Docker, git, scikit-learn, pandas, numpy

RESEARCH & EXPERIENCE
Research Scientist – Samsung Research (4 years)
- Published 3 papers on multilingual BERT and cross-lingual transfer learning
- Developed RAG pipeline for product Q&A using Qdrant and HuggingFace
- Fine-tuned LLMs (LLaMA, Mistral) with RLHF for instruction following
- Prompt engineering and evaluation frameworks for generative AI
- spaCy + NLTK for text preprocessing and pipeline construction
- FAISS and Qdrant vector stores for semantic search

PhD Research (2 years overlap)
- NLP, deep learning, reinforcement learning research
- Multilingual NLP: Hindi, Tamil, Telugu text processing
""",
    },
    {
        "name": "Sneha Patel",
        "resume": """
Sneha Patel | Junior Data Analyst | 1.5 years experience
sneha.patel@email.com

EDUCATION
B.Sc Computer Science, Gujarat University, 2023

SKILLS
Python (basic), SQL, Excel, Tableau, Power BI, communication, teamwork

EXPERIENCE
Data Analyst – Reliance Retail (1.5 years)
- Created dashboards in Tableau and Power BI for sales reporting
- Wrote SQL queries for business intelligence reports
- Basic Python scripting for data cleaning (pandas)
- Collaborated with marketing team for campaign analysis
""",
    },
]
