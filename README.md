# AI Legal Document Search 🏛️🤖

![AI-Powered Legal Document Search](https://img.shields.io/badge/AI-Powered-blue.svg)
![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Django 5.2](https://img.shields.io/badge/Django-5.2-green.svg)
![License MIT](https://img.shields.io/badge/License-MIT-green.svg)
![PostgreSQL](https://img.shields.io/badge/Database-PostgreSQL-blue.svg)

**An intelligent, AI-powered document management and semantic search platform designed for legal and administrative environments.**

---

## 📌 Project Overview
Managing and searching through thousands of official government or legal documents can be a daunting task. The **AI Legal Document Search** system is an enterprise-grade Django web application that leverages Natural Language Processing (NLP) and Artificial Intelligence to make document retrieval seamless, semantic, and intelligent. 

Built specifically to handle PDFs (like court orders, contracts, and administrative filings), it automatically extracts text via OCR, generates semantic embeddings, and provides highly relevant search results even for complex natural language queries.

## 🎯 Problem Statement
Legal professionals and government administrators often spend hours manually searching through dense PDF archives. Traditional keyword-based search is ineffective when exact phrasing isn't known. 
**Solution:** A scalable system that "understands" the context of user queries using LLMs, allows role-based secure access, and supports multilingual documents.

## ✨ Key Features
* 🧠 **AI-Powered Semantic Search:** Natural language understanding using OpenAI GPT models for context-aware responses.
* 📄 **Automated PDF Processing Pipeline:** Built-in OCR (Tesseract) & metadata extraction for uploaded PDFs.
* ⚡ **Fast Information Retrieval:** Optimized PostgreSQL full-text search and FAISS integration for sub-second responses.
* 🌐 **Bilingual Support:** Full support for searching and analyzing English and regional language (Marathi) documents.
* 🔐 **Role-Based Access Control (RBAC):** Strict department-level access mapping ensuring secure document handling.
* 🎨 **Interactive User Interface:** Responsive, glassmorphism-inspired UI with dynamic dashboards.

## 🛠️ Technology Stack
| Category | Technologies |
| :--- | :--- |
| **Backend** | Python, Django 5.2, Django ORM |
| **Frontend** | HTML5, CSS3, JavaScript (ES6+), Bootstrap |
| **AI & NLP** | OpenAI API, PyTorch, SentenceTransformers, spaCy |
| **Data Processing** | PyPDF2, pdf2image, Tesseract OCR, easyOCR |
| **Database** | PostgreSQL, Redis (Caching) |
| **Deployment** | Docker, Gunicorn, Nginx, Dokploy |

## 📐 Architecture
```mermaid
graph TD
    A[User Query] -->|Natural Language| B(Django Web Server)
    B --> C{Search Type}
    C -->|Keyword Match| D[(PostgreSQL Full-Text Search)]
    C -->|Semantic Match| E[SentenceTransformers / OpenAI Embeddings]
    E --> F[(Vector Database / FAISS)]
    B --> G(LLM Contextual Answer)
    D --> G
    F --> G
    G -->|Formatted Results| A
```

## 🚀 Installation Guide

### Prerequisites
* Python 3.10+
* PostgreSQL 12+
* Tesseract OCR & Poppler utilities (for PDF image extraction)
* OpenAI API Key

### Local Development Setup
1. **Clone the repository:**
   ```bash
   git clone https://github.com/shruti29075/AI-Legal-Document-Search.git
   cd AI-Legal-Document-Search
   ```

2. **Set up the virtual environment:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Configuration:**
   Create a `.env` file in the root directory:
   ```env
   SECRET_KEY=your_secret_key
   DEBUG=True
   DB_NAME=flowdocs
   DB_USER=postgres
   DB_PASSWORD=your_password
   OPENAI_API_KEY=sk-your-api-key
   ```

5. **Run Migrations & Start Server:**
   ```bash
   python manage.py migrate
   python manage.py createsuperuser
   python manage.py runserver
   ```
   Visit `http://localhost:8000` to access the application.

## 📖 Usage Guide
1. **Login** using your assigned department credentials.
2. **Upload Documents** via the admin dashboard; the system automatically triggers background OCR and embedding generation.
3. **Use the Search Bar** to query documents in natural language (e.g., "What are the rules for cooperative societies registration?").
4. **View Results** and auto-generated AI summaries matching your query.

## 🔮 Future Enhancements
* **Multi-Modal Search:** Support for image-based search and tables extraction.
* **Agentic Workflows:** Allow the AI to autonomously draft summary reports based on queried documents.
* **Open-Source LLMs:** Migrate from OpenAI to local LLaMA-3 models for entirely air-gapped security.
  
## Output Link- https://drive.google.com/file/d/1dkVJ8_tZXuu8tjvKCYDebdK_6lCldQrm/view?usp=sharing


## 👤 Author Information
**Shruti**
* GitHub: [@shruti29075](https://github.com/shruti29075)
* Roles: Data Analyst | AI/ML Engineer | Python Developer
* Portfolio-Ready AI Project showcasing end-to-end NLP pipelines and enterprise web development.
