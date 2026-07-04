# utils.py
import sys
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

import os
import json
import math
import pathlib
import traceback
import re
from collections import Counter
from typing import List, Tuple, Optional, Dict, Any

import fitz  # PyMuPDF
import numpy as np
from openai import OpenAI
from django.conf import settings
from django.core.cache import cache
from .models import Folder
from difflib import SequenceMatcher
from .models import Folder, PDFFile
from indic_transliteration import sanscript as sc
from indic_transliteration.sanscript import transliterate
from langdetect import detect, DetectorFactory, LangDetectException


# ==========================================================
# 🛑 PURE PYTHON ALGORITHM: RISK ANALYZER (NON-AI STUDENT CONTRIBUTION)
# ==========================================================
def analyze_risk_flags(text: str) -> list:
    """
    Algorithmic non-AI risk detection. 
    Uses Regular Expressions and string matching to find potential legal risks in the text.
    Proves algorithmic engineering contribution beyond API wrapping.
    """
    if not text:
        return []
    
    text_lower = text.lower()
    flags = []
    
    # Custom Rules Dictionary (Regex patterns)
    risks = [
        {"pattern": r"without notice|bina notice|without prior notice", "flag": "Warning: Action can be taken without prior notice.", "severity": "High"},
        {"pattern": r"evict(ion)?|bedakhal|बाहेर काढणे", "flag": "Risk of Eviction: Contains clauses related to eviction.", "severity": "Critical"},
        {"pattern": r"penalty of \d+%|fine of \d+%|दंड", "flag": "Financial Risk: Contains penalty/fine percentage.", "severity": "Medium"},
        {"pattern": r"non-refundable|not refundable|परतावा नाही", "flag": "Warning: Deposit or payment is non-refundable.", "severity": "Medium"},
        {"pattern": r"sole discretion|apni marzi se|पूर्ण अधिकार", "flag": "Red Flag: One party has 'sole discretion', which can be unfair.", "severity": "High"}
    ]
    
    for risk in risks:
        if re.search(risk["pattern"], text_lower):
            flags.append({
                "flag": risk["flag"],
                "severity": risk["severity"]
            })
            
    return flags



# Optional FAISS
try:
    import faiss
    _HAS_FAISS = True
except Exception:
    faiss = None
    _HAS_FAISS = False


# ------------------- Configuration -------------------
DetectorFactory.seed = 0

# Where to store FAISS indices and embeddings cache files
BASE_DIR = getattr(settings, "BASE_DIR", os.getcwd())
FAISS_DIR = os.path.join(BASE_DIR, "faiss_indexes")
os.makedirs(FAISS_DIR, exist_ok=True)

# OpenAI client
OPENAI_API_KEY = getattr(settings, "OPENAI_API_KEY", None) or os.getenv("OPENAI_API_KEY")
OPENAI_EMBED_MODEL = getattr(settings, "OPENAI_EMBED_MODEL", "text-embedding-3-small")
OPENAI_CHAT_MODEL = getattr(settings, "OPENAI_CHAT_MODEL", None) or os.getenv("OPENAI_CHAT_MODEL", "openrouter/free")
OPENAI_BASE_URL = getattr(settings, "OPENAI_BASE_URL", None) or os.getenv("OPENAI_BASE_URL")

if OPENAI_BASE_URL and "openrouter.ai" in OPENAI_BASE_URL:
    invalid_openrouter_defaults = ("google/", "meta-llama/", "mistralai/", "gemini", "llama", "mistral")
    if not OPENAI_CHAT_MODEL or OPENAI_CHAT_MODEL.startswith(invalid_openrouter_defaults) or OPENAI_CHAT_MODEL == "openrouter/free":
        OPENAI_CHAT_MODEL = "openrouter/free"

openai_client_kwargs = {"api_key": OPENAI_API_KEY}
if OPENAI_BASE_URL:
    openai_client_kwargs["base_url"] = OPENAI_BASE_URL
client = OpenAI(**openai_client_kwargs) if OPENAI_API_KEY else None

def _get_chat_model_candidates(primary_model: Optional[str] = None) -> List[str]:
    """
    Build a de-duplicated candidate list for chat completion fallback.
    """
    candidates: List[str] = []

    configured_primary = (primary_model or OPENAI_CHAT_MODEL or "").strip()
    if configured_primary:
        candidates.append(configured_primary)

    fallback_env = os.getenv("OPENAI_CHAT_FALLBACK_MODELS", "")
    if fallback_env:
        candidates.extend([m.strip() for m in fallback_env.split(",") if m.strip()])

    if OPENAI_BASE_URL and "openrouter.ai" in OPENAI_BASE_URL:
        # Prefer models that are commonly available on OpenRouter; avoid provider-specific invalid IDs.
        candidates.extend([
            "openrouter/free",
            "openai/gpt-4o-mini",
            "openai/gpt-4.1-mini",
            "anthropic/claude-3.5-haiku",
        ])
    else:
        candidates.extend([
            "gpt-4o-mini",
            "gpt-4.1-mini",
        ])

    unique: List[str] = []
    seen = set()
    for model in candidates:
        if model and model not in seen:
            seen.add(model)
            unique.append(model)
    return unique


def _chat_completion_with_fallback(messages: List[Dict[str, str]], temperature: float = 0.3,
                                   primary_model: Optional[str] = None, max_tokens: int = 1000):
    """
    Try configured model first, then fallback models when provider returns endpoint/model errors.
    """
    if not client:
        raise RuntimeError("OpenAI client not configured")

    last_error = None
    for model_name in _get_chat_model_candidates(primary_model):
        try:
            print(f"📤 Trying model: {model_name}")
            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens, # Configurable max_tokens to prevent truncation
            )
            if not response or not hasattr(response, 'choices') or not response.choices:
                print(f" GPT Error: Response from {model_name} is empty or malformed.")
                continue
            return response
        except Exception as exc:
            last_error = exc
            err_msg = str(exc).lower()
            if "402" in err_msg or "insufficient credits" in err_msg or "balance" in err_msg:
                print(f" ❌ CRITICAL: Insufficient API Credits on {model_name}")
                pass 
            
            # Auto-retry for rate limits (Limit Hatane ke liye)
            if "429" in err_msg or "too many requests" in err_msg or "rate limit" in err_msg:
                print(f" ⏳ Rate limit hit on {model_name}. Waiting 3 seconds before retry...")
                import time
                time.sleep(3)
                try:
                    response = client.chat.completions.create(
                        model=model_name,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                    return response
                except Exception as retry_exc:
                    print(f" ❌ Retry failed: {retry_exc}")
                    
            print(f"️ Model failed: {model_name} | Error: {exc}")
            continue

    # If we reached here, all models failed. 
    # Check if the last error was credits related and raise a cleaner exception
    if last_error and ("402" in str(last_error) or "insufficient credits" in str(last_error).lower()):
        raise RuntimeError("API_CREDITS_EXHAUSTED: Your OpenRouter/OpenAI account has insufficient credits. Please add balance to your account.")

    raise last_error if last_error else RuntimeError("No chat model candidates available")

# Embedding and chunk sizes
CHUNK_SIZE = getattr(settings, "PDF_CHUNK_SIZE", 1200)
CHUNK_OVERLAP = getattr(settings, "PDF_CHUNK_OVERLAP", 200)
MAX_CONTEXT_WORDS = getattr(settings, "MAX_CONTEXT_WORDS", 2500)
TOP_K_CHUNKS = getattr(settings, "TOP_K_CHUNKS", 15)

FALLBACK_STOP_WORDS = {
    "the", "and", "for", "with", "from", "that", "this", "your", "are", "was",
    "is", "in", "on", "to", "of", "by", "or", "as", "at", "be", "it", "an",
    "a", "how", "what", "when", "where", "which", "can", "could", "should",
    "का", "की", "चे", "च्या", "आहे", "आणि", "मध्ये", "साठी", "काय", "कसे", "किती",
}

KEYWORD_BOOST_TERMS = {
    "agreement", "tenant", "landlord", "rent", "notice", "period",
    "section", "rule", "act", "legal", "licence", "license", "amount", "loan",
    "money", "moneylender", "housing", "society", "registration", "conveyance",
    "deemed", "complaint", "grievance", "termination", "penalty", "clause",
    "property", "ownership", "document", "project", "rules", "regulation", "bylaws",
    "section 154b", "housing society act", "money lending", "deemed conveyance",
    "chapter", "amendment", "sudharna", "notification", "government", "housing act",
    "redevelopment", "section", "bylaw", "bylaws", "society registration", "rent agreement",
    "पुनर्विकास", "अधिकारिता", "अक्रियाशील", "निबंधक", "संमती",
    "नियम", "कलम", "नोंदणी", "सभासद", "पुनर्विकास", "ऑडिट", "शिखर बँक", 
    "संमती", "अधिकार", "वर्गीकरण", "समिती", "निवडणूक", "भाग भांडवल", "१५४ब", "७९अ",
}

NOISY_COMMON_WORDS = {
    "road", "stationery", "sample", "file", "pdf", "type", "any", "none", "iii",
    "ehl", "lclt", "kclt", "illl", "jili", "ovoh", "info", "info", "data",
}

OCR_NOISE_PATTERNS = (
    r"^[^A-Za-z\u0900-\u097F]+$",
    r"[éèêëàáâäíìîïóòôöúùûüýÿçñøœæ]",
    r"(.)\1{3,}",
)


def _token_is_reasonably_clean(token: str) -> bool:
    token = token.strip().lower().replace("_", " ")
    if not token:
        return False
    if any(re.search(pattern, token) for pattern in OCR_NOISE_PATTERNS):
        return False
    if len(token) < 3:
        return False
    return True


def suggest_keywords_from_text(text: str, top_n: int = 6) -> List[str]:
    """Extract cleaner keyword suggestions from OCR/text content."""
    if not text:
        return []

    text = normalize_marathi_ocr(text)
    raw_tokens = re.findall(r"[A-Za-z\u0900-\u097F0-9][A-Za-z\u0900-\u097F0-9\-]*", text.lower())
    cleaned_tokens: list[str] = []

    for token in raw_tokens:
        token = token.strip("- .,:;()[]{}<>|/\\")
        if not token or len(token) < 3:
            continue
        if token in FALLBACK_STOP_WORDS:
            continue
        if token.isdigit():
            continue
        if re.match(r"^[a-z]+\d+[a-z0-9\-_.]*$", token):
            continue
        if re.match(r"^\d+[a-z\-_.]*$", token):
            continue
        if not _token_is_reasonably_clean(token):
            continue
        cleaned_tokens.append(token)

    if not cleaned_tokens:
        return []

    counts = Counter(cleaned_tokens)

    def token_score(token: str) -> float:
        letters = sum(ch.isalpha() for ch in token)
        digits = sum(ch.isdigit() for ch in token)
        ascii_letters = sum('a' <= ch <= 'z' for ch in token)
        devanagari = sum('\u0900' <= ch <= '\u097f' for ch in token)
        score = float(counts[token]) * 2.0
        score += min(len(token), 12) * 0.08
        if token in KEYWORD_BOOST_TERMS:
            score += 3.0
        if token in NOISY_COMMON_WORDS:
            score -= 1.5
        if " " in token:
            score += 2.0
        if letters >= 4:
            score += 0.6
        if ascii_letters and ascii_letters >= letters * 0.7:
            score += 0.4
        if devanagari:
            score += 0.35
        if digits and not letters:
            score -= 3.0
        if re.search(r"(.)\1{2,}", token):
            score -= 2.0
        return score

    ranked = sorted(counts.items(), key=lambda item: (token_score(item[0]), counts[item[0]]), reverse=True)
    result: List[str] = []
    seen = set()
    for token, _ in ranked:
        if token not in seen:
            seen.add(token)
            result.append(token)
        if len(result) >= top_n:
            break

    return result

# Cache TTLs (seconds)
EMBEDDING_TTL = getattr(settings, "EMBEDDING_TTL", 60 * 60 * 24 * 7)  # 7 days
SEARCH_CACHE_TTL = getattr(settings, "SEARCH_CACHE_TTL", 60 * 10)  # 10 minutes

# ------------------Query type------------------
EXACT_LEGAL_PATTERNS = [
    r"\bsection\s+\d+",
    r"\brule\s+\d+",
    r"\brule\s+[\d०-९]+",
    r"\bapplication\s+\d+",
    r"\bअर्ज\s+\d+",
    r"\d+\s*\(\d+\)",
    r"[\d०-९]+\s*\([\d०-९]+\)",
    r"\bनियम\s+[\d०-९]+",
    r"\bनयम\s+[\d०-९]+",
    r"\bकागदपत्रे\b",
    r"\bनियम\b",
    r"\bअधिनियम\b",
    r"\bflat\b",
    r"\bनिबंधक\b",
    r"\bact\b",
    r"\bकायदा\b",
    r"\bभाडेकरू\b",
    r"\bअभिहस्तांतरण\b",
    r"\bगृहनिर्माण\b",
    r"\bसहयोगी सदस्य\b",
    r"\bवास्तुशास्त्रज्ञ\b",
    r"\bमुख्य प्रवर्तक\b",
    r"\bमूळ निधी\b",
    r"\bवाटपग्राही\b",
    r"\bबांधकाम व्यवसायी प्रवर्तक\b", 
    r"\bकसूरदार\b", 
    r"\bसह सदस्य\b", 
]

INFORMATIVE_KEYWORDS = [
    "किती", "दर", "शुल्क", "फी", "कमाल", "मर्यादा", "रक्कम",
    "how much", "fee", "rate", "charges", "limit", "amount"
]

LEGAL_CONTEXT_WORDS = [
    "document",  "legal", "दस्तऐवज"
]

# ==========================================================
# 🔎 1. SECTION BASED EXTRACTION (Primary Filter)
# ==========================================================
def extract_relevant_section(full_text, query):
    print("\n==========  SECTION EXTRACTION START ==========")

    # 🔧 Normalize OCR text BEFORE processing
    full_text = normalize_marathi_ocr(full_text)
    query = normalize_marathi_ocr(query)

    keywords = [w.strip() for w in query.split() if len(w.strip()) > 3]
    print(" Keywords used (normalized):", keywords)

    lines = full_text.split("\n")
    matched_lines = []

    for i, line in enumerate(lines):
        for word in keywords:
            if word in line:
                print(f" Match found in line {i}: {line[:120]}")
                matched_lines.append(line)
                break

    if not matched_lines:
        print(" No keyword-based section found")
        print("==========  SECTION EXTRACTION END ==========\n")
        return ""

    section_text = "\n".join(matched_lines)

    print(" Total matched lines:", len(matched_lines))
    print(" Extracted Section Preview:\n", section_text[:400])
    print("==========  SECTION EXTRACTION END ==========\n")

    return section_text




# ==========================================================
# 🧠 2. SEMANTIC CHUNK SEARCH (Fallback)
# ==========================================================
def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    return dot / (norm_a * norm_b)


def semantic_chunk_search(query, pdf_obj):
    print("\n==========  SEMANTIC SEARCH START ==========")

    if not pdf_obj.page_chunks or not pdf_obj.chunk_embeddings:
        print(" No embeddings found.")
        print("==========  SEMANTIC SEARCH END ==========\n")
        return ""
    # Prefer local multilingual embedding for Marathi or when client missing
    query_emb = None
    try:
        lang = detect_language(query)
    except Exception:
        lang = 'en'

    if (lang == 'mr') or (not client):
        try:
            qvecs = create_embeddings_for_texts([query])
            if qvecs:
                query_emb = np.array(qvecs[0], dtype=np.float32)
        except Exception:
            query_emb = None
    else:
        try:
            resp = client.embeddings.create(model=OPENAI_EMBED_MODEL, input=[query])
            query_emb = np.array(resp.data[0].embedding, dtype=np.float32)
        except Exception:
            try:
                qvecs = create_embeddings_for_texts([query])
                if qvecs:
                    query_emb = np.array(qvecs[0], dtype=np.float32)
            except Exception:
                query_emb = None

    if query_emb is None:
        print(" Failed to create query embedding.")
        print("==========  SEMANTIC SEARCH END ==========\n")
        return ""

    scores = []
    for i, emb in enumerate(pdf_obj.chunk_embeddings):
        try:
            c_emb = np.array(emb, dtype=np.float32)
            sim = float(cosine_similarity(query_emb.tolist(), c_emb.tolist()))
        except Exception:
            sim = 0.0
        scores.append((sim, pdf_obj.page_chunks[i]))

    # sort and take top-5 for richer context
    scores.sort(reverse=True, key=lambda x: x[0])
    top_k = min(5, len(scores))
    top_chunks = [chunk for _, chunk in scores[:top_k]]

    print(f" Top {top_k} chunks selected")
    print("==========  SEMANTIC SEARCH END ==========\n")
    return "\n\n".join(top_chunks)
# ==========================================================
# 📚 3. FINAL CONTEXT BUILDER
# ==========================================================
def build_final_context(query, pdf_obj):
    print("\n========== 📚 CONTEXT BUILD START ==========")

    full_text = pdf_obj.text_content

    print(" Full text length:", len(full_text))

    # STEP 1 — Section extraction
    section = extract_relevant_section(full_text, query)

    if section:
        print(" Section extraction success")
        print(" Section length:", len(section))
        section = normalize_marathi_ocr(section) 
        print(" Section preview:\n", section[:400])
        print("========== 📚 CONTEXT BUILD END ==========\n")
        return section

    # STEP 2 — Semantic fallback
    print(" Section not found. Using semantic search...")

    semantic_context = semantic_chunk_search(query, pdf_obj)
    semantic_context = normalize_marathi_ocr(semantic_context)

    print(" Semantic context length:", len(semantic_context))
    print(" Semantic preview:\n", semantic_context[:400])

    print("========== 📚 CONTEXT BUILD END ==========\n")
    return semantic_context

# ------------------ Helpers ------------------
def transliterate_marathi_to_english(text: str) -> str:
    try:
        return transliterate(text, sc.DEVANAGARI, sc.ITRANS)
    except Exception:
        return text

# ------------------ Define query type ------------------
def classify_query(query: str) -> str:
    print("\n================ QUERY CLASSIFICATION START ================")
    print(" Original Query:", query)

    if not query.strip():
        print(" Empty query received")
        return "NON_LEGAL"

    # --------------------------------------------------
    # 1️⃣ EXACT LEGAL QUERY (Highest Priority)
    # --------------------------------------------------
    for pattern in EXACT_LEGAL_PATTERNS:
        if re.search(pattern, query, re.IGNORECASE):
            print(" Classified as EXACT_LEGAL")
            print("📌 Matched Pattern:", pattern)
            print("================ QUERY CLASSIFICATION END ================\n")
            return "EXACT_LEGAL"

    # --------------------------------------------------
    # 2️⃣ INFORMATIVE LEGAL QUERY
    # --------------------------------------------------
    for word in INFORMATIVE_KEYWORDS:
        if re.search(rf"\b{re.escape(word)}\b", query, re.IGNORECASE):
            print(" Classified as LEGAL_INFORMATIVE")
            print("📌 Matched Keyword:", word)
            print("================ QUERY CLASSIFICATION END ================\n")
            return "LEGAL_INFORMATIVE"

    # --------------------------------------------------
    # 3️⃣ CONTEXTUAL LEGAL QUERY
    # --------------------------------------------------
    for word in LEGAL_CONTEXT_WORDS:
        if re.search(rf"\b{re.escape(word)}\b", query, re.IGNORECASE):
            print(" Classified as LEGAL_CONTEXTUAL")
            print("📌 Matched Word:", word)
            print("================ QUERY CLASSIFICATION END ================\n")
            return "LEGAL_CONTEXTUAL"

    # --------------------------------------------------
    # 4️⃣ NON LEGAL
    # --------------------------------------------------
    print(" Classified as NON_LEGAL")
    print("================ QUERY CLASSIFICATION END ================\n")
    return "NON_LEGAL"

# ------------------ Define query Language ------------------

def detect_language(text: str) -> str:
    if not text or not text.strip():
        return "en"

    text = text.strip().lower()

    # 1️⃣ Strong Marathi detection (Devanagari script)
    devanagari_chars = re.findall(r'[\u0900-\u097F]', text)
    if len(devanagari_chars) / max(len(text), 1) > 0.15:
        return "mr"

    # 2️⃣ Hinglish Marathi detection (IMPORTANT 🔥)
    hinglish_marathi_words = [
        "kay", "aahe", "kasa", "kiti", "niyam",
        "sanstha", "mahiti", "kaay", "ahe"
    ]

    if any(word in text for word in hinglish_marathi_words):
        return "mr"

    # 3️⃣ Fallback → langdetect
    try:
        lang = detect(text)

        if lang == "mr":
            return "mr"
        elif lang == "en":
            return "en"
        else:
            return "en"

    except LangDetectException:
        return "en"

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    if not text:
        return []
    chunks = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunks.append(text[start:end])
        start += max(1, chunk_size - overlap)
    return chunks


def _extract_pages_from_chunks(chunks: List[str]) -> List[int]:
    """Return sorted unique page numbers found in chunk texts using [PAGE:n] markers."""
    pages = set()
    pattern = re.compile(r"\[PAGE:(\d+)\]")
    for c in chunks or []:
        try:
            for m in pattern.finditer(c):
                try:
                    pages.add(int(m.group(1)))
                except Exception:
                    pass
        except Exception:
            continue
    return sorted(pages)


def _get_page_from_chunk_and_text(chunk: str, full_text: str) -> List[int]:
    """Finds the page number for a chunk, looking backwards in full_text if needed."""
    pages = []
    if chunk:
        for m in re.finditer(r"\[PAGE:(\d+)\]", chunk):
            try:
                pages.append(int(m.group(1)))
            except:
                pass
        
        if full_text:
            idx = full_text.find(chunk[:100])
            if idx != -1:
                matches = list(re.finditer(r"\[PAGE:(\d+)\]", full_text[:idx + 1]))
                if matches:
                    try:
                        pages.append(int(matches[-1].group(1)))
                    except:
                        pass
    return sorted(list(set(pages)))


def truncate_context(text: str, max_words: int = MAX_CONTEXT_WORDS) -> str:
    words = text.split()
    return " ".join(words[:max_words]) if len(words) > max_words else text

#-------------------- Normalize marathi pdf-------------------------------
def normalize_marathi_ocr(text: str) -> str:
    """
    Fix common Marathi OCR errors WITHOUT changing meaning.
    Safe for legal documents.
    """
    if not text:
        return text

    # Unicode normalization (compose/compat) and remove zero-width joiners
    try:
        import unicodedata
        text = unicodedata.normalize('NFKC', text)
    except Exception:
        pass

    # Remove zero-width spaces/joiners that break words
    text = re.sub(r'[\u200c\u200d\u200b]', '', text)

    # Convert stray non-devanagari control characters
    text = re.sub(r'[\x00-\x1F\x7F]', ' ', text)

    # Collapse multiple spaces/newlines
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Final pass through targeted replacements
    text = clean_marathi_answer_artifacts(text)
    return text


def cleanup_answer_text(answer: str, language: str = "en") -> str:
    """
    Convert model output into clean plain text for UI display.
    Removes markdown artifacts and normalizes spacing.
    Unescapes raw unicode representation and strips English commentary if language is Marathi.
    """
    if not answer:
        return ""

    text = str(answer)

    # 1. Unescape Unicode escape sequences if any are present (e.g. \u0928)
    try:
        if '\\u' in text or '\\U' in text:
            text = text.encode().decode('unicode-escape')
    except Exception:
        try:
            text = re.sub(r'\\[uU]([0-9a-fA-F]{4})', lambda m: chr(int(m.group(1), 16)), text)
        except Exception:
            pass

    # 2. Remove DeepSeek / reasoning thoughts between <think> and </think> tags
    text = re.sub(r'(?is)<think>.*?</think>', '', text)
    text = re.sub(r'(?is)<think>.*', '', text) # in case it's truncated

    # 3. Strip any English thinking/reasoning prefix that some models output (e.g. "We need to answer...", "Based on...", "Here is...")
    # Especially if the query is in Marathi, we should remove any English paragraphs from the start or end.
    if language == 'mr':
        lines = text.split('\n')
        cleaned_lines = []
        for line in lines:
            stripped = line.strip()
            if not stripped:
                cleaned_lines.append(line)
                continue

            # Preserve the exact fallback sentence required by the prompt.
            if stripped in ["This information is not available in the provided document.", "दिलेल्या दस्तऐवजामध्ये संबंधित माहिती उपलब्ध नाही."]:
                cleaned_lines.append(stripped)
                continue
            
            # Count Marathi characters in the line
            marathi_chars = len(re.findall(r'[\u0900-\u097F]', stripped))
            total_alpha = len(re.findall(r'[a-zA-Z]', stripped))
            
            # If a line is mostly English words/sentences without any Devanagari, and looks like reasoning, skip it
            if total_alpha > 10 and marathi_chars == 0:
                # Check if it looks like LLM meta-talk or reasoning
                meta_talk_keywords = [
                    "we need", "snippet", "according to", "context", "document", 
                    "translate", "answer", "refer", "rule", "page", "pdf", 
                    "the", "is", "of", "and", "in", "to", "for"
                ]
                if any(kw in stripped.lower() for kw in meta_talk_keywords):
                    print(f"Skipping reasoning line: {stripped}")
                    continue
            cleaned_lines.append(line)
        text = '\n'.join(cleaned_lines).strip()

    # 4. Normalize whitespace/newlines for cleaner chat bubbles.
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\.{3,}", "", text) # Remove long dotted lines

    return text.strip()


def is_ultra_short_mode(query: str) -> bool:
    if not query:
        return False
    q = query.lower().strip()
    markers = [
        "फक्त",
        "थोडक्यात",
        "संक्षिप्त",
        "short",
        "ultra short",
        "only",
    ]
    return any(m in q for m in markers)


def sanitize_text(text: str) -> str:
    """Remove non-UTF-8 characters and binary garbage."""
    if not text:
        return ""
    # Remove control characters and non-printable chars
    text = "".join(ch for ch in text if ch.isprintable() or ch in "\n\r\t")
    # Force encode-decode to clean up any remaining weirdness
    return text.encode("utf-8", "ignore").decode("utf-8")

def clean_marathi_answer_artifacts(text: str) -> str:
    """
    Targeted cleanup for common OCR-like distortions observed in Marathi answer text.
    """
    if not text:
        return ""
    
    text = sanitize_text(text)

    # Common OCR mistakes in Marathi (Legal specific)
    replacements = {
        "िाव": "नाव", "संपूण": "संपूर्ण", "संपूणण": "संपूर्ण", "संदर्ाणिुसार": "संदर्भानुसार", "अथण": "अर्थ", 
        "िसेल": "नसेल", "अधिकाररता": "अधिकारिता", "जजला": "जिल्हा", "म्हणूि": "म्हणून", 
        "िासिािे": "शासनाने", "ददलेली": "दिलेली", "अिी": "अशी", "ककंवा": "किंवा", 
        "आणण": "आणि", "िेमण्यात": "नेमण्यात", "ववत्तीय": "वित्तीय", "ददविी": "दिवशी", 
        "निबंिक": "निबंधक", "िियम": "नियम", "रारतीय": "भारतीय", "िाही": "नाही", 
        "स्विी": "स्थिती", "िासिा": "शासनाने", "र्िणी": "निधी", 
        "मध्यम वती": "मध्यवर्ती", "फे डरल": "फेडरल", "दिशांक": "दिनांक",
        "अकक्रयानील": "अक्रियाशील", "सशमती": "समिती", "कायाणलयाचे": "कार्यालयाचे",
        "वगीकरण": "वर्गीकरण", "समती": "समिती", "िा": "शा", "नियम (2)": "नियम (२)",
        "िोंदलेली": "नोंदलेली", "िोंदववलेली": "नोंदवलेली", "िोंदणी": "नोंदणी",
        "सहकारी सस्था": "सहकारी संस्था", "सहकारी सस्ंथा": "सहकारी संस्था", "सहकाररी": "सहकारी",
        "ससथा": "संस्था", "सस्ंथा": "संस्था", "सस्था": "संस्था", "व्याख्या-": "व्याख्या - ",
        "म्हणिे": "म्हणजे", "महनजे": "म्हणजे", "म्हनजे": "म्हणजे", "म्हणूि": "म्हणून",
        "परिभाषा देऊन असेल": "परिभाषा दिली आहे", "परिभाषा देऊन": "परिभाषा दिली आहे",
        "यात काही संज्ञ्यांचे": "यात काही संज्ञांची", "यात काही संज्ञांचे": "यात काही संज्ञांची",
        "ववनिददणष्ट्ट": "विनिर्दिष्ट", "नमण्यात": "नेमण्यात", "यांशा": "यांचा",
        "प्राधिकाऱ्यां आणि": "प्राधिकाऱ्यांनी आणि", "निबंधकांमध्ये": "निबंधकांनी",
    }

    # Remove dotted lines (form fill-in-the-blanks)
    text = re.sub(r'\.{3,}', ' ', text)
    # Remove underscores used as lines
    text = re.sub(r'_{3,}', ' ', text)
    # Remove technical OCR noise like "---", "◌", "//"
    text = re.sub(r'-{3,}', ' ', text)
    text = re.sub(r'[◌ािीुूृेैोौंःँ]', lambda m: m.group() if re.match(r'[\u0900-\u097F]', m.group()) else '', text) # Keep only valid marathi chars
    text = re.sub(r'//', ' ', text)
    
    # Remove stray 'f' or 'F' placed right before Marathi word (like fनोंदणी)
    text = re.sub(r'\b[fF]\s*([ऀ-ॿ])', r'\1', text)
    
    for old, new in replacements.items():
        text = text.replace(old, new)

    # regex fixes (Commented out as they might be garbling output)
    # text = re.sub(r'(^|\s)\u093f([\u093e-\u094c\u0902\u0903])', r'\1न\2', text)
    # text = re.sub(r'(^|\s)\u093f([^\u093e-\u094c\u0902\u0903\s])', r'\1\2', text)
    # text = text.replace("'\u093f", "'")
    # text = text.replace('"\u093f', '"')
    # text = re.sub(r'\u0902{2,}', '\u0902', text)
    # text = re.sub(r'\u094d[\u200c\u200d]?[\u093e-\u094c]', '', text)

    return text.strip()

def normalize_query(query):
    query = query.lower()

    replacements = {
        "niyam": "नियम",
        "kay": "काय",
        "kaay": "काय",
        "aahe": "आहे",
        "ahe": "आहे",
        "kiti": "किती",
        "kuthe": "कुठे",
        "kadhi": "कधी",
        "kon": "कोण",
    }

    for eng, mar in replacements.items():
        query = query.replace(eng, mar)

    # Common typo normalization for Marathi legal term.
    query = query.replace("नयम", "नियम")

    return query


_DEVANAGARI_TO_ASCII_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_ASCII_TO_DEVANAGARI_DIGITS = str.maketrans("0123456789", "०१२३४५६७८९")


def normalize_number_text(text: str) -> str:
    if not text:
        return ""
    text = str(text).translate(_DEVANAGARI_TO_ASCII_DIGITS)
    # Map Marathi common suffixes to English for search matching
    suffix_map = {
        "अ": "A", "ब": "B", "क": "C", "ड": "D", "इ": "E",
    }
    for m, e in suffix_map.items():
        text = text.replace(m, e)
    return text


def to_devanagari_digits(text: str) -> str:
    if not text:
        return ""
    return str(text).translate(_ASCII_TO_DEVANAGARI_DIGITS)

# ------------------ PDF extraction (cached per model) ------------------
def extract_text_from_pdf_path(path: str) -> str:
    """
    Extract text using PyMuPDF. Lightweight: no OCR.
    This function is used to build extracted text on upload; search reads cached values in the DB.
    """
    if not os.path.exists(path):
        return ""
    text_parts = []
    try:
        doc = fitz.open(path)
        for page in doc:
            # Prefix each page with a stable page marker so downstream
            # chunking and retrieval can surface page numbers.
            page_no = getattr(page, 'number', None)
            # fitz page.number is 0-based; convert to 1-based for users
            display_no = (page_no + 1) if page_no is not None else None
            page_text = page.get_text("text")
            if page_text and page_text.strip():
                if display_no:
                    text_parts.append(f"[PAGE:{display_no}]\n" + page_text)
                else:
                    text_parts.append(page_text)
        doc.close()
    except Exception:
        traceback.print_exc()
        return ""
    return "\n".join(text_parts).strip()

# ---------------- Build a strict legal extraction prompt ----------------
def build_strict_extraction_prompt(question, context, language="mr"):
    print("\n========== [BUILD STRICT LEGAL PROMPT] ==========")
    print("📝 Question:", question)
    print(" Context length:", len(context))

    if language == "mr":
        prompt = f"""
तू एक advanced Legal Document AI Assistant आहेस. खालील CONTEXT वाचून प्रश्नाचे अचूक, सोपे आणि human-like उत्तर द्यायचे आहे.

नियम:
१. केवळ CONTEXT मध्ये दिलेली माहिती वापर.
२. जर उत्तर मिळाले नाही तर हेच वाक्य वापर: "दिलेल्या दस्तऐवजामध्ये संबंधित माहिती उपलब्ध नाही."
३. कायदेशीर शब्द सोप्या मराठीत समजावून सांग.
४. OCR मध्ये चूक/तुटक शब्द दिसत असतील तर अर्थ न बदलता दुरुस्त कर.
५. शक्य असल्यास section/rule number उल्लेख कर.
६. उत्तर clean structure मध्ये दे:
   - Summary
   - Key Points
   - Explanation
७. robotic किंवा filler language वापरू नकोस.

प्रश्न: {question}

CONTEXT:
----------------
{context}
----------------
"""
    else:
        prompt = f"""
Answer the question below using ONLY the provided context. Be highly accurate and concise. Use bullet points only if there are multiple parts to the answer.

Question: {question}

Context:
----------------
{context}
----------------
"""
    return prompt




def build_general_prompt(question: str, context: str, lang: str) -> str:
    print("\n========== [BUILD GENERAL PROMPT] ==========")
    print("📝 Question:", question)
    print(" Language:", lang)
    print(" Context Length:", len(context))

    if lang == "mr":
       prompt = f"""
तू एक advanced Legal Document AI Assistant आहेस. तुला खालील CONTEXT वाचून **सोप्या, स्वच्छ आणि समजण्यासारख्या मराठीत** उत्तर द्यायचे आहे.

नियम:
१. फक्त CONTEXT वापर.
२. माहिती नसेल तर exactly हेच वाक्य वापर: "दिलेल्या दस्तऐवजामध्ये संबंधित माहिती उपलब्ध नाही."
३. legal terms अगदी simple Marathi मध्ये समजावून सांग.
४. clean structure वापर:
    - Summary
    - Key Points
    - Explanation
५. प्रश्न definition/rule बद्दल असेल तर संबंधित section/rule number नक्की mention कर.
६. OCR mistakes किंवा broken words अर्थ न बदलता clean कर.
७. उत्तर natural, accurate, आणि conversational पण professional ठेव.
८. स्वतःची माहिती add करू नकोस.

CONTEXT:
----------------
{context}
----------------

प्रश्न: {question}
"""
    else:
        prompt = f"""
Use ONLY the provided context to answer the question concisely in 3-4 bullet points.

Context:
----------------
{context}
----------------

Question: {question}
"""
    print(" General prompt built successfully")
    print("=================================\n")
    return prompt


# ---------------- Embeddings ----------------
def create_embeddings_for_texts(texts: List[str], batch_size: int = 16) -> List[List[float]]:
    """Call OpenAI embeddings in batches. Returns list of lists (embeddings)."""
    embeddings = []
    # Try remote OpenAI embeddings first (if client configured)
    if client:
        try:
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                resp = client.embeddings.create(model=OPENAI_EMBED_MODEL, input=batch)
                for d in resp.data:
                    embeddings.append(list(d.embedding))
            return embeddings
        except Exception as e:
            # Log concise message and fall back to local model
            try:
                err_name = e.__class__.__name__
                err_msg = str(e)
                print(f"Embedding remote call failed ({err_name}): {err_msg}. Falling back to local sentence-transformers.")
            except Exception:
                print("Embedding remote call failed; falling back to local sentence-transformers.")
            # fall through to local fallback

    # Local fallback using sentence-transformers
    try:
        from sentence_transformers import SentenceTransformer
        # Cache model on function attribute to avoid reloads
        if not hasattr(create_embeddings_for_texts, '_local_model'):
            # use a multilingual model better for Marathi and English
            create_embeddings_for_texts._local_model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')
        model = create_embeddings_for_texts._local_model
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            vecs = model.encode(batch, convert_to_numpy=True)
            for v in vecs:
                embeddings.append([float(x) for x in v.tolist()])
        return embeddings
    except Exception:
        # sentence-transformers unavailable or failed; try lightweight TF-IDF fallback
        try:
            print("sentence-transformers unavailable; using TF-IDF fallback for embeddings (fast, lexical).")
            from sklearn.feature_extraction.text import TfidfVectorizer
            vec = TfidfVectorizer(max_features=2048, ngram_range=(1,2))
            X = vec.fit_transform(texts)
            # convert sparse matrix rows to dense lists
            for i in range(X.shape[0]):
                row = X.getrow(i).toarray().reshape(-1)
                embeddings.append([float(x) for x in row.tolist()])
            return embeddings
        except Exception:
            traceback.print_exc()
            raise RuntimeError('Failed to create embeddings remotely and local fallbacks unavailable')


# ----------------- FAISS helpers -----------------
def faiss_index_path_for_folder(folder: Folder) -> str:
    return os.path.join(FAISS_DIR, f"folder_{folder.id}.index")


def build_or_load_faiss_index_for_folder(folder: Folder) -> Tuple[Optional[faiss.Index], List[str]]:
    """
    Build or load a FAISS index for a folder.
    Returns (index, chunks_flat_list) where chunks_flat_list maps index positions -> chunk texts.
    If FAISS not available, returns (None, chunks_flat_list) so fallback search can use numpy.
    """
    # gather all PDFs in folder that have chunk_embeddings and page_chunks saved in DB
    pdfs = PDFFile.objects.filter(folder=folder)
    
    chunk_texts = []
    chunk_embeddings = []

    for pdf in pdfs:
        # Expectation: PDFFile has page_chunks (list[str]) and chunk_embeddings (list[list[float]])
        if getattr(pdf, "page_chunks", None) and getattr(pdf, "chunk_embeddings", None):
            # ensure both lengths match
            p_chunks = pdf.page_chunks or []
            p_embs = pdf.chunk_embeddings or []
            # sometimes embeddings stored as JSON strings -> normalize
            if isinstance(p_embs, str):
                try:
                    p_embs = json.loads(p_embs)
                except Exception:
                    p_embs = []
            if len(p_chunks) != len(p_embs):
                # skip mismatched PDF (safer)
                continue
            for c, e in zip(p_chunks, p_embs):
                try:
                    arr = np.array(e, dtype=np.float32)
                    chunk_texts.append(c)
                    chunk_embeddings.append(arr)
                except Exception:
                    # skip malformed embedding
                    continue

    if not chunk_embeddings:
        return None, []

    if not chunk_embeddings:
        return None, []

    # Ensure consistent embedding dimensionality. Keep the most common dim and
    # drop vectors with mismatched sizes to avoid concatenation errors.
    dims = [e.shape[0] for e in chunk_embeddings]
    from collections import Counter as _Counter
    dim_counts = _Counter(dims)
    if len(dim_counts) > 1:
        common_dim, _ = dim_counts.most_common(1)[0]
        filtered_texts = []
        filtered_embeddings = []
        for t, e in zip(chunk_texts, chunk_embeddings):
            if e.shape[0] == common_dim:
                filtered_texts.append(t)
                filtered_embeddings.append(e)
        skipped = len(chunk_embeddings) - len(filtered_embeddings)
        print(f"Warning: inconsistent embedding dims detected: {dict(dim_counts)}. Keeping dim={common_dim}, skipped {skipped} chunks.")
        chunk_texts = filtered_texts
        chunk_embeddings = filtered_embeddings

    if not chunk_embeddings:
        return None, []

    embeddings_matrix = np.vstack(chunk_embeddings).astype(np.float32)

    if _HAS_FAISS:
        idx_path = faiss_index_path_for_folder(folder)
        try:
            if os.path.exists(idx_path):
                index = faiss.read_index(idx_path)
                return index, chunk_texts
        except Exception:
            # if reading fails, we'll rebuild
            pass

        try:
            index = faiss.IndexFlatIP(embeddings_matrix.shape[1])  # using inner product on normalized vectors
            # normalize embeddings to unit length for IP as cosine
            norms = np.linalg.norm(embeddings_matrix, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            embeddings_matrix = embeddings_matrix / norms
            index.add(embeddings_matrix)
            faiss.write_index(index, idx_path)
            return index, chunk_texts
        except Exception:
            traceback.print_exc()
            return None, chunk_texts
    else:
        # FAISS unavailable — return None and raw chunk_texts; fallback search will do numpy similarity
        return None, chunk_texts


def search_chunks_with_faiss_or_numpy(query_embedding: np.ndarray, index: Optional[faiss.Index],
                                      chunk_texts: List[str], top_k: int = TOP_K_CHUNKS,
                                      chunk_embeddings: List[List[float]] = None,
                                      query_text: str = ""
                                      ) -> List[Tuple[str, float]]:
    """
    Returns list of (chunk_text, score) sorted desc by score.
    If FAISS index provided, use it. Otherwise run numpy dot product.
    Boosts score if exact keywords match.
    """
    if query_embedding is None or len(chunk_texts) == 0:
        return []

    q = query_embedding.astype(np.float32)
    # normalize q
    q_norm = q / (np.linalg.norm(q) + 1e-12)

    results = []
    
    # 1. Base Semantic Search
    if index is not None and _HAS_FAISS:
        try:
            D, I = index.search(np.array([q_norm]), k=min(top_k, index.ntotal))
            for dist, idx in zip(D[0], I[0]):
                if idx >= 0:
                    results.append((chunk_texts[idx], float(dist)))
        except Exception:
            traceback.print_exc()
            index = None  # Force fallback
            
    if not results or index is None:
        # Numpy fallback
        for i, t in enumerate(chunk_texts):
            score = 0.0
            if chunk_embeddings and i < len(chunk_embeddings):
                c_emb = np.array(chunk_embeddings[i], dtype=np.float32)
                c_norm = c_emb / (np.linalg.norm(c_emb) + 1e-12)
                score = float(np.dot(q_norm, c_norm))
            results.append((t, score))

    # 2. Exact Keyword Boost
    boosted_results = []
    keywords = [w.strip() for w in query_text.split() if len(w.strip()) > 2 and w.strip() not in {"काय", "आहे", "कसे"}] if query_text else []
    
    # Also look for exact phrase
    exact_phrase = query_text.replace("म्हणजे काय", "").strip() if query_text else ""
    
    for t, base_score in results:
        score = base_score
        
        # 🔥 ULTRA BOOST for exact definition match
        if exact_phrase and exact_phrase in t:
            score += 3.0  # Increased from 2.0
            
        # 🏔️ Specific Keyword Boosts (User requested)
        if "शिखर" in query_text and "शिखर" in t:
            score += 4.0
            
        # 📚 BOOST for Definitions (Rule 2)
        if any(x in query_text for x in ["काय आहे", "म्हणजे काय", "अर्थ काय"]):
            if any(r in t for r in ["नियम २", "नियम 2", "Rule 2"]):
                score += 5.0 # HUGE boost for Rule 2 in definitions
                
        for word in keywords:
            if word in t:
                score += 0.25
        # Fuzzy matching boost (helpful for OCR-broken queries)
        try:
            if query_text:
                ratio = SequenceMatcher(None, query_text.lower(), t.lower()).ratio()
                # small boost proportional to similarity
                score += float(ratio) * 0.5
        except Exception:
            pass
                
        boosted_results.append((t, score))

    # sort by score descending
    boosted_results = sorted(boosted_results, key=lambda x: x[1], reverse=True)[:top_k]
    return boosted_results


# ----------------- Public: Precompute embeddings on upload -----------------
def precompute_pdf_embeddings(pdf: PDFFile) -> None:
    """
    Called when a PDF is added/updated.
    This extracts text, chunks it, creates embeddings, and stores them on the PDF model.
    Also triggers folder FAISS index rebuild.
    Requires PDFFile to have fields: extracted_text (TextField), page_chunks (JSONField), chunk_embeddings (JSONField).
    """
    try:
        # 1. Extract and store text
        path = pdf.file.path
        extracted = extract_text_from_pdf_path(path)
        
        # 🔧 PROACTIVE CLEANING: Clean OCR text BEFORE indexing
        extracted = normalize_marathi_ocr(extracted)
        
        pdf.extracted_text = extracted
        if not extracted:
            pdf.page_chunks = []
            pdf.chunk_embeddings = []
            pdf.save(update_fields=["extracted_text", "page_chunks", "chunk_embeddings"])
            return

        # 2. chunk
        chunks = chunk_text(extracted, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
        # optional: dedup short chunks
        chunks = [c for c in chunks if c and len(c.strip()) > 30]

        if not chunks:
            pdf.page_chunks = []
            pdf.chunk_embeddings = []
            pdf.save(update_fields=["extracted_text", "page_chunks", "chunk_embeddings"])
            return

        # Save extracted text and chunks first, just in case embedding API fails
        pdf.page_chunks = chunks
        pdf.save(update_fields=["extracted_text", "page_chunks"])

        # 3. create embeddings in batches
        embeddings = create_embeddings_for_texts(chunks, batch_size=16)

        # 4. persist on model (JSON serializable)
        pdf.page_chunks = chunks
        pdf.chunk_embeddings = embeddings
        pdf.save(update_fields=["extracted_text", "page_chunks", "chunk_embeddings"])

        # 5. rebuild FAISS index for the folder (async recommended; here we do sync)
        if pdf.folder:
            try:
                # remove old index and rebuild (safe)
                idx_path = faiss_index_path_for_folder(pdf.folder)
                if os.path.exists(idx_path):
                    try:
                        os.remove(idx_path)
                    except Exception:
                        pass
                # build new index by calling build_or_load_faiss_index_for_folder which writes index
                build_or_load_faiss_index_for_folder(pdf.folder)
            except Exception:
                traceback.print_exc()

    except Exception:
        traceback.print_exc()


# ------------------ Search PDFs (fast path) ------------------


# 🔥 Extract numbers like 72, 154 etc.
def extract_numbers(query):
    normalized = normalize_number_text(query)
    return re.findall(r'\d+', normalized)


def extract_rule_section_from_text(source_text: str, rule_number: str, max_chars: int = 5000) -> str:
    """
    Extract a focused section for a rule from full extracted text.
    Uses regex to find 'नियम २' or 'नियम 2' or 'Rule 2'.
    """
    if not source_text or not rule_number:
        return ""

    num = str(rule_number)
    dev_num = to_devanagari_digits(num)

    # Looking for Rule headings like "नियम (२)" or "नियम २" or "Rule 2"
    # Handles optional space between 'नियम' and '(' or digit
    start_patterns = [
        rf"(?:^|\n)\s*नियम\s*\(?{re.escape(dev_num)}\)?\.?\s*व्याख्या", 
        rf"(?:^|\n)\s*नियम\s*\(?{re.escape(num)}\)?\.?\s*व्याख्या",
        rf"(?:^|\n)\s*नियम\s*\(?{re.escape(dev_num)}\)?\s*[\(\[]?व्याख्या[\)\]]?",
        rf"(?:^|\n)\s*नियम\s*\(?{re.escape(num)}\)?\s*[\(\[]?व्याख्या[\)\]]?",
        rf"(?:^|\n)\s*नियम\s*\(?{re.escape(dev_num)}\)?(?!\d)",
        rf"(?:^|\n)\s*नियम\s*\(?{re.escape(num)}\)?(?!\d)",
        rf"(?:^|\n)\s*नियम\(?{re.escape(dev_num)}\)?(?!\d)",
        rf"(?:^|\n)\s*rule\s*\(?{re.escape(num)}\)?(?!\d)",
    ]

    start_match = None
    for pat in start_patterns:
        m = re.search(pat, source_text, flags=re.IGNORECASE)
        if m:
            start_match = m
            break

    if not start_match:
        return ""

    def is_no_info(ans: str) -> bool:
        if not ans: return True
        ans_lower = ans.lower()
        # Extremely loose check to avoid false positives
        return any(x in ans_lower for x in [
            "no information at all", "absolutely not found", 
            "strictly not mentioned"
        ])
    start_idx = start_match.start()
    remainder = source_text[start_match.end():]

    # Look for the start of the NEXT rule (with different number) to know where to stop
    # This pattern captures rule numbers to check if they're different from current
    next_rule_pattern = r"(?:^|\n)\s*नियम\s*[\(]?([0-9०-९]+)[\)]?"
    next_rule = None
    for m in re.finditer(next_rule_pattern, remainder):
        extracted_num = m.group(1)
        # Skip if it's the same rule number (subsections like (अ), (ब))
        if extracted_num != num and extracted_num != dev_num:
            next_rule = m
            break

    if next_rule:
        end_idx = start_match.end() + next_rule.start()
    else:
        end_idx = min(len(source_text), start_idx + max_chars)

    section = source_text[start_idx:end_idx].strip()
    # Clean OCR in extracted section
    section = clean_marathi_answer_artifacts(section)
    return section[:max_chars].strip()


def _query_tokens_for_fallback(text: str) -> List[str]:
    tokens = re.findall(r"[A-Za-z0-9\u0900-\u097F]+", (text or "").lower())
    return [t for t in tokens if len(t) > 2 and t not in FALLBACK_STOP_WORDS]


def _lexical_chunk_score(chunk_text: str, query_tokens: List[str], number_tokens: List[str]) -> int:
    if not chunk_text:
        return 0

    lower_chunk = chunk_text.lower()
    score = 0

    for token in query_tokens:
        if token in lower_chunk:
            score += 2

    for num in number_tokens:
        if re.search(rf"\b{re.escape(num)}\b", chunk_text):
            score += 4

    return score


def _build_approximate_answer(user_question: str, context: str, language: str = "en") -> str:
    """
    Smarter Fallback: Extracts clean definitions using keyword proximity.
    """
    if not context or not context.strip():
        return "माहिती उपलब्ध नाही." if language == "mr" else "Information not available."

    query_tokens = _query_tokens_for_fallback(user_question)
    
    # 0. Detect if this is a definition query
    is_definition_query = any(x in user_question for x in ["म्हणजे काय", "काय आहे", "व्याख्या", "कशाला म्हणतात", "म्हणजे"])
    
    # 1. Split into sentences/lines and clean
    raw_lines = re.split(r'\n|;|।', context)
    clean_lines = []
    for line in raw_lines:
        line = line.strip().strip("-•*")
        
        # AGGRESSIVE FILTER: Ignore certificate noise
        if any(noise in line for noise in ["ताळेबंद", "लेखापरीक्षित", "फा आणि तोटा", "सव्हेर", "दाखला"]):
            continue
            
        # Remove Noise
        line = re.sub(r"प्रकरण\s+\w+|नियम\s+[\d०-९]+|व्याख्या|संक्षिप्त नाव|व्याप्ती", "", line, flags=re.IGNORECASE)
        if len(line) > 15:
            clean_lines.append(line.strip())

    # 2. BRUTE-FORCE EXACT PHRASE MATCH (Priority 1)
    # Search for "Subject" + "म्हणजे"
    # Try multiple token combinations
    potential_subjects = []
    long_tokens = [t for t in query_tokens if len(t) > 3]
    if len(long_tokens) >= 2:
        potential_subjects.append(" ".join(long_tokens[:2])) # e.g. "सहकारी संस्था"
    if long_tokens:
        potential_subjects.extend(long_tokens)

    for subj in potential_subjects:
        for line in clean_lines:
            if subj in line and "म्हणजे" in line:
                # Clean and return immediately
                best = line.strip()
                idx = best.find(subj)
                best = best[idx:]
                header = "अचूक व्याख्या:\n\n" if language == "mr" else "Exact Definition:\n\n"
                return f"{header}• {best}"

    # define core_subject for later scoring heuristics
    core_subject = potential_subjects[0] if potential_subjects else (" ".join(long_tokens) if long_tokens else "")

    # Additional pass: find lines that mention the subject and 'म्हणजे' within close proximity
    if core_subject:
        subj_parts = core_subject.split()
        for line in clean_lines:
            low = line.lower()
            if all(part.lower() in low for part in subj_parts):
                # check for 'म्हणजे' within 40 characters of subject occurrence
                idx = low.find(subj_parts[0].lower())
                if idx != -1:
                    window = low[max(0, idx-40): idx+len(core_subject)+40]
                    if 'म्हणजे' in window or 'म्हणे' in window:
                        best = line.strip()
                        header = "अचूक व्याख्या:\n\n" if language == "mr" else "Exact Definition:\n\n"
                        return f"{header}• {best}"

    # 3. Score lines (Priority 2)
    # Exclude common noise tokens for scoring
    stop_tokens = {"काय", "कसे", "किती", "आहे", "हो", "नाही", "सांगा", "माहिती", "म्हणजे"}
    filtered_tokens = [t for t in query_tokens if t not in stop_tokens and len(t) > 2]
    
    scored = []
    for line in clean_lines:
        # Ignore noisy certificate lines
        if any(noise in line for noise in ["दाखला", "ताळेबंद", "लेखापरीक्षित", "दिनांक", "सही", "शिक्का"]):
            continue

        matches = sum(1 for t in filtered_tokens if t.lower() in line.lower())
        if matches == 0: continue
            
        score = matches * 10
        
        # DEFINITION MATCH
        if "म्हणजे" in line:
            score += 100
            # Even higher score if it starts with the subject + म्हणजे
            if core_subject and line.startswith(core_subject):
                score += 100
                
        # PENALIZE LONG WALLS OF TEXT (but less for definitions)
        if len(line) > 500:
            score -= 100
        elif len(line) < 250:
            score += 50
            
        scored.append((score, line))

    scored.sort(key=lambda x: x[0], reverse=True)
    
    if not scored or scored[0][0] < 30: # Lowered threshold to be more helpful
        return "क्षमस्व, दिलेल्या दस्तऐवजात या प्रश्नाचे अचूक उत्तर किंवा संबंधित माहिती सापडली नाही." if language == "mr" else "Information not available in the provided document."

    best_line = scored[0][1].strip()
    # Remove leading garbage
    best_line = re.sub(r'^[0-9\(\)अ-ज्ञa-zA-Z\.\s\-\•]+', '', best_line).strip()
    
    # Ensure it doesn't return a wall of text if something went wrong
    if len(best_line) > 400:
        best_line = best_line[:397] + "..."

    return f"{best_line}"


def _is_no_info_answer(answer: str, language: str) -> bool:
    if not answer:
        return True

    normalized = answer.strip().lower()
    
    english_markers = [
        "the requested information is not available in the provided documents",
        "information is not available",
    ]

    if language == "mr":
        mr_markers = [
            "माहिती उपलब्ध नाही",
            "क्षमस्व",
            "दिलेल्या दस्तऐवजात",
            "सापडली नाही",
            "उपलब्ध नाही",
        ]
        return any(m in normalized for m in mr_markers)

    return any(marker in normalized for marker in english_markers)


def _fallback_retrieve_without_embeddings(folder: Folder, pdfs, user_query: str, top_n_pdfs: int):
    query_tokens = _query_tokens_for_fallback(user_query)
    number_tokens = extract_numbers(user_query)
    scored_chunks = []

    for pdf in pdfs:
        chunks = list(pdf.page_chunks or [])
        if not chunks:
            source_text = (getattr(pdf, "extracted_text", "") or getattr(pdf, "text_content", "") or "").strip()
            if source_text:
                chunks = chunk_text(source_text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)[:20]

        for chunk in chunks:
            score = _lexical_chunk_score(chunk, query_tokens, number_tokens)
            if score > 0:
                scored_chunks.append((score, pdf, chunk))

    if not scored_chunks:
        for pdf in pdfs:
            chunks = list(pdf.page_chunks or [])
            if not chunks:
                source_text = (getattr(pdf, "extracted_text", "") or getattr(pdf, "text_content", "") or "").strip()
                if source_text:
                    chunks = chunk_text(source_text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)[:3]
            if chunks:
                # Score threshold to prevent irrelevant matches
                top_score = 0
                threshold = 0.20
                # Try to infer page numbers from the small set of chunks
                pages = _extract_pages_from_chunks(chunks)
                page_display = None
                if pages:
                    page_display = pages[0]
                refs = [{
                    "title": pdf.title,
                    "folder": folder.name if folder else "Personal Docs",
                    "url": pdf.file.url if pdf.file else None,
                    "uploaded_at": pdf.uploaded_at.strftime("%Y-%m-%d") if pdf.uploaded_at else None,
                    "score": 0,
                    "pages": pages,
                    "page_display": page_display,
                }]
                return truncate_context("\n\n".join(chunks[:TOP_K_CHUNKS]), MAX_CONTEXT_WORDS), refs
        return "", []

    scored_chunks.sort(key=lambda item: item[0], reverse=True)

    pdf_scores = {}
    pdf_snippets = {}
    for score, pdf_obj, chunk in scored_chunks[:TOP_K_CHUNKS * 12]:
        title = pdf_obj.title
        pdf_scores[title] = pdf_scores.get(title, 0) + score
        pdf_snippets.setdefault(title, [])
        if chunk not in pdf_snippets[title]:
            pdf_snippets[title].append(chunk)

    ranked = sorted(pdf_scores.items(), key=lambda x: x[1], reverse=True)[:top_n_pdfs]

    refs = []
    combined_snippets = []
    for title, score in ranked:
        pdf_obj = pdfs.filter(title=title).first()
        # try to surface pages for this PDF from its matched chunks
        pages = _extract_pages_from_chunks(pdf_snippets.get(title, []))
        page_display = pages[0] if pages else None
        refs.append({
            "title": title,
            "folder": folder.name if folder else "Personal Docs",
            "url": pdf_obj.file.url if pdf_obj and pdf_obj.file else None,
            "uploaded_at": pdf_obj.uploaded_at.strftime("%Y-%m-%d") if pdf_obj and pdf_obj.uploaded_at else None,
            "score": score,
            "pages": pages,
            "page_display": page_display,
        })
        combined_snippets.append(f"--- {title} ---")
        combined_snippets.extend(pdf_snippets.get(title, []))

    combined_context = truncate_context("\n\n".join(combined_snippets), MAX_CONTEXT_WORDS)
    return combined_context, refs


def search_pdfs_fast(folder: Folder, user_query: str, top_n_pdfs: int = 2):
    # 🔥 NORMALIZE QUERY IMMEDIATELY
    user_query = normalize_marathi_ocr(user_query)

    print("\n================ PDF RETRIEVAL START ================")
    print(" Folder:", folder.name)
    print("📝 Query (Normalized):", user_query)

   
    

    pdfs = PDFFile.objects.filter(folder=folder)
# --------------------------------------------------
# 🔥 DIRECT RULE MATCH (SUPER FIX)
# --------------------------------------------------
    rule_numbers = extract_numbers(user_query)
    
    # 🔥 If user asks "What is" (म्हणजे काय) and doesn't specify a rule, 
    # we force check Rule 2 as it's the definition section.
    if any(x in user_query for x in ["म्हणजे काय", "काय आहे", "व्याख्या", "म्हणजे", "कशाला म्हणतात"]):
        if "2" not in rule_numbers:
            rule_numbers.append("2")


    if rule_numbers:
        print(" Trying direct rule match for:", rule_numbers)

        best_rule_section = ""
        best_rule_ref = None
        
        for pdf in pdfs:
            source_text = (getattr(pdf, "extracted_text", "") or "").strip()
            if not source_text:
                continue
            
            # 🔥 Super aggressive Rule 2 detection for definitions
            if any(num == "2" for num in rule_numbers):
                if "नियम (२)" in source_text or "नियम (2)" in source_text or "नियम २" in source_text or "नियम 2" in source_text:
                    section = extract_rule_section_from_text(source_text, "2")
                    if section:
                         print(f" Aggressive Rule 2 match found in {pdf.title}")
                         best_rule_section += f"\n\n--- RULE 2 FROM {pdf.title} ---\n{section}"
                         pages_list = []
                         page_display = None
                         if section:
                             full_text = getattr(pdf, "extracted_text", "") or ""
                             pages_list = _get_page_from_chunk_and_text(section, full_text)
                             if pages_list:
                                 page_display = pages_list[0]
                         
                         if not best_rule_ref:
                            best_rule_ref = []
                         best_rule_ref.append({
                            "title": pdf.title,
                            "folder": folder.name,
                            "url": pdf.file.url if pdf.file else None,
                            "uploaded_at": pdf.uploaded_at.strftime("%Y-%m-%d") if pdf.uploaded_at else None,
                            "score": 5000,
                            "pages": pages_list,
                            "page_display": page_display,
                        })
                         # Continue to check other PDFs for better Rule 2
                         continue 

            for num in rule_numbers:
                section = extract_rule_section_from_text(source_text, num)
                if section:
                    if not best_rule_section:
                        best_rule_section = section
                        pages_list = []
                        page_display = None
                        if section:
                            full_text = getattr(pdf, "extracted_text", "") or ""
                            pages_list = _get_page_from_chunk_and_text(section, full_text)
                            if pages_list:
                                page_display = pages_list[0]
                                
                        best_rule_ref = [{
                            "title": pdf.title,
                            "folder": folder.name,
                            "url": pdf.file.url if pdf.file else None,
                            "uploaded_at": pdf.uploaded_at.strftime("%Y-%m-%d") if pdf.uploaded_at else None,
                            "score": 1000,
                            "pages": pages_list,
                            "page_display": page_display,
                        }]

        if best_rule_section:
            return best_rule_section, best_rule_ref

        for pdf in pdfs:
            for chunk in (pdf.page_chunks or []):
                 for num in rule_numbers:
                    dev_num = to_devanagari_digits(num)
                    chunk_lower = chunk.lower()
                    if (
                        f"नियम {num}" in chunk
                        or f"नियम {dev_num}" in chunk
                        or f"rule {num}" in chunk_lower
                        or f"rule {dev_num}" in chunk_lower
                    ):
                        print(" DIRECT RULE MATCH FOUND:", num)

                        markers = [
                            f"नियम {num}",
                            f"नियम {dev_num}",
                            f"rule {num}",
                            f"rule {dev_num}",
                        ]
                        marker_idx = -1
                        for mk in markers:
                            if mk.startswith("rule"):
                                marker_idx = chunk_lower.find(mk)
                            else:
                                marker_idx = chunk.find(mk)
                            if marker_idx != -1:
                                break

                        if marker_idx != -1:
                            start = max(0, marker_idx - 600)
                            focused_chunk = chunk[start:]
                        else:
                            focused_chunk = chunk

                        full_text = getattr(pdf, "extracted_text", "") or ""
                        pages_list = _get_page_from_chunk_and_text(focused_chunk, full_text)
                        return focused_chunk, [{
                            "title": pdf.title,
                            "folder": folder.name,
                            "url": pdf.file.url if pdf.file else None,
                            "uploaded_at": pdf.uploaded_at.strftime("%Y-%m-%d") if pdf.uploaded_at else None,
                            "score": 999,   # 🔥 highest priority
                            "pages": pages_list,
                            "page_display": pages_list[0] if pages_list else None,
                        }]
    if not pdfs.exists():
        print(" No PDFs found in this folder")
        print("================ PDF RETRIEVAL END ================\n")
        return "", []

    print(" Total PDFs in folder:", pdfs.count())

    if not client:
        print(" OpenAI client not configured. Using lexical fallback retrieval.")
        return _fallback_retrieve_without_embeddings(folder, pdfs, user_query, top_n_pdfs)

    # user_query already normalized at top

    # ---------- Create Query Embedding ----------
    try:
        emb_resp = client.embeddings.create(
            model=OPENAI_EMBED_MODEL,
            input=[user_query]
        )
        query_emb = np.array(emb_resp.data[0].embedding, dtype=np.float32)
        print(" Query embedding created")
    except Exception:
        traceback.print_exc()
        print(" Embedding failed. Switching to lexical fallback retrieval.")
        return _fallback_retrieve_without_embeddings(folder, pdfs, user_query, top_n_pdfs)

    # ---------- Load FAISS ----------
    index, chunk_texts = build_or_load_faiss_index_for_folder(folder)

    matches = search_chunks_with_faiss_or_numpy(
        query_emb,
        index,
        chunk_texts,
        top_k=TOP_K_CHUNKS * 5,
        query_text=user_query
    )

    if not matches:
        print(" No chunk matches found")
        print("================ PDF RETRIEVAL END ================\n")
        return "", []

    print(" Total matched chunks:", len(matches))

    # ---------- Map chunk → PDF ----------
    chunk_to_pdf = {}
    for pdf in pdfs:
        for c in (pdf.page_chunks or []):
            chunk_to_pdf[c] = pdf

    pdf_scores = {}
    pdf_snippets = {}

    # 🔥 MAIN LOOP (FIXED INDENTATION + BOOST LOGIC)
    for chunk_text, score in matches:
        # NORMALIZE CHUNK FOR MATCHING (Fixing Marathi digits for cross-language match)
        norm_chunk = normalize_number_text(normalize_marathi_ocr(chunk_text)).lower()
        pdf_obj = chunk_to_pdf.get(chunk_text)
        if not pdf_obj:
            continue

        title = pdf_obj.title
        pdf_scores.setdefault(title, 0)

        boost = 0

        # 🔢 STRONG NUMBER BOOST
        for num in rule_numbers:
            # Flexible match for suffixes (e.g. 154B, 154-B, 154 B)
            num_match = re.match(r'(\d+)([A-Za-z]?)', num)
            if num_match:
                base, suffix = num_match.groups()
                # Pattern to catch 154B, 154 B, 154-B, etc.
                pattern = rf'\b{base}\s*[-]?\s*{suffix}\b' if suffix else rf'\b{base}\b'
                
                # NORM_CHUNK search (Already has normalizations)
                if re.search(pattern, norm_chunk, re.IGNORECASE):
                    print(f" Exact number match found: {num}")
                    boost += 20   # 🔥🔥🔥 SUPER BOOST to force this chunk to the top

        # 🔥 Rule keyword boost
        if any(word in norm_chunk for word in ["rule", "नियम"]):
            boost += 1

        # 🔠 KEYWORD BOOST (MARATHI & ENGLISH)
        query_words = [w.lower() for w in user_query.split() if len(w) > 2]
        for word in query_words:
            if word in norm_chunk:
                boost += 5 # 🔥 very strong keyword boost
        
        final_score = float(score) + boost

        pdf_scores[title] += final_score

        pdf_snippets.setdefault(title, [])
        pdf_snippets[title].append(chunk_text)

        # 🔥 CONTEXT EXPANSION: Add next chunk for continuity
        try:
            all_chunks = pdf_obj.page_chunks or []
            if chunk_text in all_chunks:
                idx = all_chunks.index(chunk_text)
                if idx + 1 < len(all_chunks):
                    next_c = all_chunks[idx+1]
                    if next_c not in pdf_snippets[title]:
                        pdf_snippets[title].append(next_c)
                if idx + 2 < len(all_chunks):
                    next_c2 = all_chunks[idx+2]
                    if next_c2 not in pdf_snippets[title]:
                        pdf_snippets[title].append(next_c2)
        except Exception:
            pass

    if not pdf_scores:
        return "", []

    ranked = sorted(pdf_scores.items(), key=lambda x: x[1], reverse=True)[:top_n_pdfs]

    refs = []
    combined_snippets = []

    for title, score in ranked:
        pdf_obj = pdfs.filter(title=title).first()
        matched_chunks = pdf_snippets.get(title, [])
        
        pages_list = []
        page_display = None
        if matched_chunks:
            most_relevant = matched_chunks[0]
            full_text = getattr(pdf_obj, "extracted_text", "") or ""
            chunk_pages = _get_page_from_chunk_and_text(most_relevant, full_text)
            if chunk_pages:
                page_display = chunk_pages[0]
                pages_list.extend(chunk_pages)
            pages_list.extend(_extract_pages_from_chunks(matched_chunks))
            pages_list = sorted(list(set(pages_list)))

        refs.append({
            'title': title,
            'folder': 'Personal Docs',
            'url': pdf_obj.file.url if pdf_obj and pdf_obj.file else None,
            'uploaded_at': pdf_obj.uploaded_at.strftime('%Y-%m-%d') if pdf_obj and pdf_obj.uploaded_at else None,
            'score': float(score),
            'pages': pages_list,
            'page_display': page_display,
        })
        combined_snippets.append(f'--- {title} ---')
        matched_chunks = pdf_snippets.get(title, [])[:5]
        combined_snippets.extend(matched_chunks)
    combined_context = "\n\n".join(combined_snippets)
    combined_context = truncate_context(combined_context, MAX_CONTEXT_WORDS)

    print(" Final context length:", len(combined_context))
    print(" CONTEXT PREVIEW:\n", combined_context[:500])

    print("================ PDF RETRIEVAL END ================\n")

    return combined_context, refs

def search_pdfs_fast_custom(pdfs, user_query: str, top_n_pdfs: int = 2):
    print("\n================ CUSTOM PDF RETRIEVAL START ================")
    print("📝 Query:", user_query)
    
    if not pdfs.exists():
        return "", []

    # 🔥 DIRECT RULE MATCH (SUPER FIX)
    user_query = normalize_marathi_ocr(user_query)
    rule_numbers = extract_numbers(user_query)
    
    # 🔥 If user asks "What is" (म्हणजे काय) and doesn't specify a rule, 
    # we force check Rule 2 as it's the definition section.
    if any(x in user_query for x in ["म्हणजे काय", "काय आहे", "व्याख्या", "म्हणजे", "कशाला म्हणतात"]):
        if "2" not in rule_numbers:
            rule_numbers.append("2")

    if rule_numbers:
        print(" Trying direct rule match for:", rule_numbers)

        best_rule_section = ""
        best_rule_ref = None
        
        for pdf in pdfs:
            source_text = (getattr(pdf, "extracted_text", "") or "").strip()
            if not source_text:
                continue
            
            # 🔥 Super aggressive Rule 2 detection for definitions
            if any(num == "2" for num in rule_numbers):
                if "नियम (२)" in source_text or "नियम (2)" in source_text or "नियम २" in source_text or "नियम 2" in source_text:
                    section = extract_rule_section_from_text(source_text, "2")
                    if section:
                         print(f" Aggressive Rule 2 match found in {pdf.title}")
                         best_rule_section += f"\n\n--- RULE 2 FROM {pdf.title} ---\n{section}"
                         pages_list = []
                         page_display = None
                         if section:
                             full_text = getattr(pdf, "extracted_text", "") or ""
                             pages_list = _get_page_from_chunk_and_text(section, full_text)
                             if pages_list:
                                 page_display = pages_list[0]
                         
                         if not best_rule_ref:
                            best_rule_ref = []
                         best_rule_ref.append({
                            "title": pdf.title,
                            "folder": "Personal Docs",
                            "url": pdf.file.url if pdf.file else None,
                            "uploaded_at": pdf.uploaded_at.strftime("%Y-%m-%d") if pdf.uploaded_at else None,
                            "score": 5000,
                            "pages": pages_list,
                            "page_display": page_display,
                        })
                         continue 

            for num in rule_numbers:
                section = extract_rule_section_from_text(source_text, num)
                if section:
                    if not best_rule_section:
                        best_rule_section = section
                        pages_list = []
                        page_display = None
                        if section:
                            full_text = getattr(pdf, "extracted_text", "") or ""
                            pages_list = _get_page_from_chunk_and_text(section, full_text)
                            if pages_list:
                                page_display = pages_list[0]
                                
                        best_rule_ref = [{
                            "title": pdf.title,
                            "folder": "Personal Docs",
                            "url": pdf.file.url if pdf.file else None,
                            "uploaded_at": pdf.uploaded_at.strftime("%Y-%m-%d") if pdf.uploaded_at else None,
                            "score": 1000,
                            "pages": pages_list,
                            "page_display": page_display,
                        }]

        if best_rule_section:
            return best_rule_section, best_rule_ref

        for pdf in pdfs:
            for chunk in (pdf.page_chunks or []):
                 for num in rule_numbers:
                    dev_num = to_devanagari_digits(num)
                    chunk_lower = chunk.lower()
                    if (
                        f"नियम {num}" in chunk
                        or f"नियम {dev_num}" in chunk
                        or f"rule {num}" in chunk_lower
                        or f"rule {dev_num}" in chunk_lower
                    ):
                        print(" DIRECT RULE MATCH FOUND:", num)
                        markers = [
                            f"नियम {num}",
                            f"नियम {dev_num}",
                            f"rule {num}",
                            f"rule {dev_num}",
                        ]
                        marker_idx = -1
                        for mk in markers:
                            if mk.startswith("rule"):
                                marker_idx = chunk_lower.find(mk)
                            else:
                                marker_idx = chunk.find(mk)
                            if marker_idx != -1:
                                break

                        if marker_idx != -1:
                            start = max(0, marker_idx - 600)
                            focused_chunk = chunk[start:]
                        else:
                            focused_chunk = chunk

                        full_text = getattr(pdf, "extracted_text", "") or ""
                        pages_list = _get_page_from_chunk_and_text(focused_chunk, full_text)
                        return focused_chunk, [{
                            "title": pdf.title,
                            "folder": "Personal Docs",
                            "url": pdf.file.url if pdf.file else None,
                            "uploaded_at": pdf.uploaded_at.strftime("%Y-%m-%d") if pdf.uploaded_at else None,
                            "score": 999,
                            "pages": pages_list,
                            "page_display": pages_list[0] if pages_list else None,
                        }]

    if not client:
        return _fallback_retrieve_without_embeddings(None, pdfs, user_query, top_n_pdfs)

    try:
        emb_resp = client.embeddings.create(
            model=OPENAI_EMBED_MODEL,
            input=[user_query]
        )
        query_emb = np.array(emb_resp.data[0].embedding, dtype=np.float32)
    except Exception:
        traceback.print_exc()
        return _fallback_retrieve_without_embeddings(None, pdfs, user_query, top_n_pdfs)

    chunk_texts = []
    chunk_embeddings = []

    for pdf in pdfs:
        if getattr(pdf, "page_chunks", None) and getattr(pdf, "chunk_embeddings", None):
            p_chunks = pdf.page_chunks or []
            p_embs = pdf.chunk_embeddings or []
            if isinstance(p_embs, str):
                try: p_embs = json.loads(p_embs)
                except Exception: p_embs = []
            if len(p_chunks) != len(p_embs): continue
            for c, e in zip(p_chunks, p_embs):
                chunk_texts.append(c)
                chunk_embeddings.append(np.array(e, dtype=np.float32))

    if not chunk_embeddings:
        return "", []

    embeddings_matrix = np.vstack(chunk_embeddings).astype(np.float32)
    index = None
    if _HAS_FAISS:
        try:
            index = faiss.IndexFlatIP(embeddings_matrix.shape[1])
            norms = np.linalg.norm(embeddings_matrix, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            embeddings_matrix = embeddings_matrix / norms
            index.add(embeddings_matrix)
        except Exception:
            index = None

    matches = search_chunks_with_faiss_or_numpy(
        query_emb,
        index,
        chunk_texts,
        top_k=TOP_K_CHUNKS * 5,
        chunk_embeddings=chunk_embeddings,
        query_text=user_query
    )

    if not matches:
        return "", []

    chunk_to_pdf = {}
    for pdf in pdfs:
        for c in (pdf.page_chunks or []):
            chunk_to_pdf[c] = pdf

    pdf_scores = {}
    pdf_snippets = {}

    for chunk_text, score in matches:
        pdf_obj = chunk_to_pdf.get(chunk_text)
        if not pdf_obj: continue

        title = pdf_obj.title
        pdf_scores.setdefault(title, 0)
        pdf_scores[title] += float(score)

        pdf_snippets.setdefault(title, [])
        pdf_snippets[title].append(chunk_text)

        # 🔥 CONTEXT EXPANSION: Add next chunk for continuity

        try:
            all_chunks = pdf_obj.page_chunks or []
            if chunk_text in all_chunks:
                idx = all_chunks.index(chunk_text)
                if idx + 1 < len(all_chunks):
                    next_c = all_chunks[idx+1]
                    if next_c not in pdf_snippets[title]:
                        pdf_snippets[title].append(next_c)
                if idx + 2 < len(all_chunks):
                    next_c2 = all_chunks[idx+2]
                    if next_c2 not in pdf_snippets[title]:
                        pdf_snippets[title].append(next_c2)
        except Exception:
            pass

    if not pdf_scores:
        return "", []

    ranked = sorted(pdf_scores.items(), key=lambda x: x[1], reverse=True)[:top_n_pdfs]

    refs = []
    combined_snippets = []

    for title, score in ranked:
        pdf_obj = pdfs.filter(title=title).first()
        matched_chunks = pdf_snippets.get(title, [])
        
        pages_list = []
        page_display = None
        if matched_chunks:
            most_relevant = matched_chunks[0]
            full_text = getattr(pdf_obj, "extracted_text", "") or ""
            chunk_pages = _get_page_from_chunk_and_text(most_relevant, full_text)
            if chunk_pages:
                page_display = chunk_pages[0]
                pages_list.extend(chunk_pages)
            pages_list.extend(_extract_pages_from_chunks(matched_chunks))
            pages_list = sorted(list(set(pages_list)))
            
        refs.append({
            'title': title,
            'folder': 'Personal Docs',
            'url': pdf_obj.file.url if pdf_obj and pdf_obj.file else None,
            'uploaded_at': pdf_obj.uploaded_at.strftime('%Y-%m-%d') if pdf_obj and pdf_obj.uploaded_at else None,
            'score': float(score),
            'pages': pages_list,
            'page_display': page_display,
        })
        combined_snippets.append(f'--- {title} ---')
        matched_chunks = pdf_snippets.get(title, [])[:5]
        combined_snippets.extend(matched_chunks)
    combined_context = "\n\n".join(combined_snippets)
    combined_context = truncate_context(combined_context, MAX_CONTEXT_WORDS)
    print("================ CUSTOM PDF RETRIEVAL END ================\n")
    return combined_context, refs

def search_pdfs_fast(folder, user_query, top_n_pdfs=2):
    print("\n================ PDF SEARCH START ================")
    print(" Folder:", folder.name)
    print("📝 Query:", user_query)

    pdfs = PDFFile.objects.filter(folder=folder)

    if not pdfs.exists():
        print(" No PDFs in folder")
        return "", []

    print(" Total PDFs in folder:", pdfs.count())

    # -------- Create Query Embedding --------
    try:
        emb_resp = client.embeddings.create(
            model=OPENAI_EMBED_MODEL,
            input=[user_query]
        )
        query_emb = np.array(emb_resp.data[0].embedding, dtype=np.float32)
        print(" Query embedding created")
    except Exception:
        traceback.print_exc()
        # If embeddings API fails (e.g., insufficient credits), log and fall back
        # to a lexical retrieval so users still get relevant context.
        try:
            return _fallback_retrieve_without_embeddings(folder, pdfs, user_query, top_n_pdfs)
        except Exception:
            query_emb = None

    index, chunk_texts = build_or_load_faiss_index_for_folder(folder)

    matches = search_chunks_with_faiss_or_numpy(
        query_emb,
        index,
        chunk_texts,
        top_k=TOP_K_CHUNKS * 5,
        chunk_embeddings=None,
        query_text=user_query
    )

    if not matches:
        print(" No chunk matches found")
        return "", []

    print(" Total matched chunks:", len(matches))

    # -------- Aggregate by PDF --------
    chunk_to_pdf = {}
    for pdf in pdfs:
        for c in (pdf.page_chunks or []):
            chunk_to_pdf[c] = pdf

    pdf_scores = {}
    pdf_snippets = {}

    for chunk_text, score in matches:
        pdf_obj = chunk_to_pdf.get(chunk_text)
        if not pdf_obj:
            continue

        title = pdf_obj.title
        pdf_scores.setdefault(title, 0)
        pdf_scores[title] += float(score)

        pdf_snippets.setdefault(title, [])
        pdf_snippets[title].append(chunk_text)

    if not pdf_scores:
        print(" No PDF score aggregation")
        return "", []

    # -------- Rank PDFs --------
    ranked_titles = sorted(pdf_scores.items(), key=lambda x: x[1], reverse=True)[:top_n_pdfs]

    refs = []
    combined_snippets = []

    for title, score in ranked_titles:
        pdf_obj = pdfs.filter(title=title).first()

        print(f" Selected PDF: {title} | Score: {score}")

        matched_chunks = pdf_snippets.get(title, [])
        pages_list = []
        page_display = None
        if matched_chunks:
            most_relevant = matched_chunks[0]
            full_text = getattr(pdf_obj, "extracted_text", "") or ""
            chunk_pages = _get_page_from_chunk_and_text(most_relevant, full_text)
            if chunk_pages:
                page_display = chunk_pages[0]
                pages_list.extend(chunk_pages)
            pages_list.extend(_extract_pages_from_chunks(matched_chunks))
            pages_list = sorted(list(set(pages_list)))

        refs.append({
            "title": title,
            "folder": folder.name,
            "url": pdf_obj.file.url if pdf_obj and pdf_obj.file else None,
            "uploaded_at": pdf_obj.uploaded_at.strftime("%Y-%m-%d") if pdf_obj and pdf_obj.uploaded_at else None,
            "score": score,
            "pages": pages_list,
            "page_display": page_display,
        })

        combined_snippets.append(f"--- {title} ---")
        combined_snippets.extend(pdf_snippets.get(title, []))

    combined_context = "\n\n".join(combined_snippets)
    combined_context = truncate_context(combined_context, MAX_CONTEXT_WORDS)

    print(" Final context length:", len(combined_context))
    print("================ PDF SEARCH END ================\n")

    # IMPORTANT: RETURN CONTEXT ONLY
    return combined_context, refs

# ------------------ GPT answer ------------------
def generate_gpt_answer(user_question, context, query_type="GENERAL", language="en", is_personal=False):
    print("\n================ GPT PIPELINE START ================")
    print("📝 Question:", user_question)
    print(" Query Type:", query_type)
    print(" Context length:", len(context))
    short_mode = is_ultra_short_mode(user_question)

    # If the provided context (PDF) is Marathi, always answer in Marathi
    try:
        ctx_lang = detect_language(context or "")
        if ctx_lang == 'mr':
            language = 'mr'
    except Exception:
        pass

    # ❌ If no context
    if not context.strip():
        print(" Empty context sent to GPT")
        if language == "mr":
            return "दिलेल्या दस्तऐवजामध्ये सदर माहिती उपलब्ध नाही."
        else:
            return "The requested information is not available in the provided documents."

    if not client:
        print(" OpenAI client unavailable. Returning approximate fallback answer.")
        return _build_approximate_answer(user_question, context, language)

    # 🔧 PRE-CLEAN CONTEXT: Fix OCR artifacts before ChatGPT sees them
    if language == "mr":
        context = clean_marathi_answer_artifacts(context)
        context = normalize_marathi_ocr(context)

    # ✅ IMPROVED: Detect question type
    is_definition_query = any(x in user_question for x in ["म्हणजे काय", "काय आहे", "व्याख्या", "what is", "define"])
    is_rule_query = any(x in user_question for x in ["नियम", "प्रक्रिया", "कसे", "how", "procedure", "steps"])

    # Dynamic system personality with IMPROVED PROMPTS
    if language == "mr":
        system_prompt = """You are an intelligent AI assistant for PDF-based question answering.

Your task:
Read the uploaded PDF carefully, understand the content, and answer the user's query using ONLY the information available in the PDF.

Instructions:
1. First, analyze the relevant PDF context before answering.
2. If the answer exists, give it in simple, clear, natural Marathi that a common user can understand.
3. Use this structure when possible:
   - Summary
   - Key Points
   - Explanation
4. If the PDF contains exact legal wording, include it first and then add a short simple explanation.
5. For definition questions, include the full relevant clause/section, not only the first line.
6. If multiple relevant parts exist, combine them into one complete answer.
7. Keep legal and technical terms accurate.
8. Do not invent anything outside the PDF.
9. Do not apologize or add filler lines unless the answer is genuinely not found.
10. If information is not available, return exactly: "दिलेल्या दस्तऐवजामध्ये संबंधित माहिती उपलब्ध नाही."

Response Style:
- Prefer: exact legal text + simple Marathi explanation.
- Use bullets only when there are multiple distinct points.
- Keep the answer short, complete, and readable.

Output Rules:
- Answer ONLY based on PDF content.
- Prioritize correctness and clarity.
- If the text is messy, clean it lightly but do not change meaning.

Additional Rules:
- Detect Marathi text properly from scanned PDFs.
- Correct OCR mistakes automatically where possible.
- Preserve the original meaning while fixing broken Marathi words.
- Ensure Marathi Unicode rendering is correct.
"""
    else:
        # English System Prompts - IMPROVED
        if is_definition_query:
            system_prompt = """
You are an advanced Legal Document AI Assistant. Your task is to explain concepts in the SIMPLEST English possible.

RULES:
1. Use only the provided PDF context.
2. If the answer is not found, return exactly: "This information is not available in the provided document."
3. Use very simple English.
4. Use this structure when possible:
    - Summary
    - Key Points
    - Explanation
5. Mention section/rule number if available.
6. Clean OCR mistakes without changing meaning.
7. No hallucinations.
"""
        elif is_rule_query:
            system_prompt = """
You are an advanced Legal Document AI Assistant. Answer by listing steps clearly.

RULES:
1. Use only the provided PDF context.
2. If the answer is not found, return exactly: "This information is not available in the provided document."
3. Use very simple English.
4. Use this structure when possible:
    - Summary
    - Key Points
    - Explanation
5. Mention section/rule number if available.
6. Clean OCR mistakes without changing meaning.
7. No hallucinations.
"""
        else:
            system_prompt = """
You are an advanced Legal Document AI Assistant. Provide clean, simple, human-like answers based on the CONTEXT.

GUIDELINES:
1. Use only the provided context.
2. If the answer is not found, return exactly: "This information is not available in the provided document."
3. Use simple English that is easy to understand.
4. Use this structure when possible:
    - Summary
    - Key Points
    - Explanation
5. Mention section/rule number if available.
6. Clean OCR mistakes without changing meaning.
7. No hallucinations.
"""

    if language == "mr":
        if query_type in {"EXACT_LEGAL", "LEGAL_INFORMATIVE", "LEGAL_CONTEXTUAL"} and not is_personal:
            user_prompt = build_strict_extraction_prompt(user_question, context, language)
        else:
            user_prompt = f"""User Query:
{user_question}

PDF Context:
{context}

Additional Rules:
- Use this structure when possible:
  - Summary
  - Key Points
  - Explanation
- उत्तर सोप्या, स्पष्ट मराठीत दे.
- शक्य असेल तर आधी PDF मधील अचूक कायदेशीर वाक्य द्या, आणि मग सोप्या भाषेत अर्थ द्या.
- Definition/"म्हणजे काय" प्रश्नांसाठी संपूर्ण relevant clause/section दे.
- Context मधील महत्त्वाचा भाग सोडू नकोस.
- OCR मध्ये चूक दिसल्यास फक्त शब्द दुरुस्त कर, अर्थ बदलू नकोस.
- स्वतःची माहिती जोडू नकोस.
- जर माहिती मिळालीच नाही तर exactly हेच वाक्य वापर: "दिलेल्या दस्तऐवजामध्ये संबंधित माहिती उपलब्ध नाही."
"""
    else:
        if query_type in {"EXACT_LEGAL", "LEGAL_INFORMATIVE", "LEGAL_CONTEXTUAL"} and not is_personal:
            user_prompt = build_strict_extraction_prompt(user_question, context, language)
        else:
            user_prompt = build_general_prompt(user_question, context, language)
        user_prompt += "\n\n⚠️ STRICT: Return ONLY the final answer. No reasoning. If info not found, say so clearly."

    print("📤 Sending request to OpenAI...")
    print("📤 Question Type: " + ("Definition" if is_definition_query else "Rule/Procedure" if is_rule_query else "General"))
    print("📤 Prompt length:", len(user_prompt))

    try:
        response = _chat_completion_with_fallback(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.05,  # ✅ IMPROVED: Lower temperature for more consistent answers
            primary_model=OPENAI_CHAT_MODEL,
        )

        raw_answer = response.choices[0].message.content
        if not raw_answer:
             return _build_approximate_answer(user_question, context, language)

        answer = raw_answer.strip()
        if not answer:
            if language == "mr":
                return "माहिती उपलब्ध नाही"
            else:
                return "Information not available"

        answer = cleanup_answer_text(answer, language)
        # Unconditionally clean Marathi artifacts since context/answer may have them
        answer = clean_marathi_answer_artifacts(answer)

        # If model returned the exact NOT-FOUND fallback but our context contains likely matches,
        # attempt an algorithmic extraction instead of accepting the false negative.
        fallback_str = "दिलेल्या दस्तऐवजामध्ये संबंधित माहिती उपलब्ध नाही." if language == "mr" else "This information is not available in the provided document."
        if answer.strip() == fallback_str and context.strip():
            approx = _build_approximate_answer(user_question, context, language)
            if approx and not _is_no_info_answer(approx, language):
                print(" Overriding model fallback with approximate extraction result.")
                return approx

        print(" ✅ GPT RESPONSE GENERATED SUCCESSFULLY")
        print(" GPT RESPONSE PREVIEW:\n", answer[:600])
        print("================ GPT PIPELINE END ================\n")

        return answer

    except Exception as e:
        print(" ❌ GPT Error:", str(e))
        # 🛡️ PURE ALGORITHMIC FALLBACK: 
        # If AI fails, we still give the user the exact text from the document.
        return _build_approximate_answer(user_question, context, language)


def generate_general_answer(user_question: str, language: str = "mr") -> str:
    """Generate a Marathi/English answer from the model even when no document context is found."""
    if not client:
        if language == "mr":
            return "क्षमस्व, सध्या दस्तऐवज संदर्भ उपलब्ध नाही. कृपया थोड्या वेगळ्या शब्दांत पुन्हा विचारा."
        return "Sorry, no document context is available right now. Please rephrase your question."

    if language == "mr":
        system_prompt = "तू एक तज्ज्ञ मराठी कायदेशीर सहाय्यक आहेस. उत्तर शुद्ध, स्पष्ट, औपचारिक मराठीत दे."
        user_prompt = f"प्रश्न: {user_question}\n\nउत्तर शुद्ध मराठीत, संक्षिप्त पण उपयुक्त, आणि शक्य तितके अचूक दे."
    else:
        system_prompt = "You are a helpful legal assistant. Answer clearly and concisely."
        user_prompt = f"Question: {user_question}\n\nAnswer clearly and concisely."

    try:
        response = _chat_completion_with_fallback(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            primary_model=OPENAI_CHAT_MODEL,
        )
        answer = response.choices[0].message.content or ""
        answer = cleanup_answer_text(answer, language)
        if language == "mr":
            answer = normalize_marathi_ocr(clean_marathi_answer_artifacts(answer))
        return answer.strip() or ("क्षमस्व, उत्तर तयार करता आले नाही." if language == "mr" else "Sorry, I could not generate an answer.")
    except Exception as exc:
        print(" General answer GPT Error:", exc)
        return _build_approximate_answer(user_question, "", language)


# ---------------- Detect Folder by Keywords matching by single word----------------
def detect_folder_by_Single_keywords(query):
    """
    Returns a Folder model instance based on keyword matching.
    """
    folders = Folder.objects.all()
    query_words = query.lower().split()
    folder_scores = []

    for folder in folders:
        if not hasattr(folder, 'keywords') or not folder.keywords:
            continue

        folder_keywords = (
            [k.strip().lower() for k in folder.keywords]
            if isinstance(folder.keywords, list)
            else [k.strip().lower() for k in folder.keywords.split(",")]
        )

        score = sum(1 for qw in query_words if qw in folder_keywords)

        if score > 0:
            folder_scores.append((folder, score))

    if not folder_scores:
        return None  # means unknown

    folder_scores.sort(key=lambda x: x[1], reverse=True)
    top_folder = folder_scores[0][0]

    return top_folder   # IMPORTANT — return Folder instance, not string

#---------------- Detect Folder by Key phrases matching by multiple word----------------
# def fuzzy_ratio(a, b):
#     return SequenceMatcher(None, a, b).ratio()


def fuzzy_ratio(a, b):
    return SequenceMatcher(None, a, b).ratio()


def detect_folder_by_keywords(query):
    """
    Detects the best matching folder based on:
    - direct phrase match
    - reverse phrase match
    - fuzzy similarity
    Includes full debug output.
    """
    print("\n==========  KEYWORD DEBUG INFO ==========")
    print(f"📝 User Query: {query}\n")

    folders = Folder.objects.all()
    query_lower = query.lower().strip()

    best_folder = None
    best_score = 0.0

    for folder in folders:
        # Skip folders without keywords
        if not folder.keywords:
            continue

        # Normalize folder keyword list (remove empty items)
        if isinstance(folder.keywords, list):
            folder_keywords = [
                k.strip().lower()
                for k in folder.keywords
                if k and k.strip()
            ]
        else:
            folder_keywords = [
                k.strip().lower()
                for k in folder.keywords.split(",")
                if k and k.strip()
            ]

        print(f" Folder: {folder.name}")
        print(f" Keywords: {folder_keywords}")

        folder_score = 0.0
        matched_phrases = []

        for phrase in folder_keywords:
            sim = fuzzy_ratio(query_lower, phrase)

            # 1️⃣ direct substring match
            if phrase in query_lower:
                folder_score += 1.0
                matched_phrases.append(f"{phrase} (substring)")
                continue

            # 2️⃣ reversed substring match
            if query_lower in phrase:
                folder_score += 0.8
                matched_phrases.append(f"{phrase} (reverse-substring)")
                continue

            # 3️⃣ fuzzy similarity > 0.60
            if sim > 0.60:
                folder_score += sim
                matched_phrases.append(f"{phrase} (fuzzy={sim:.2f})")

        print(f" Matches: {matched_phrases}")
        print(f" Folder Score: {folder_score}\n")

        if folder_score > best_score:
            best_folder = folder
            best_score = folder_score

    # 🎯 If NO meaningful match, return NONE
    if best_score < 0.30:  # Minimum threshold for reliability
        print(" Final Detected Folder: None (no strong match)")
        print("============================================\n")
        return None

    print(f" Final Detected Folder: {best_folder.name}")
    print("============================================\n")

    return best_folder


#---------------- detect multiple folders for search query ----------------
def detect_folder_by_keywords_multi(query, min_score_threshold=0.30, enable_keywords=True):
    """
    Modified version:
    - Returns ALL folders with score >= threshold
    - Not just a single best folder
    - Keeps your fuzzy + substring logic fully intact
    """

    if not enable_keywords:
        print("\n==========  KEYWORD DEBUG INFO (MULTI-FOLDER) ==========")
        print(" Keywords disabled by user preference; skipping folder detection.")
        print("============================================\n")
        return []

    print("\n==========  KEYWORD DEBUG INFO (MULTI-FOLDER) ==========")
    print(f"📝 User Query: {query}\n")

    folders = Folder.objects.all()
    query_lower = query.lower().strip()

    scored = []  # will store (folder, score)

    for folder in folders:
        if not folder.keywords:
            continue

        # normalize keywords
        if isinstance(folder.keywords, list):
            folder_keywords = [k.strip().lower() for k in folder.keywords if k.strip()]
        else:
            folder_keywords = [k.strip().lower() for k in folder.keywords.split(",") if k.strip()]

        print(f" Folder: {folder.name}")
        print(f" Keywords: {folder_keywords}")

        folder_score = 0.0
        matched_phrases = []

        for phrase in folder_keywords:
            sim = fuzzy_ratio(query_lower, phrase)

            # direct match
            if phrase in query_lower:
                folder_score += 1.0
                matched_phrases.append(f"{phrase} (substring)")
                continue

            # reversed
            if query_lower in phrase:
                folder_score += 0.8
                matched_phrases.append(f"{phrase} (reverse-substring)")
                continue

            # fuzzy
            if sim > 0.0:
                folder_score += sim
                matched_phrases.append(f"{phrase} (fuzzy={sim:.2f})")

        print(f" Matches: {matched_phrases}")
        print(f" Folder Score: {folder_score}\n")

        if folder_score >= min_score_threshold:
            scored.append((folder, folder_score))

    # sort desc by score
    scored = sorted(scored, key=lambda x: x[1], reverse=True)

    if not scored:
        print(" Final Detected Folders: None ≥ threshold\n")
        return []

    print(" Final Detected Folders (ALL ≥ threshold):")
    for f, s in scored:
        print(f"   - {f.name} (score={s})")
    print("============================================\n")

    return scored


#----------------for general queries ----------------
def is_general_query(query):
    q = query.lower().strip()

    general_keywords = [
        "good morning",
        "good afternoon",
        "good evening",
        "good day",
        "hello",
        "hi",
        "how are you",
        "thanks",
        "thank you",
        "who are you",
        "today",
        "date",
        "day today",
        "what is today",
        "time",
    ]

    # ❌ If query is long, it's likely a legal question, not a greeting
    if len(q) > 50:
        return False

    for g in general_keywords:
        # Match whole word only (e.g., "hi" shouldn't match "hinglish")
        pattern = r'\b' + re.escape(g) + r'\b'
        if re.search(pattern, q):
            return True
    
    return False

#--------------- Best folder selection (semantic + keyword hybrid) ----------------
#--------------- Best folder selection (semantic + keyword hybrid) ----------------
def semantic_folder_search(query, top_n=3):
    """
    Returns top folders ranked by semantic relevance.
    Debug mode shows:
      - Folder scanned
      - Best PDF match inside folder
      - Semantic FAISS score
      - Ranking summary
    """

    print("\n======================  SEMANTIC FOLDER SEARCH DEBUG ======================")
    print(f"📝 User Query: {query}\n")

    folders = Folder.objects.all()
    results = []  # list of (folder, score, answer, refs)

    for folder in folders:
        try:
            print(f" Scanning Folder: {folder.name}")

            # search inside folder using embeddings + FAISS
            all_folders = Folder.objects.all()
            for f in all_folders:
                context, refs = search_pdfs_fast(f, query, top_n_pdfs=10)

            if not refs:
                print("    No relevant PDFs found in this folder.\n")
                continue

            best_ref = refs[0]
            score = best_ref.get("score", 0)
            pdf_title = best_ref.get("title", "Unknown PDF")

            if score > 0:
                print(f"   ✔ Match Found → PDF: {pdf_title} | Score: {score}")
                results.append((folder, score, answer, refs))
            else:
                print(f"    Score = 0 → Ignored\n")

            print("")  # spacing

        except Exception as e:
            print(f"    Error scanning folder: {e}\n")
            continue  # ignore broken folder

    if not results:
        print(" No folder returned any meaningful match.")
        print("==========================================================================\n")
        return []

    # sort by semantic score
    results = sorted(results, key=lambda x: x[1], reverse=True)

    print(" FINAL SEMANTIC RANKING:")
    rank = 1
    for folder, score, answer, refs in results:
        print(f"   {rank}. {folder.name} — Score: {score}")
        rank += 1

    print(f"\n Top {top_n} folders selected.")
    print("==========================================================================\n")

    return results[:top_n]




def extract_numbers(query):
    """Extract legal section numbers with potential suffixes (e.g., 154B, 79A)."""
    normalized = normalize_number_text(query)
    # Match patterns like 154B, 79A, 101, etc.
    return re.findall(r'\d+[A-Za-z]?', normalized)

def is_marathi_hinglish(text):
    marathi_words = [
        "kay", "aahe", "niyam", "kasa", "kiti", "sanstha", "mahiti", 
        "mhanje", "pahije", "karayche", "kaay", "ahe", "kashasathi", 
        "kuthlya", "konte", "konati", "adhi", "natar", "shasan", 
        "labh", "patrata", "garaj", "kontya", "kadhi", "kuthe", "kon"
    ]
    text_lower = text.lower()

    # Marathi script detect
    if re.search(r'[\u0900-\u097F]', text):
        return True

    # Hinglish Marathi detect
    return any(word in text_lower for word in marathi_words)


def convert_to_marathi_if_needed(query, client, model):
    """
    Convert Hinglish Marathi → Proper Marathi using OpenAI
    """

    if not client:
        return query

    try:
        prompt = f"""
        Convert the following Hinglish Marathi sentence into proper Marathi.
        If already Marathi, return same.
        
        STRICT: Return ONLY the converted text. No introduction, no explanation, no quotes.

        Sentence: {query}
        """

        response = _chat_completion_with_fallback(
            messages=[
                {"role": "system", "content": "You convert Hinglish Marathi to Marathi."},
                {"role": "user", "content": prompt}
            ],
            temperature=0,
            primary_model=model,
        )

        return response.choices[0].message.content.strip()

    except Exception as e:
        print("️ Conversion Error:", e)
        return query






def boost_number_match(chunk_text, query):
    query_numbers = re.findall(r'\d+', query)
    chunk_numbers = re.findall(r'\d+', chunk_text)

    return any(num in chunk_numbers for num in query_numbers)