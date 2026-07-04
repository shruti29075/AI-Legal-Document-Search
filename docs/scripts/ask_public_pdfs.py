import os
import sys
import django

# Ensure UTF-8 output
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

# Add project path like manage.py does
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'searchsuite'))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'settings')
django.setup()

from searchapp.models import PDFFile
from searchapp.utils import search_pdfs_fast_custom, normalize_marathi_ocr, generate_gpt_answer


def ask_public(question: str, top_n_pdfs: int = 5):
    if not question or not question.strip():
        print("प्रश्न द्या (मराठीत). Example: 'नियम २ काय आहे?'")
        return

    question = question.strip()
    print(f"\n📝 प्रश्न: {question}\n")

    public_pdfs = PDFFile.objects.filter(file__startswith='pdfs/')
    if not public_pdfs.exists():
        print("कोणतीही सार्वजनिक PDF (media/pdfs/) सापडली नाही.")
        return

    context, refs = search_pdfs_fast_custom(public_pdfs, question, top_n_pdfs=top_n_pdfs)
    if not context or not context.strip():
        print("संदर्भासाठी सार्वजनिक PDF मध्ये संबंधित माहिती आढळली नाही.")
        return

    # Detect output language by inspecting context (function generate_gpt_answer handles it)
    # Normalize context minimally
    ctx = normalize_marathi_ocr(context)

    answer = generate_gpt_answer(
        user_question=question,
        context=ctx,
        query_type="GENERAL",
        language='mr'
    )

    print("--- उत्तर (AI/काढलेले) ---\n")
    print(answer)
    print("\n--- संदर्भ (References) ---\n")
    for i, r in enumerate(refs[:top_n_pdfs], start=1):
        title = r.get('title')
        pages = r.get('pages') or []
        url = r.get('url') or ''
        print(f"{i}. {title} | पृष्ठे: {pages} | URL: {url}")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python scripts/ask_public_pdfs.py 'तुमचा प्रश्न'")
        sys.exit(1)
    q = sys.argv[1]
    ask_public(q)
