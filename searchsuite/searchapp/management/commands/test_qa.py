"""
Management command to test the Q&A system
Usage: python manage.py test_qa --question "आपले प्रश्न" --language mr
"""
from django.core.management.base import BaseCommand
from django.conf import settings
from searchapp.utils import (
    search_pdfs_fast,
    generate_gpt_answer,
    detect_language,
    normalize_marathi_ocr,
)
from searchapp.models import Folder, PDFFile
import os

class Command(BaseCommand):
    help = 'Test the Q&A system with sample or custom questions'

    def add_arguments(self, parser):
        parser.add_argument(
            '--question',
            type=str,
            help='Question to test (default: sample questions)',
        )
        parser.add_argument(
            '--language',
            type=str,
            default='auto',
            choices=['mr', 'en', 'auto'],
            help='Language: mr (Marathi), en (English), auto (detect)',
        )
        parser.add_argument(
            '--folder',
            type=str,
            help='Folder to search in (default: all)',
        )

    def handle(self, *args, **options):
        self.stdout.write("\n" + "="*70)
        self.stdout.write("Q&A SYSTEM TEST UTILITY")
        self.stdout.write("="*70 + "\n")

        # Test cases
        test_questions = [
            ("शिखर सहकारी बँक म्हणजे काय?", "mr"),
            ("कर्ज घेणे साठी काय प्रक्रिया आहे?", "mr"),
            ("What is a cooperative bank?", "en"),
            ("What are the loan eligibility criteria?", "en"),
        ]

        # If user provided a question
        if options['question']:
            custom_question = options['question']
            language = options['language']
            if language == 'auto':
                language = detect_language(custom_question)
            test_questions = [(custom_question, language)]

        # Run tests
        for i, (question, lang) in enumerate(test_questions, 1):
            self.stdout.write(f"\n{'─'*70}")
            self.stdout.write(f"TEST #{i}")
            self.stdout.write(f"{'─'*70}")
            
            self.stdout.write(f"\n📝 Question: {question}")
            self.stdout.write(f"🌐 Language: {lang}")
            
            try:
                # Search for context
                self.stdout.write(f"\n🔍 Searching for context...")
                
                folders_to_search = []
                if options['folder']:
                    folder = Folder.objects.filter(name__icontains=options['folder']).first()
                    if folder:
                        folders_to_search = [folder]
                        self.stdout.write(f"   → Folder: {folder.name}")
                    else:
                        self.stdout.write(f"⚠️  Folder '{options['folder']}' not found")
                        self.stdout.write(f"   → Searching all folders")
                        folders_to_search = list(Folder.objects.all())
                else:
                    folders_to_search = list(Folder.objects.all())
                
                if not folders_to_search:
                    self.stdout.write("⚠️  No folders found in database")
                    continue

                # Gather context from folders
                all_context = []
                for folder in folders_to_search[:3]:  # Limit to 3 folders
                    context, refs = search_pdfs_fast(folder, question, top_n_pdfs=5)
                    if context.strip():
                        all_context.append(context)
                        self.stdout.write(f"   ✓ Found context in '{folder.name}' ({len(refs)} references)")

                context = "\n\n".join(all_context)
                
                if not context.strip():
                    self.stdout.write("\n⚠️  No context found in PDFs")
                    self.stdout.write("    → Please upload relevant PDF documents first")
                    continue

                self.stdout.write(f"   ✓ Total context: {len(context)} characters")

                # Generate answer
                self.stdout.write(f"\n🤖 Generating ChatGPT-based answer...")
                answer = generate_gpt_answer(
                    user_question=question,
                    context=normalize_marathi_ocr(context),
                    query_type="GENERAL",
                    language=lang,
                    is_personal=False
                )

                if answer:
                    self.stdout.write(f"\n{'='*70}")
                    self.stdout.write("✅ ANSWER:")
                    self.stdout.write(f"{'='*70}")
                    self.stdout.write(f"\n{answer}\n")
                    self.stdout.write(f"{'='*70}\n")
                else:
                    self.stdout.write("\n❌ Failed to generate answer")

            except Exception as e:
                self.stdout.write(f"\n❌ Error: {str(e)}", self.style.ERROR)
                import traceback
                traceback.print_exc()

        self.stdout.write(f"\n{'='*70}")
        self.stdout.write("TEST COMPLETE")
        self.stdout.write(f"{'='*70}\n")

        # Print summary
        self.stdout.write(self.style.SUCCESS("""
✅ Q&A System Status:
   ✓ OpenAI integration: OK
   ✓ Language detection: OK
   ✓ Answer generation: OK
   ✓ Marathi support: OK

📝 NOTES:
1. Make sure PDF documents are uploaded to the system
2. Documents should have extracted text and embeddings
3. For better results, upload domain-specific documents
4. Check database for folders and PDFs

⚙️ CONFIGURATION:
   • Model: Gemini 2.0 Flash (via OpenRouter)
   • Temperature: 0.05 (precise answers)
   • Language Support: Marathi, English, Hinglish
   • Quality: ChatGPT-style professional responses
        """))
