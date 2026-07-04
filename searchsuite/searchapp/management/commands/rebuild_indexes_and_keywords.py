from django.core.management.base import BaseCommand
from searchapp.models import PDFFile
from searchapp.utils import (
    precompute_pdf_embeddings,
    suggest_keywords_from_text,
    normalize_marathi_ocr,
)


class Command(BaseCommand):
    help = 'Recompute embeddings/page chunks for all PDFs and extract normalized keywords.'

    def add_arguments(self, parser):
        parser.add_argument('--max-chars', type=int, default=50000, help='Max chars to use for keyword extraction')
        parser.add_argument('--top-n', type=int, default=6, help='Number of suggested keywords to store')

    def handle(self, *args, **options):
        max_chars = options.get('max_chars', 50000)
        top_n = options.get('top_n', 6)

        pdfs = PDFFile.objects.all()
        total = pdfs.count()
        self.stdout.write(self.style.NOTICE(f'Found {total} PDFs.'))

        processed = 0
        errors = 0

        for pdf in pdfs:
            try:
                self.stdout.write(f'Processing: {pdf.title} (id={pdf.id})')

                # Recompute extraction, chunks, embeddings, and rebuild folder index
                precompute_pdf_embeddings(pdf)

                # Ensure we use the freshly saved extracted_text
                extracted = (pdf.extracted_text or pdf.text_content or '')[:max_chars]
                if not extracted:
                    self.stdout.write(self.style.WARNING('  No extracted text available; skipping keyword extraction.'))
                else:
                    keywords = suggest_keywords_from_text(extracted, top_n=top_n)
                    # Normalize keywords to remove OCR noise
                    keywords = [normalize_marathi_ocr(k).strip() for k in keywords if k and k.strip()]
                    pdf.keywords = keywords
                    pdf.save(update_fields=['keywords'])
                    self.stdout.write(self.style.SUCCESS(f'  Saved {len(keywords)} keywords'))

                processed += 1

            except Exception as exc:
                errors += 1
                self.stdout.write(self.style.ERROR(f'  Error processing {pdf.title}: {exc}'))

        self.stdout.write(self.style.SUCCESS(f'Completed: {processed} processed, {errors} errors.'))
