from django.contrib.auth.models import AbstractUser
from django.db import models
from django.conf import settings

# ---------------- Custom User ----------------
class CustomUser(AbstractUser):
    """
    Extended user model to support role-based access control (RBAC) and department mapping.
    Roles include SuperAdmin, Admin, and User.
    """
    ROLE_CHOICES = (
        ('superadmin', 'SuperAdmin'),
        ('admin', 'Admin'),
        ('user', 'User'),
    )
    role = models.CharField(max_length=20, choices=ROLE_CHOICES)
    department = models.CharField(max_length=100, blank=True, null=True)

# ---------------- Folder ----------------
class Folder(models.Model):
    """
    Represents a logical grouping/directory for storing PDF documents.
    Used for organizational structure and localized search scopes.
    """
    name = models.CharField(max_length=200, unique=True)
    created_by = models.ForeignKey(CustomUser, null=False, blank=False, on_delete=models.CASCADE)
    created_at = models.DateTimeField(auto_now_add=True)
    
    # Stores folder-level extracted keywords to speed up search routing
    keywords = models.JSONField(default=list, blank=True)

    class Meta:
        ordering = ["name"]

    def __str__(self):
        return self.name


def pdf_upload_path(instance, filename):
    """Dynamically routes uploaded PDFs based on the user's role."""
    if instance.uploaded_by and instance.uploaded_by.role in ['admin', 'superadmin']:
        return f'pdfs/{filename}'
    return f'user_pdfs/{instance.uploaded_by.username}/{filename}'

# ---------------- PDF File ----------------
class PDFFile(models.Model):
    """
    Core model representing an uploaded legal document/PDF.
    Stores metadata, raw text, and vector embeddings for semantic search.
    """
    title = models.CharField(max_length=200)
    file = models.FileField(upload_to=pdf_upload_path)
    
    # NLP and Search fields
    extracted_text = models.TextField(null=True, blank=True)         
    page_chunks = models.JSONField(default=list, blank=True)         # Stores chunked text for context limits
    chunk_embeddings = models.JSONField(default=list, blank=True)    # Stores OpenAI embeddings
    keywords = models.JSONField(default=list, blank=True)            # Key phrases for exact matching
    text_content = models.TextField(blank=True, default="")          # Fallback plain text

    uploaded_by = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="uploaded_pdfs"
    )
    uploaded_at = models.DateTimeField(auto_now_add=True)
    folder = models.ForeignKey(
        "Folder", on_delete=models.CASCADE, related_name="files", null=True, blank=True
    )
    
    # SHA256 file hash to prevent duplicate document uploads
    file_hash = models.CharField(max_length=64, blank=True, null=True, db_index=True)

    def delete(self, *args, **kwargs):
        """
        Ensure the physical file is deleted from local storage when 
        the database entry is removed to prevent orphaned files.
        """
        if self.file:
            try:
                self.file.delete(save=False)
            except Exception:
                pass
        super().delete(*args, **kwargs)

    def __str__(self):
        return f"{self.title} (Folder: {self.folder.name if self.folder else 'No Folder'})"


# ---------------- Analytics / Search History ----------------
class UserSearchHistory(models.Model):
    """
    Logs user search queries for analytical tracking and future NLP query improvements.
    Records language, matched scope, and flag risks.
    """
    user = models.ForeignKey(settings.AUTH_USER_MODEL, null=True, blank=True, on_delete=models.SET_NULL)
    query_text = models.CharField(max_length=500)
    detected_language = models.CharField(max_length=10)
    matched_folder = models.CharField(max_length=100, blank=True, null=True)
    risk_flags_detected = models.JSONField(default=list, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Query: {self.query_text[:50]} ({self.created_at.strftime('%Y-%m-%d')})"
