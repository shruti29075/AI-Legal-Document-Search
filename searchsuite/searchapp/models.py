from django.contrib.auth.models import AbstractUser
from django.db import models
from django.conf import settings

# ---------------- Custom User ----------------
class CustomUser(AbstractUser):
    ROLE_CHOICES = (
        ('superadmin', 'SuperAdmin'),
        ('admin', 'Admin'),
        ('user', 'User'),
    )
    role = models.CharField(max_length=20, choices=ROLE_CHOICES)
    department = models.CharField(max_length=100, blank=True, null=True)

# ---------------- Folder ----------------
from django.db import models

class Folder(models.Model):
    name = models.CharField(max_length=200, unique=True)
    created_by = models.ForeignKey(CustomUser, null=False, blank=False, on_delete=models.CASCADE)
    created_at = models.DateTimeField(auto_now_add=True)
    
    # --- New field for folder keywords ---
    keywords = models.JSONField(default=list, blank=True)  # stores keywords as a list of strings

    class Meta:
        ordering = ["name"]

    def __str__(self):
        return self.name


def pdf_upload_path(instance, filename):
    if instance.uploaded_by and instance.uploaded_by.role in ['admin', 'superadmin']:
        return f'pdfs/{filename}'
    return f'user_pdfs/{instance.uploaded_by.username}/{filename}'

# ---------------- PDF File ----------------
class PDFFile(models.Model):
    title = models.CharField(max_length=200)
    file = models.FileField(upload_to=pdf_upload_path)
    # in your models.py (PDFFile)
    extracted_text = models.TextField(null=True, blank=True)         # Newly added
    page_chunks = models.JSONField(default=list, blank=True)         # list[str] Newly added
    chunk_embeddings = models.JSONField(default=list, blank=True)    # list[list[float]] Newly added

    uploaded_by = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="uploaded_pdfs"
    )
    uploaded_at = models.DateTimeField(auto_now_add=True)
    folder = models.ForeignKey(
        "Folder", on_delete=models.CASCADE, related_name="files", null=True, blank=True
    )
    
    # --- New fields for search optimization ---
    keywords = models.JSONField(default=list, blank=True)  # store keywords safely
    text_content = models.TextField(blank=True, default="")  # store extracted PDF text
    
    # --- File hash for duplicate detection ---
    file_hash = models.CharField(max_length=64, blank=True, null=True, db_index=True)  # SHA256 hash

    def delete(self, *args, **kwargs):
        """
        Ensure the file is deleted from storage when the database entry is removed.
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
    user = models.ForeignKey(settings.AUTH_USER_MODEL, null=True, blank=True, on_delete=models.SET_NULL)
    query_text = models.CharField(max_length=500)
    detected_language = models.CharField(max_length=10)
    matched_folder = models.CharField(max_length=100, blank=True, null=True)
    risk_flags_detected = models.JSONField(default=list, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"Query: {self.query_text[:50]} ({self.created_at.strftime('%Y-%m-%d')})"


