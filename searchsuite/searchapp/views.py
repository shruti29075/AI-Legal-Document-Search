import sys
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

# views.py (optimized)
import traceback
import hashlib
import os
from django.shortcuts import render, redirect, get_object_or_404
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.contrib.auth.decorators import login_required
from django.core.cache import cache
from django.conf import settings
from django.contrib import messages
from django.db import IntegrityError
from django.contrib.auth.forms import AuthenticationForm
from django.contrib.auth import authenticate, login, logout
from django.db.models import Count
from django.utils.http import url_has_allowed_host_and_scheme
from django.utils import translation
from .models import PDFFile, Folder, CustomUser
from .forms import UploadForm
from .forms import UserRegisterForm, PublicUserRegisterForm
from .utils import is_marathi_hinglish, convert_to_marathi_if_needed, analyze_risk_flags, suggest_keywords_from_text
from datetime import datetime
from .utils import (
    detect_language,
    precompute_pdf_embeddings,
    search_pdfs_fast,
        search_pdfs_fast_custom,
    is_general_query,
    detect_folder_by_keywords,
    semantic_folder_search,
    truncate_context,
    detect_folder_by_keywords_multi,
    TOP_K_CHUNKS,
    MAX_CONTEXT_WORDS,
    generate_gpt_answer,
    generate_general_answer,
    classify_query,
    normalize_query,
    extract_numbers,
        normalize_marathi_ocr,
        _extract_pages_from_chunks,
        _build_approximate_answer,
)
from openai import OpenAI
import os

OPENAI_API_KEY = getattr(settings, "OPENAI_API_KEY", None) or os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = getattr(settings, "OPENAI_BASE_URL", None) or os.getenv("OPENAI_BASE_URL")
OPENAI_CHAT_MODEL = getattr(settings, "OPENAI_CHAT_MODEL", "gpt-4o-mini")

openai_client_kwargs = {"api_key": OPENAI_API_KEY}
if OPENAI_BASE_URL:
    openai_client_kwargs["base_url"] = OPENAI_BASE_URL
client = OpenAI(**openai_client_kwargs) if OPENAI_API_KEY else None

if OPENAI_BASE_URL and "openrouter.ai" in OPENAI_BASE_URL:
    invalid_openrouter_defaults = ("google/", "meta-llama/", "mistralai/", "gemini", "llama", "mistral")
    if not OPENAI_CHAT_MODEL or OPENAI_CHAT_MODEL.startswith(invalid_openrouter_defaults) or OPENAI_CHAT_MODEL == "openrouter/free":
        OPENAI_CHAT_MODEL = "openrouter/free"

CACHE_TTL = getattr(settings, "SEARCH_CACHE_TTL", 60 * 10)


def calculate_file_hash(file_obj):
    """Calculate SHA256 hash of a file object."""
    hasher = hashlib.sha256()
    for chunk in file_obj.chunks(chunk_size=8192):
        hasher.update(chunk)
    return hasher.hexdigest()


def _force_english_for_request(request):
    """Keep auth pages in English regardless of previous language toggle."""
    translation.activate("en")
    request.LANGUAGE_CODE = "en"
    if hasattr(request, "session"):
        request.session["django_language"] = "en"


def _set_english_cookie(response):
    response.set_cookie(settings.LANGUAGE_COOKIE_NAME, "en")
    return response


def ensure_default_admin_account():
    username = "admin"
    password = "admin123"

    user = CustomUser.objects.filter(username=username).first()
    if user is None:
        user = CustomUser(username=username, role="superadmin", is_staff=True, is_superuser=True, is_active=True)
    else:
        user.role = "superadmin"
        user.is_staff = True
        user.is_superuser = True
        user.is_active = True

    user.set_password(password)
    user.save()

#===========================Registration view====================
@login_required(login_url='login')
def register_view(request):
    _force_english_for_request(request)

    if getattr(request.user, 'role', '') != 'superadmin':
        messages.error(request, "Only superadmin can add new users.")
        return redirect('dashboard')

    if request.method == 'POST':
        form = UserRegisterForm(request.POST)
        if form.is_valid():
            form.save()
            messages.success(request, "User created successfully.")
            return redirect('user_list')
        else:
            messages.error(request, "Please correct the errors below.")
    else:
        form = UserRegisterForm()
    response = render(request, 'register.html', {'form': form})
    return _set_english_cookie(response)

#===========================Public Registration view====================
def public_register_view(request):
    _force_english_for_request(request)

    if request.user.is_authenticated:
        return redirect('search_page')

    if request.method == 'POST':
        form = PublicUserRegisterForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            messages.success(request, "Registration successful. Welcome!")
            return redirect('search_page')
        else:
            messages.error(request, "Please correct the errors below.")
    else:
        form = PublicUserRegisterForm()
    
    response = render(request, 'public_register.html', {'form': form})
    return _set_english_cookie(response)

#===========================Unified Login view==========================
def login_view(request):
    _force_english_for_request(request)
    ensure_default_admin_account()

    if request.user.is_authenticated:
        if request.user.role in ['admin', 'superadmin']:
            return redirect("dashboard")
        return redirect("search_page")

    if request.method == "POST":
        form = AuthenticationForm(request, data=request.POST)
        if form.is_valid():
            username = form.cleaned_data.get("username")
            password = form.cleaned_data.get("password")
            user = authenticate(username=username, password=password)

            if user is not None:
                login(request, user)
                if user.role in ['admin', 'superadmin']:
                    return redirect("dashboard")
                return redirect("search_page")
            else:
                messages.error(request, "Invalid username or password.")
        else:
            messages.error(request, "Invalid credentials.")
    else:
        form = AuthenticationForm()

    response = render(request, "login.html", {"form": form})
    return _set_english_cookie(response)
# ---------------- Authentication -------------------
def logout_view(request):
    """
    Cleans up user's personal PDFs on logout and redirects to login.
    """
    if request.user.is_authenticated:
        # Delete user's personal PDFs (those NOT in a managed folder)
        PDFFile.objects.filter(uploaded_by=request.user, folder__isnull=True).delete()
    
    logout(request)
    messages.success(request, "Logged out successfully.")
    return redirect('login')

#===========================user list=================
@login_required
def user_list_view(request):
    # Fetch all users
    users = CustomUser.objects.all()
    return render(request, 'user_list.html', {'users': users})

#============================================ activate deactivate users ====================================
@login_required
def toggle_user_status(request, user_id):
    user = get_object_or_404(CustomUser, id=user_id)
    user.is_active = not user.is_active  # toggle active/inactive
    user.save()
    messages.success(request, f"{user.username} status updated successfully.")
    return redirect('user_list')


#=============================delete user======================
@login_required
def delete_user(request, user_id):
    current_user = request.user
    user_to_delete = get_object_or_404(CustomUser, id=user_id)

    # Only superadmins can delete other users
    if current_user.role != 'superadmin':
        messages.error(request, "You do not have permission to delete users.")
        return redirect('user_list')

    # Prevent superadmin from deleting themselves
    if user_to_delete == current_user:
        messages.error(request, "You cannot delete your own account.")
        return redirect('user_list')

    user_to_delete.delete()
    messages.success(request, f"User '{user_to_delete.username}' deleted successfully.")
    return redirect('user_list')

#==================rename category option====================
def rename_folder(request, folder_id):
    if request.method == "POST":
        folder = get_object_or_404(Folder, id=folder_id)
        new_name = request.POST.get("folder_name")
        if new_name:
            folder.name = new_name
            folder.save()
            messages.success(request, "Category renamed successfully!")
    return redirect("dashboard")  # change "categories" to your category list URL name


#===================pdf title rename ==================
def rename_pdf(request, pdf_id):
    pdf = get_object_or_404(PDFFile, id=pdf_id)

    # Only admin/superadmin can rename
    if request.user.role not in ['admin', 'superadmin']:
        messages.error(request, "You do not have permission to rename this PDF.")
        return redirect('dashboard_pdfs')

    if request.method == 'POST':
        new_title = request.POST.get('title', '').strip()
        if new_title:
            pdf.title = new_title
            pdf.save()
            messages.success(request, "PDF renamed successfully.")
        else:
            messages.error(request, "Title cannot be empty.")
    return redirect('dashboard_pdfs')


#====================================Update and add keywords ==========================
def update_folder_keywords(request, folder_id):
    """Update folder keywords from modal."""
    if request.method == 'POST':
        folder = get_object_or_404(Folder, id=folder_id)
        new_keywords = request.POST.get('keywords', '').strip()
        # Allow comma-separated input; normalize each keyword
        folder_keywords = [normalize_marathi_ocr(kw).strip() for kw in new_keywords.split(',') if kw and kw.strip()]
        folder.keywords = folder_keywords
        folder.save()
        messages.success(request, f"Keywords for '{folder.name}' updated successfully!")
    return redirect('dashboard', folder_id=folder_id)


@login_required
def keyword_review_view(request):
    """Admin page to review and edit keywords for PDFs."""
    if request.user.role not in ['admin', 'superadmin']:
        messages.error(request, "Access Denied. Admins only.")
        return redirect('search_page')

    search_text = request.GET.get('q', '').strip().lower()
    folder_filter = request.GET.get('folder', '').strip()

    if request.method == 'POST':
        bulk_action = request.POST.get('bulk_action', '').strip()
        if bulk_action == 'apply_suggested':
            selected_ids = request.POST.getlist('selected_pdf_ids')
            updated_count = 0

            for pdf_id in selected_ids:
                pdf = PDFFile.objects.select_related('folder').filter(id=pdf_id).first()
                if not pdf:
                    continue

                source_text = " ".join([
                    pdf.title or '',
                    pdf.title or '',
                    pdf.text_content or pdf.extracted_text or '',
                    ', '.join(pdf.keywords or []),
                ]).strip()
                suggested_keywords = suggest_keywords_from_text(source_text, top_n=6)
                # Normalize suggested keywords to remove OCR noise and ensure clean Marathi
                suggested_keywords = [normalize_marathi_ocr(kw).strip() for kw in suggested_keywords if kw and kw.strip()]
                pdf.keywords = suggested_keywords
                pdf.save(update_fields=['keywords'])
                updated_count += 1

            if updated_count:
                messages.success(request, f"Applied suggested keywords to {updated_count} PDF(s).")
            else:
                messages.warning(request, "No selected PDFs were updated.")
            from urllib.parse import urlencode
            params = {}
            q_value = request.POST.get('q', '').strip()
            folder_value = request.POST.get('folder', '').strip()
            if q_value:
                params['q'] = q_value
            if folder_value:
                params['folder'] = folder_value
            redirect_url = request.path
            if params:
                redirect_url = f"{redirect_url}?{urlencode(params)}"
            return redirect(redirect_url)

        pdf_id = request.POST.get('pdf_id')
        raw_keywords = request.POST.get('keywords', '')
        pdf = get_object_or_404(PDFFile, id=pdf_id)
        # Normalize manually entered keywords as well
        pdf.keywords = [normalize_marathi_ocr(kw).strip() for kw in raw_keywords.split(',') if kw.strip()]
        pdf.save(update_fields=['keywords'])
        messages.success(request, f"Keywords updated for '{pdf.title}'.")
        return redirect('keyword_review')

    base_qs = PDFFile.objects.select_related('uploaded_by', 'folder').order_by('title', 'uploaded_at')
    pdf_rows = []
    for pdf in base_qs:
        folder_name = pdf.folder.name if pdf.folder else ''
        keywords_text = ', '.join(pdf.keywords or [])
        searchable_blob = ' '.join([
            pdf.title or '',
            pdf.file.name or '',
            folder_name,
            keywords_text,
        ]).lower()

        if folder_filter and str(pdf.folder_id or '') != folder_filter:
            continue
        if search_text and search_text not in searchable_blob:
            continue

        source_text = " ".join([
            pdf.title or '',
            pdf.title or '',
            pdf.text_content or pdf.extracted_text or '',
            keywords_text,
        ]).strip()
        if not source_text:
            source_text = f"{pdf.title or ''} {pdf.file.name or ''} {keywords_text}"

        pdf_rows.append({
            'pdf': pdf,
            'keywords_text': keywords_text,
            'suggested_keywords': [normalize_marathi_ocr(kw).strip() for kw in suggest_keywords_from_text(source_text, top_n=6)],
        })

    return render(request, 'keyword_review.html', {
        'pdf_rows': pdf_rows,
        'role': request.user.role,
        'q': request.GET.get('q', ''),
        'folder_filter': folder_filter,
        'folders': Folder.objects.order_by('name'),
    })

# ---------------- Delete Folder / Category ----------------
@login_required
def delete_folder(request, folder_id):
    folder = get_object_or_404(Folder, id=folder_id)

    # Only admin or superadmin can delete
    if request.user.role not in ["admin", "superadmin"]:
        messages.error(request, "You don't have permission to delete categories.")
        return redirect("dashboard")

    # Delete all files in folder first (DB + storage)
    pdfs = PDFFile.objects.filter(folder=folder)
    for pdf in pdfs:
        if pdf.file:
            pdf.file.delete(save=False)
    pdfs.delete()

    folder_name = folder.name
    folder.delete()

    messages.success(request, f"Category '{folder_name}' deleted successfully!")
    return redirect("dashboard")

# ---------------- Add Subcategory ----------------
@login_required
def add_subcategory(request):
    if request.method == "POST":
        parent_id = request.POST.get("parent_id")
        sub_name = request.POST.get("subcategory_name", "").strip()

        if parent_id and sub_name:
            parent = get_object_or_404(Folder, id=parent_id)
            subcategory, created = Folder.objects.get_or_create(
                name=sub_name,
                parent=parent,
                defaults={'created_by': request.user}
            )
            if created:
                messages.success(request, f"Subcategory '{sub_name}' added under '{parent.name}'.")
            else:
                messages.info(request, f"Subcategory '{sub_name}' already exists under '{parent.name}'.")
        else:
            messages.error(request, "Subcategory name is required.")

    return redirect('dashboard')

# ---------------- Create Folder / Category ----------------
@login_required
def create_folder(request):
    if request.method == "POST":
        folder_name = request.POST.get("folder_name", "").strip()  # match input name
        keywords_raw = request.POST.get("folder_keywords", "")  # new input from modal
        keywords = [kw.strip() for kw in keywords_raw.split(",") if kw.strip()]  # clean list

        if not folder_name:
            messages.error(request, "Category name is required.")
            return redirect("dashboard")

        try:
            folder, created = Folder.objects.get_or_create(
                name=folder_name,
                defaults={
                    'created_by': request.user,
                    'keywords': keywords  # save keywords here
                }
            )
            if created:
                messages.success(request, f"Category '{folder.name}' created successfully.")
            else:
                messages.warning(request, f"Category '{folder.name}' already exists.")
        except IntegrityError:
            messages.error(request, f"Category '{folder_name}' could not be created.")

    return redirect("dashboard")


# ---------------- Delete PDF ----------------
@login_required
def delete_pdf(request, file_id):
    pdf = get_object_or_404(PDFFile, pk=file_id)

    #  users can delete only their own uploads; Admin/Superadmin can delete any
    if request.user.role not in ["admin", "superadmin"] and pdf.uploaded_by != request.user:
        messages.error(request, "You don't have permission to delete this PDF.")
        return redirect(request.META.get("HTTP_REFERER", "dashboard"))

    try:
        if pdf.file:
            pdf.file.delete(save=False)  # delete file from storage
        pdf.delete()
        messages.success(request, "PDF deleted successfully.")
    except Exception as e:
        messages.error(request, f"Error deleting PDF: {e}")

    return redirect(request.META.get("HTTP_REFERER", "dashboard"))

# Landing / static pages
def index(request):
    return render(request, 'index.html')


def maintenance(request):
    return render(request, 'maintenance.html')




# -------------- Dashboard upload: call precompute on upload --------------
@login_required(login_url='login')
def dashboard(request, folder_id=None):
    role = getattr(request.user, "role", "user")

    if folder_id:
        folder = get_object_or_404(Folder, id=folder_id)
        if request.method == "POST" and role in ["admin", "superadmin"]:
            form = UploadForm(request.POST, request.FILES)
            if form.is_valid():
                uploaded_file = request.FILES.get('file')
                
                # Calculate file hash for duplicate detection
                file_hash = calculate_file_hash(uploaded_file)
                title = form.cleaned_data.get('title', '').strip()
                
                from django.db.models import Q
                query = Q(file_hash=file_hash)
                if title:
                    query |= Q(title__iexact=title)
                
                # Check if this file already exists in this folder (by hash or title)
                existing_pdf = PDFFile.objects.filter(folder=folder).filter(query).first()

                if existing_pdf:
                    # Update timestamp to bring it to the top/active state instead of rejecting
                    from django.utils import timezone
                    existing_pdf.uploaded_at = timezone.now()
                    existing_pdf.save()
                    messages.success(request, f"'{existing_pdf.title}' was already in this folder; its status has been refreshed.")
                    return redirect('dashboard', folder_id=folder.id)
                else:
                    pdf = form.save(commit=False)
                    pdf.folder = folder
                    pdf.uploaded_by = request.user
                    pdf.file_hash = file_hash
                    # Keywords handling as before
                    raw_keywords = form.cleaned_data.get("keywords_input", "")
                    pdf.keywords = [k.strip().lower() for k in raw_keywords.split(",") if k.strip()] if raw_keywords else []
                    pdf.save()

                    # Precompute extraction + embeddings
                    try:
                        precompute_pdf_embeddings(pdf)
                    except Exception:
                        traceback.print_exc()

                    messages.success(request, f"Document '{pdf.title}' uploaded successfully!")
                    return redirect("dashboard", folder_id=folder.id)
        else:
            form = UploadForm()

        pdfs = PDFFile.objects.filter(folder=folder).order_by("-uploaded_at")
        return render(request, "dashboard_pdfs.html", {"folder": folder, "pdfs": pdfs, "form": form, "role": role})

    # else: folders list
    #folders = Folder.objects.all().order_by("name")
    folders = Folder.objects.annotate(pdf_count=Count('files', distinct=True)).order_by("name")
    return render(request, "dashboard.html", {"folders": folders, "role": role})


@login_required
def set_keyword_pref(request):
    """Set a session preference whether searches should use folder keywords.
    Default is False (global search)."""
    if request.method == 'POST':
        use_kw = True if request.POST.get('use_keywords') in ['1', 'on', 'true', 'True'] else False
        try:
            request.session['use_keywords'] = use_kw
        except Exception:
            pass
    # Redirect back to dashboard
    return redirect(request.META.get('HTTP_REFERER', 'dashboard'))


@login_required(login_url='login')
def upload_personal_pdf(request):
    if request.method != "POST":
        return JsonResponse({"success": False, "error": "Only POST requests are allowed."}, status=405)

    uploaded_file = request.FILES.get("file")
    if not uploaded_file:
        return JsonResponse({"success": False, "error": "No file uploaded."}, status=400)

    if not uploaded_file.name.lower().endswith(".pdf"):
        return JsonResponse({"success": False, "error": "Only PDF files are allowed."}, status=400)

    title = os.path.splitext(uploaded_file.name)[0][:200] or "Untitled"

    try:
        # Calculate file hash for duplicate detection
        file_hash = calculate_file_hash(uploaded_file)
        
        from django.db.models import Q
        query = Q(file_hash=file_hash)
        if title and title != "Untitled":
            query |= Q(title__iexact=title)
            
        # Check if this file already exists for this user
        existing_pdf = PDFFile.objects.filter(uploaded_by=request.user, folder__isnull=True).filter(query).first()
        if existing_pdf:
            # Refresh timestamp so it shows up in 'Recent' and becomes active for search
            from django.utils import timezone
            existing_pdf.uploaded_at = timezone.now()
            existing_pdf.save()
            
            return JsonResponse({
                "success": True, 
                "message": f"Document '{existing_pdf.title}' recognized and activated for this session.",
                "title": existing_pdf.title
            })
        
        pdf = PDFFile.objects.create(
            title=title,
            file=uploaded_file,
            uploaded_by=request.user,
            folder=None,
            file_hash=file_hash,
            keywords=[],
        )

        try:
            precompute_pdf_embeddings(pdf)
        except Exception:
            # Keep upload successful even if embedding generation fails.
            traceback.print_exc()

        # 🔥 IMMEDIATE DELETION: Delete physical file to ensure privacy and save space
        if pdf.file:
            try:
                pdf.file.delete(save=False)
            except Exception:
                pass

        return JsonResponse({"success": True, "message": "Document uploaded successfully."})
    except Exception:
        traceback.print_exc()
        return JsonResponse({"success": False, "error": "Upload failed. Please try again."}, status=500)


@csrf_exempt
def search_query(request):
    print("\n\n================ SEARCH QUERY START ================")

    # --------------------------------------------------
    # 0️⃣ GET REQUEST
    # --------------------------------------------------
    if request.method in ["GET", "HEAD"]:
        print(" GET Request received")
        if request.LANGUAGE_CODE == 'mr':
            welcome_message = (
                "🙏 नमस्कार — मी तुमचा AI सहाय्यक आहे. प्रश्न विचारा; "
                "मी आधी अपलोड केलेल्या दस्तऐवजांचा उपयोग करून उत्तर देईन."
            )
        else:
            welcome_message = (
                "🙏 Namaskar — I am your AI assistant. Ask a question; "
                "I will answer using the documents uploaded earlier."
            )
        
        from .models import UserSearchHistory
        from django.db.models import Q
        
        recent_searches = []
        your_docs = []
        
        if request.user.is_authenticated:
            all_recent = UserSearchHistory.objects.filter(user=request.user).order_by('-created_at')[:20]
            seen_queries = set()
            
            for search in all_recent:
                q_lower = search.query_text.strip().lower()
                if q_lower not in seen_queries:
                    seen_queries.add(q_lower)
                    recent_searches.append(search)
                    if len(recent_searches) == 5:
                        break
                        
            recent_folders = [s.matched_folder for s in recent_searches if s.matched_folder and s.matched_folder != 'None']
            
            from django.utils import timezone
            from datetime import timedelta
            ten_mins_ago = timezone.now() - timedelta(minutes=10)

            ten_mins_ago = timezone.now() - timedelta(minutes=10)
            your_docs = PDFFile.objects.filter(
                uploaded_by=request.user,
                folder__isnull=True,
                uploaded_at__gte=ten_mins_ago
            ).distinct().order_by('-uploaded_at')[:5]

        return render(request, "search.html", {
            "welcome_message": welcome_message,
            "recent_searches": recent_searches,
            "your_docs": your_docs
        })

    # --------------------------------------------------
    # 1️⃣ POST REQUEST
    # --------------------------------------------------
    if request.method == "POST":
        # 🛡️ 1. CHECK CACHE FIRST (Disabled for testing)
        # cache_key = f"search_{hash(query)}_{hash(str(locked_folder_ids))}"
        # cached_res = cache.get(cache_key)
        # if cached_res:
        #     print(" ⚡ Returning cached response")
        #     return JsonResponse(cached_res)
        try:
            query = request.POST.get("query", "").strip()

            if not query:
                print(" Empty query")
                return JsonResponse({
                    "answer": "कृपया आपला प्रश्न विचारा 🙏" if request.LANGUAGE_CODE == 'mr' else "Please ask your question 🙏",
                    "references": []
                })

            # --------------------------------------------------
            # 🌐 Detect language FIRST
            # --------------------------------------------------
            lang = detect_language(query)
            print(" Detected Language:", lang)

            # --------------------------------------------------
            # 🔁 Convert Hinglish → Marathi (if needed)
            # --------------------------------------------------
            if is_marathi_hinglish(query):
                print(" Marathi/Hinglish detected. Converting if needed...")
                query = convert_to_marathi_if_needed(
                    query,
                    client,
                    OPENAI_CHAT_MODEL
                )
                lang = "mr" # Force lang to mr after conversion

            # --------------------------------------------------
            # 🔥 Normalize AFTER conversion
            # --------------------------------------------------
            query = normalize_query(query)

            # --------------------------------------------------
            # 🔢 Extract numbers
            # --------------------------------------------------
            nums = extract_numbers(query)
            if nums:
                numbers = extract_numbers(query)

            print(" Final Query Used:", query)

            # SAVE QUERY EARLIER SO NO SEARCH IS MISSED
            from .models import UserSearchHistory
            user_instance = request.user if request.user.is_authenticated else None
            hist_obj = None
            try:
                hist_obj = UserSearchHistory.objects.create(
                    user=user_instance,
                    query_text=query,
                    detected_language=lang,
                    matched_folder="None"
                )
            except Exception as e:
                print("Could not save history early:", e)

            # --------------------------------------------------
            # 2️⃣ GENERAL GREETING
            # --------------------------------------------------
            if is_general_query(query):
                print(" General query detected")
                return JsonResponse({
                    "answer": "नमस्कार! कशासाठी मदत करू शकतो?" if request.LANGUAGE_CODE == 'mr' else "Hello! How can I help you today?",
                    "references": []
                })




            # --------------------------------------------------
            # 3️⃣ FOLDER DETECTION (Disabled)
            # --------------------------------------------------
            # We skip folder keyword locking to ensure a comprehensive search across all PDFs.
            locked_folders = []

            # --------------------------------------------------
            # 4️⃣ RETRIEVE CONTEXT & GENERATE ANSWER
            # --------------------------------------------------
            from .utils import search_pdfs_fast_custom
            query_type = classify_query(query)
            # 🔥 NORMALIZE QUERY FOR MARATHI
            query = normalize_marathi_ocr(query) if lang == "mr" else query
            print(" Query Type:", query_type)

            final_answer = None
            final_refs = []
            final_risk_flags = []
            
            # 10 MINUTE EXPIRY: Only show PDFs uploaded in last 10 mins
            from django.utils import timezone
            from datetime import timedelta
            ten_mins_ago = timezone.now() - timedelta(minutes=10)
            
            personal_pdfs = PDFFile.objects.filter(
                uploaded_by=request.user, 
                folder__isnull=True,
                uploaded_at__gte=ten_mins_ago
            ) if request.user.is_authenticated else None
            
            def is_no_info(ans: str) -> bool:
                """✅ IMPROVED: Only reject answers that explicitly say 'not found'"""
                if not ans: 
                    return True
                
                # ✅ IMPROVED: detect negative markers in Marathi too
                if lang == "mr":
                    marathi_no_info = ["सापडली नाही", "उपलब्ध नाही", "माहिती नाही", "क्षमस्व"]
                    if any(phrase in ans for phrase in marathi_no_info):
                        return True
                    return False
                
                # ✅ IMPROVED: For English, only reject truly negative responses
                ans_lower = ans.lower().strip()
                no_info_phrases = [
                    "absolutely no information",
                    "not mentioned at all",
                    "no relevant information",
                    "not found in the documents",
                    "information is not available",  # ✅ More lenient
                ]
                
                # Check if answer explicitly says no info
                is_negative = any(phrase in ans_lower for phrase in no_info_phrases)
                
                # If very short and generic, might be no info
                if len(ans) < 30 and ("not" in ans_lower or "no" in ans_lower):
                    return True
                    
                return is_negative
            
            # ============================================================
            # STEP A: Search PRIORITY 1 - User's Personal PDFs First
            # ============================================================
            # This ensures users' uploaded PDFs are searched first and prioritized
            # Personal PDFs are auto-deleted after 10 minutes or on logout
            if request.user.is_authenticated and personal_pdfs and personal_pdfs.exists():
                print(f"\n📂 PRIORITY 1: Searching inside Personal PDFs (Uploaded by {request.user.username})")
                print(f"   Total personal PDFs found: {personal_pdfs.count()}")
                p_context, p_refs = search_pdfs_fast_custom(personal_pdfs, query, top_n_pdfs=3)
                
                # Score threshold to prevent irrelevant matches
                top_score = p_refs[0].get('score', 0) if p_refs else 0
                threshold = 0.20 if query_type != "NON_LEGAL" else 0.30
                
                if p_context.strip() and top_score >= threshold:
                    # DETECT CONTEXT LANGUAGE: If PDF is English, use English. Otherwise use Marathi.
                    context_lang = detect_language(p_context)
                    out_lang = 'en' if context_lang == 'en' else 'mr' 

                    print(f" Context language detected: {context_lang} | Using out_lang: {out_lang} | Score: {top_score}")

                    p_answer = generate_gpt_answer(
                        user_question=query,
                        context=normalize_marathi_ocr(truncate_context(p_context, MAX_CONTEXT_WORDS)),
                        query_type=query_type,
                        language=out_lang,
                        is_personal=True
                    )
                    # ✅ IMPROVED: Accept all meaningful answers from ChatGPT
                    # Only reject if explicitly says "not found" or "not available"
                    if not is_no_info(p_answer):
                        final_answer = p_answer
                        final_refs = p_refs
                        final_risk_flags = analyze_risk_flags(p_context)
                        print(f" ✅ Answer found in personal PDFs - Using this as final answer")
            
            # ============================================================
            # STEP B: Search PRIORITY 2 - All Public/Global PDFs (Comprehensive Scan)
            # ============================================================
            # If answer not found in personal PDFs, search ALL global PDFs
            if not final_answer:
                print("\n📂 PRIORITY 2: Searching ALL folders and public PDFs (comprehensive scan)...")
                global_context_parts = []
                global_refs = []
                
                # 1. Search all folders (comprehensive scan)
                all_folders = Folder.objects.all()
                for f in all_folders:
                    context, refs = search_pdfs_fast(f, query, top_n_pdfs=10)
                    if context.strip():
                        # Let all matched chunks contribute
                        global_context_parts.append(context)
                        global_refs.extend(refs)
                        print(f"   ✓ Found context in folder: {f.name}")

                # 2. Search any public PDFs not in a specific folder (e.g., loose admin uploads)
                public_pdfs = PDFFile.objects.filter(file__startswith='pdfs/', folder__isnull=True)
                if public_pdfs.exists():
                    p_context2, p_refs2 = search_pdfs_fast_custom(public_pdfs, query, top_n_pdfs=10)
                    if p_context2.strip():
                        global_context_parts.append(p_context2)
                        global_refs.extend(p_refs2)
                        print(f"   ✓ Found context in public loose PDFs")
                            
                if global_context_parts:
                    g_context = truncate_context("\n\n".join(global_context_parts), MAX_CONTEXT_WORDS)
                    
                    # Score threshold for global PDFs
                    g_top_score = global_refs[0].get('score', 0) if global_refs else 0
                    g_threshold = 0.08 if query_type != "NON_LEGAL" else 0.15  # ✅ IMPROVED: Lower thresholds

                    if g_top_score >= g_threshold:
                        # DETECT CONTEXT LANGUAGE: If PDF is English, use English.
                        context_lang = detect_language(g_context)
                        out_lang = 'en' if context_lang == 'en' else 'mr'

                        print(f" Global context language detected: {context_lang} | Using out_lang: {out_lang} | Score: {g_top_score:.2f}")

                        # 🧠 CONTEXT ENRICHMENT: If semantic search missed the keyword, force-inject it
                        import re
                        search_words = re.findall(r'\w{4,}', query) # Get words with 4+ chars
                        if "पुनर्विकास" in query: search_words.append("पुनर्विकास")
                        if "संमती" in query: search_words.append("संमती")
                        
                        if not any(sw.lower() in g_context.lower() for sw in search_words):
                             print(f" Semantic context missing keywords {search_words}. Adding brute-force matches...")
                             for p in public_pdfs:
                                 # Case-insensitive check
                                 p_text = p.extracted_text.lower() if p.extracted_text else ""
                                 if any(sw.lower() in p_text for sw in search_words):
                                     g_context += f"\n\n--- FORCED MATCH: {p.title} ---\n{p.extracted_text[:1500]}"
                                     break

                        g_answer = generate_gpt_answer(
                            user_question=query,
                            context=normalize_marathi_ocr(g_context),
                            query_type=query_type,
                            language=out_lang
                        )
                    
                    if not is_no_info(g_answer):
                        final_answer = g_answer
                        final_refs = global_refs
                        final_risk_flags = analyze_risk_flags(g_context)
            # FINAL: Send response
            if final_answer:
                # If anonymous user, normalize Marathi output to reduce OCR/unicode noise
                if (not request.user.is_authenticated) and final_answer:
                    try:
                        final_answer = normalize_marathi_ocr(final_answer)
                    except Exception:
                        pass

                if hist_obj:
                    try:
                        hist_obj.matched_folder = locked_folders[0].name if locked_folders else ("Personal" if final_refs and final_refs[0].get("folder") == "Personal Docs" else "None")
                        hist_obj.risk_flags_detected = final_risk_flags
                        hist_obj.save()
                    except Exception:
                        pass
                print("================ SEARCH QUERY END ================\n")
                return JsonResponse({"answer": final_answer, "references": final_refs[:1], "risk_flags": final_risk_flags})

            # If still nothing found in documents
            if not final_answer:
                print(" 🚨 EMERGENCY KEYWORD FALLBACK SCAN...")
                all_pdfs = PDFFile.objects.all()
                fallback_context_parts = []
                search_words = [w for w in query.split() if len(w) > 3]
                match_count = 0
                for p in all_pdfs:
                    if match_count >= 2: break # Limit for speed
                    if p.extracted_text and any(sw in p.extracted_text for sw in search_words):
                        print(f" Found keyword match in: {p.title}")
                        fallback_context_parts.append(f"--- {p.title} ---\n{p.extracted_text[:1500]}")
                        # Try to infer pages from stored chunks or from the excerpt
                        try:
                            pages = _extract_pages_from_chunks(p.page_chunks or []) if getattr(p, 'page_chunks', None) else _extract_pages_from_chunks([p.extracted_text[:1500]])
                        except Exception:
                            pages = []
                        final_refs.append({
                            "title": p.title,
                            "folder": p.folder.name if p.folder else "General",
                            "url": p.file.url if p.file else None,
                            "score": 0.1,
                            "pages": pages,
                            "page_display": pages[0] if pages else None,
                        })
                        match_count += 1
                
                if fallback_context_parts:
                    print(" Found data via emergency scan. Forcing AI response...")
                    f_context = "\n\n".join(fallback_context_parts)
                    fallback_instruction = "महत्वाची सूचना: खालील मजकूर OCR मुळे खराब आहे. तो जसाच्या तसा देऊ नका. फक्त त्यातील अर्थ शोधून स्वच्छ मराठीत उत्तर द्या."
                    final_answer = generate_gpt_answer(
                        user_question=query,
                        context=fallback_instruction + "\n\n" + normalize_marathi_ocr(truncate_context(f_context, 800)),
                        query_type="EXACT_LEGAL",
                        language=lang
                    )

            if not final_answer:
                # Nothing found anywhere in PDFs
                print(" Nothing found anywhere in PDFs")
                no_info_msg = "क्षमस्व, दिलेल्या दस्तऐवजांमध्ये संबंधित माहिती उपलब्ध नाही." if lang == "mr" else "Sorry, the requested information is not available in the provided documents."
            
                return JsonResponse({
                    "answer": no_info_msg,
                    "references": []
                })
            
            return JsonResponse({"answer": final_answer, "references": final_refs[:1], "risk_flags": final_risk_flags})

        except Exception as e:
            traceback.print_exc()
            # Write full traceback to a local file for debugging UI errors
            try:
                import traceback as _tb
                with open(r"c:\Users\Shlok\OneDrive\Desktop\legal_document\error_log.txt", "a", encoding="utf-8") as _f:
                    _f.write("\n----- SEARCH ERROR -----\n")
                    _f.write(_tb.format_exc())
                    _f.write("\n------------------------\n")
            except Exception:
                pass

            err_msg = str(e)
            if "API_CREDITS_EXHAUSTED" in err_msg:
                answer = (
                    "⚠️ तुमची एआय क्रेडिट्स संपली आहेत (Insufficient Credits). कृपया तुमचे OpenRouter खाते तपासा आणि बॅलन्स जोडा." 
                    if request.LANGUAGE_CODE == 'mr' else 
                    "⚠️ Your AI credits are exhausted (Insufficient Credits). Please check your OpenRouter account and add balance."
                )
            else:
                # Try to return a useful algorithmic fallback answer instead of a generic error
                try:
                    q = locals().get('query', '') or ''
                    lang = locals().get('lang', request.LANGUAGE_CODE if hasattr(request, 'LANGUAGE_CODE') else 'en')
                    approx = _build_approximate_answer(q, "", lang if lang in ('mr','en') else 'en')
                    answer = approx
                except Exception:
                    answer = (
                        "⚠️ काहीतरी चूक झाली. कृपया पुन्हा प्रयत्न करा." 
                        if request.LANGUAGE_CODE == 'mr' else 
                        "⚠️ Something went wrong. Please try again."
                    )

            return JsonResponse({
                "answer": answer,
                "references": []
            })

#===========================User Uploads (Admin only)==========================
@login_required(login_url='login')
def user_uploads_view(request):
    _force_english_for_request(request)
    
    if request.user.role not in ['admin', 'superadmin']:
        messages.error(request, "Access Denied. Admins only.")
        return redirect('search_page')

    user_pdfs = PDFFile.objects.exclude(uploaded_by__role__in=['admin', 'superadmin']).order_by('-uploaded_at')
    return render(request, 'user_uploads.html', {'user_pdfs': user_pdfs})

@login_required(login_url='login')
def delete_user_pdf(request, pdf_id):
    if request.user.role not in ['admin', 'superadmin']:
        messages.error(request, "Access Denied.")
        return redirect('search_page')
        
    pdf = get_object_or_404(PDFFile, id=pdf_id)
    if request.method == 'POST':
        try:
            from .vector_db import remove_document_from_db
            remove_document_from_db(pdf)
        except Exception as e:
            print("Error removing from vector DB:", e)
        
        pdf.file.delete()
        pdf.delete()
        messages.success(request, "User PDF deleted successfully.")
    
    return redirect('user_uploads')
