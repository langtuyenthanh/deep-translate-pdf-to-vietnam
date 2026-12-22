import os
import json
import hashlib
from pathlib import Path
import streamlit as st
import pymupdf
from deep_translator import (
    GoogleTranslator,
)
from deep_translator.openai_compatible import (
    OpenAICompatibleTranslator,
    TranslationFailed,
)
import logging
import argparse
import translation_cache
from pdf_translator.recolor import recolor_pdf_text
from pdf_translator import (
    COLOR_MAP,
    get_blocks,
    write_translated_page,
    DeeplWithGoogleFallback,
    deepl_usage,
    ENGINE_DEEPL,
    ENGINE_GCLOUD,
    ENGINE_GOOGLE,
)

# Constants
DEFAULT_PAGES_PER_LOAD = 2
DEFAULT_MODEL = "default_model"
DEFAULT_API_BASE = "http://localhost:8080/v1"

# Supported translators
TRANSLATORS = {
    'OpenAI Compatible': OpenAICompatibleTranslator,
    'OpenAI': OpenAICompatibleTranslator,
    'Google': GoogleTranslator,
    'DeepL': DeeplWithGoogleFallback,
}

# Target language options for ChatGPT
LANGUAGE_OPTIONS = {
    "Tiếng Việt": "vi",
    "简体中文": "zh-CN",
    "繁體中文": "zh-TW",
    "English": "en",
    "日本語": "ja",
    "한국어": "ko",
    "Español": "es",
    "Français": "fr",
    "Deutsch": "de",
}

# Add source language options
SOURCE_LANGUAGE_OPTIONS = {
    "English": "en",
    "简体中文": "zh-CN",
    "繁體中文": "zh-TW",
    "日本語": "ja",
    "한국어": "ko",
    "Español": "es",
    "Français": "fr",
    "Deutsch": "de",
    "Tiếng Việt": "vi",
    "Auto": "auto",
}

# Global translation configuration
TRANSLATOR_CONFIG = {
    "type": "DeepL",  # Options: "DeepL", "Google" or "OpenAI"
    # DeepL settings; falls back to Google Translate when the quota runs out
    "deepl": {
        "default_api_key": os.getenv("DEEPL_API_KEY", ""),
        # Google Cloud Translation API key, used before free Google Translate
        "google_cloud_api_key": os.getenv("GOOGLE_CLOUD_TRANSLATE_API_KEY", ""),
    },
    # OpenAI settings (used only if type is "OpenAI")
    "openai": {
        "default_api_base": DEFAULT_API_BASE,
        "default_model": DEFAULT_MODEL, # "gpt-4o-mini",
        "default_api_key": "sk-xxx"
    },
    # Google settings (used only if type is "Google")
    "google": {
        "default_api_base": "https://translate.googleapis.com"
    }
}

# Add argument parser
def parse_args():
    parser = argparse.ArgumentParser(description='PDF Translator Application')
    parser.add_argument(
        '--translator', 
        type=str, 
        choices=['deepl', 'google', 'openai'],
        default='deepl',
        help='Specify translator type: deepl, google or openai'
    )
    parser.add_argument(
        '--deepl-api-key',
        type=str,
        help='DeepL API key (or set the DEEPL_API_KEY env var)'
    )
    parser.add_argument(
        '--google-api-key',
        type=str,
        help='Google Cloud Translation API key used when DeepL runs out '
             '(or set GOOGLE_CLOUD_TRANSLATE_API_KEY)'
    )
    parser.add_argument(
        '--api-base',
        type=str,
        help='API base URL for the translator'
    )
    parser.add_argument(
        '--api-key',
        type=str,
        help='API key for OpenAI compatible translator'
    )
    parser.add_argument(
        '--model',
        type=str,
        help='Model name for OpenAI compatible translator'
    )
    return parser.parse_args()

# Update TRANSLATOR_CONFIG based on command line arguments
def update_translator_config(args):
    global TRANSLATOR_CONFIG
    
    TRANSLATOR_CONFIG["type"] = {
        "deepl": "DeepL", "google": "Google"
    }.get(args.translator.lower(), "OpenAI")
    if args.deepl_api_key:
        TRANSLATOR_CONFIG["deepl"]["default_api_key"] = args.deepl_api_key
    if args.google_api_key:
        TRANSLATOR_CONFIG["deepl"]["google_cloud_api_key"] = args.google_api_key

    if args.translator.lower() == "google":
        if args.api_base:
            TRANSLATOR_CONFIG["google"]["default_api_base"] = args.api_base
    elif args.translator.lower() == "openai":
        if args.api_base:
            TRANSLATOR_CONFIG["openai"]["default_api_base"] = args.api_base
        if args.api_key:
            TRANSLATOR_CONFIG["openai"]["default_api_key"] = args.api_key
        if args.model:
            TRANSLATOR_CONFIG["openai"]["default_model"] = args.model

def get_cache_dir():
    """Get or create cache directory"""
    cache_dir = Path('.cached')
    cache_dir.mkdir(exist_ok=True)
    return cache_dir

def get_cache_key(doc_info: dict, page_num: int, translator_name: str, target_lang: str, text_content: str, text_color: str = ""):
    """Generate cache key for a specific page translation.

    Uses SHA-256 over the full (doc_meta, page, translator, target, content)
    tuple so collisions across large books are not possible in practice.
    """
    payload = "\x1f".join([
        str(doc_info.get('title', '')),
        str(doc_info.get('author', '')),
        str(doc_info.get('pagecount', '')),
        str(page_num),
        translator_name,
        target_lang,
        text_content,
        text_color,  # the page PDF is drawn in this color
    ])
    digest = hashlib.sha256(payload.encode('utf-8')).hexdigest()
    return f"{digest}.pdf"

def get_cached_translation(cache_key: str) -> pymupdf.Document:
    """Get cached translation if exists"""
    cache_path = get_cache_dir() / cache_key
    if cache_path.exists():
        try:
            return pymupdf.open(str(cache_path))
        except Exception as e:
            logging.error(f"Error loading cache: {str(e)}")
            return None
    return None

def save_translation_cache(doc: pymupdf.Document, cache_key: str):
    """Save translation to cache"""
    cache_path = get_cache_dir() / cache_key
    doc.save(str(cache_path))  # 确保提供文件路径字符串

def _translator_model_id(translator, translator_name: str) -> str:
    """Stable identifier used as part of the block-cache key."""
    model = getattr(translator, "model", "") or ""
    return f"{translator_name}:{model}"


def translate_blocks(texts, translator, translator_name: str, target_lang: str):
    """Translate a list of block texts using the block-level cache and a
    single batched LLM/Google call for the misses. Returns
    (translated_texts, failed_count). Failed blocks keep their original text.
    """
    if isinstance(translator, DeeplWithGoogleFallback):
        results, failed, _ = _translate_blocks_deepl(
            texts, translator, target_lang
        )
        return results, failed

    model_id = _translator_model_id(translator, translator_name)
    source = getattr(translator, "_source", "auto")
    target = target_lang

    results = [None] * len(texts)
    misses_idx = []
    misses_text = []

    for i, text in enumerate(texts):
        if not text or not text.strip():
            results[i] = text
            continue
        cached = translation_cache.get(
            translator_name, source, target, model_id, text
        )
        if cached is not None:
            results[i] = cached
        else:
            misses_idx.append(i)
            misses_text.append(text)

    failed = 0
    if misses_text:
        try:
            if hasattr(translator, "translate_batch"):
                translated = translator.translate_batch(misses_text)
            else:
                translated = [translator.translate(t) for t in misses_text]
            for idx, text, out in zip(misses_idx, misses_text, translated):
                out = str(out) if out is not None else text
                results[idx] = out
                translation_cache.put(
                    translator_name, source, target, model_id, text, out
                )
        except TranslationFailed as exc:
            logging.error("Batch translation failed: %s", exc)
            # fall back per-block so partial success is still possible
            for idx, text in zip(misses_idx, misses_text):
                try:
                    out = str(translator.translate(text))
                    results[idx] = out
                    translation_cache.put(
                        translator_name, source, target, model_id, text, out
                    )
                except Exception as inner:
                    logging.error("Per-block fallback failed: %s", inner)
                    results[idx] = text
                    failed += 1
        except Exception as exc:  # noqa: BLE001
            logging.error("Unexpected translation error: %s", exc)
            for idx, text in zip(misses_idx, misses_text):
                results[idx] = text
            failed = len(misses_idx)

    return results, failed


def _translate_blocks_deepl(texts, translator, target_lang):
    """Like translate_blocks, for DeepL with Google fallback.

    Each block is cached under the engine that really translated it, so a
    Google fallback result is never served later as a DeepL one. Google
    cache entries are only reused while DeepL is unavailable.
    Returns (translated_texts, failed_count, used_google).
    """
    source = translator._source
    results = [None] * len(texts)
    misses_idx, misses_text = [], []
    google_engines = set()  # Google engines that served this page

    def cache_get(engine, text):
        model = translator.model if engine == ENGINE_DEEPL else ""
        return translation_cache.get(engine, source, target_lang, model, text)

    # Fallback results are only reused while the better engine is out.
    lookup = [ENGINE_DEEPL]
    if translator.exhausted:
        lookup.append(ENGINE_GCLOUD)
        if translator.gcloud_exhausted:
            lookup.append(ENGINE_GOOGLE)

    for i, text in enumerate(texts):
        if not text or not text.strip():
            results[i] = text
            continue
        for engine in lookup:
            cached = cache_get(engine, text)
            if cached is not None:
                results[i] = cached
                if engine != ENGINE_DEEPL:
                    google_engines.add(engine)
                break
        else:
            misses_idx.append(i)
            misses_text.append(text)

    failed = 0
    if misses_text:
        translated = translator.translate_batch(misses_text)
        for idx, text, out, engine in zip(
            misses_idx, misses_text, translated, translator.last_engines
        ):
            if engine != ENGINE_DEEPL:
                google_engines.add(engine)
            if out is None:
                results[idx] = text
                failed += 1
                continue
            results[idx] = out
            model = translator.model if engine == ENGINE_DEEPL else ""
            translation_cache.put(engine, source, target_lang, model, text, out)

    for engine in google_engines:
        translator.mark_google_used(engine)
    return results, failed, bool(google_engines)


def get_deepl_state(api_key: str, gcloud_key: str) -> dict:
    """Per-key DeepL/Google fallback state that survives Streamlit reruns."""
    keys = (api_key, gcloud_key)
    state = st.session_state.get("deepl_state")
    if state is None or state.get("keys") != keys:
        state = {"keys": keys}
        st.session_state.deepl_state = state
    return state


def make_translator(translator_type, source_lang, target_lang_code):
    if translator_type == "Google":
        return GoogleTranslator(source=source_lang, target=target_lang_code)
    if translator_type == "DeepL":
        api_key = st.session_state.api_settings.get('deepl_api_key', '')
        gcloud_key = st.session_state.api_settings.get('google_cloud_key', '')
        return DeeplWithGoogleFallback(
            api_key=api_key,
            google_cloud_key=gcloud_key,
            source=source_lang,
            target=target_lang_code,
            state=get_deepl_state(api_key, gcloud_key),
            on_switch=lambda page, reason: st.toast(
                f"⚠️ {reason}. Chuyển sang Google từ trang {page}."
            ),
        )
    return OpenAICompatibleTranslator(
        source=source_lang,
        target=target_lang_code,
        api_key=st.session_state.api_settings.get('api_key'),
        base_url=st.session_state.api_settings.get('api_base'),
        model=st.session_state.api_settings.get('model')
    )


def show_fallback_notice(container):
    """Tell the user from which page Google Translate replaced DeepL."""
    state = st.session_state.get("deepl_state") or {}
    first = state.get("fallback_from_page")
    if first is None:
        return
    page_engines = state.get("page_engines", {})
    lines = [
        f"**{state.get('reason') or 'DeepL không dùng được'}** — "
        f"từ **trang {first}** trở đi đang dùng **Google**.",
    ]
    for engine, label in ((ENGINE_GCLOUD, "Google Cloud Translation API"),
                          (ENGINE_GOOGLE, "Google Translate (miễn phí)")):
        pages = sorted(p for p, e in page_engines.items() if engine in e)
        if pages:
            lines.append(
                f"Trang dịch bằng {label}: {', '.join(map(str, pages))}"
            )
    if state.get("gcloud_reason"):
        lines.append(state["gcloud_reason"])
    container.warning("\n\n".join(lines))


def page_engine_label(page_num: int) -> str:
    """Caption suffix telling which engine translated a page (0-based)."""
    state = st.session_state.get("deepl_state") or {}
    if page_num not in st.session_state.get("last_google_pages", set()):
        return "DeepL"
    engines = state.get("page_engines", {}).get(page_num + 1, set())
    names = {ENGINE_GCLOUD: "Google Cloud", ENGINE_GOOGLE: "Google Translate"}
    return " + ".join(names[e] for e in sorted(engines) if e in names) or "Google"


def translate_pdf_pages(doc, doc_bytes, start_page, num_pages, translator, text_color, translator_name, target_lang):
    """Translate specific pages of a PDF document with progress and caching"""
    # Log translator information
    logging.info(f"Using translator: {translator_name}, source: {translator._source}, target: {translator._target}")
    logging.info(f"Selected translator: {translator_name}, Class: {translator.__class__.__name__}")
    
    translated_pages = []
    google_pages = set()  # 0-based pages that used Google Translate
    is_deepl = isinstance(translator, DeeplWithGoogleFallback)
    total_pages = min(start_page + num_pages, doc.page_count) - start_page
    cache_hits = 0
    
    # Create a progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i, page_num in enumerate(range(start_page, min(start_page + num_pages, doc.page_count))):
        status_text.text(f"Translating page {page_num + 1}...")
        
        # Extract text content for cache key
        page = doc[page_num]
        text_content = page.get_text("text")
        
        # Check cache first using text content
        cache_key = get_cache_key(
            doc.metadata,
            page_num,
            translator_name,
            target_lang,
            text_content,
            text_color,
        )
        
        cached_doc = get_cached_translation(cache_key)
        
        if cached_doc is not None:
            translated_pages.append(cached_doc)
            remember_translated_page(page_num, cached_doc)
            cache_hits += 1
            logging.info(f"Cache hit: Using cached translation for page {page_num + 1}")
            status_text.text(f"Using cached translation for page {page_num + 1}")
        else:
            logging.info(f"Cache miss: Translating page {page_num + 1}")
            status_text.text(f"Translating page {page_num + 1} (not in cache)")
            
            # Create a new PDF document for this page
            new_doc = pymupdf.open()
            new_doc.insert_pdf(doc, from_page=page_num, to_page=page_num)
            page = new_doc[0]

            # Extract text blocks and translate via batch + block-level cache
            blocks = get_blocks(page)
            used_google = False
            if is_deepl:
                translator.current_page = page_num
                translated_texts, failed, used_google = (
                    _translate_blocks_deepl(
                        [b[4] for b in blocks], translator, target_lang
                    )
                )
            else:
                translated_texts, failed = translate_blocks(
                    [b[4] for b in blocks],
                    translator,
                    translator_name,
                    target_lang,
                )
            if failed:
                st.warning(
                    f"Page {page_num + 1}: {failed} block(s) failed to "
                    "translate; original text kept."
                )

            write_translated_page(
                page, blocks, translated_texts, text_color=text_color
            )

            # Save page-level PDF cache as a secondary cache layer.
            # Pages that needed Google are not cached as "DeepL" pages, so
            # they get a real DeepL translation once quota is back.
            if used_google:
                google_pages.add(page_num)
            else:
                save_translation_cache(new_doc, cache_key)
                logging.info(f"Cached new translation for page {page_num + 1}")
            translated_pages.append(new_doc)
            remember_translated_page(page_num, new_doc)
        
        # Update progress
        progress = (i + 1) / total_pages
        progress_bar.progress(progress)
    
    # Clear progress indicators and show summary
    progress_bar.empty()
    if cache_hits > 0:
        st.info(f"Used cache for {cache_hits} out of {total_pages} pages")

    st.session_state.last_google_pages = google_pages
    return translated_pages

def remember_translated_page(page_num: int, page_doc) -> None:
    """Keep each translated page so the user can download it later."""
    st.session_state.setdefault("done_pages", {})[page_num] = page_doc.tobytes()


def reset_done_pages_if_changed(signature: tuple) -> None:
    """Forget translated pages when the file or translation settings change,
    so a download never mixes pages made with different settings."""
    if st.session_state.get("done_pages_sig") != signature:
        st.session_state.done_pages_sig = signature
        st.session_state.done_pages = {}
        st.session_state.all_translated = False


def build_translated_pdf(done_pages: dict) -> bytes:
    """Merge translated pages (in page order) into one compressed PDF."""
    out = pymupdf.open()
    for page_num in sorted(done_pages):
        with pymupdf.open(stream=done_pages[page_num], filetype="pdf") as src:
            out.insert_pdf(src)
    data = out.tobytes(garbage=4, deflate=True, clean=True)
    out.close()
    return data


def get_page_image(page, scale=2):
    """Get high quality image from PDF page"""
    # 计算缩放后的尺寸
    zoom = scale
    mat = pymupdf.Matrix(zoom, zoom)
    
    # 使用较低分辨率渲染页面，但保持清晰度
    pix = page.get_pixmap(
        matrix=mat,
        alpha=False,
        colorspace="rgb",  # Use RGB instead of RGBA
    )
    
    return pix

def translate_all_pages(
    input_doc,
    output_doc,
    translator,
    progress_bar,
    batch_size=1,
    **kwargs
):
    """Translate all pages of the PDF document"""
    # Log translator information for full document translation
    logging.info(f"Starting full document translation with: {kwargs.get('translator_name', 'unknown')}")
    logging.info(f"Translator settings - source: {translator._source}, target: {translator._target}")

    total_pages = input_doc.page_count
    
    # Create a progress bar for overall progress
    status_text = st.empty()
    
    # Translate all pages using translate_pdf_pages
    translated_pages = translate_pdf_pages(
        input_doc,
        None,  # doc_bytes not needed as we're using text content for cache
        0,  # start from first page
        total_pages,  # translate all pages
        translator,
        kwargs.get('text_color', 'darkred'),
        kwargs.get('translator_name', 'google'),
        kwargs.get('target_lang', 'zh-CN')
    )
    
    # Combine all pages into one PDF. (Pages are also kept in
    # st.session_state.done_pages for the Download button.)
    for trans_doc in translated_pages:
        output_doc.insert_pdf(trans_doc)

    output_path = kwargs.get('output_path')
    if output_path:
        # linear=True is not supported by PyMuPDF >= 1.26, so it is not used
        output_doc.save(output_path, garbage=4, deflate=True, clean=True)

    return output_doc

@st.cache_data(ttl=60, show_spinner=False)
def cached_deepl_usage(api_key: str):
    return deepl_usage(api_key)


def recolor_mode(uploaded_file):
    """'Đổi màu chữ' mode: recolor the original PDF's text, no translation."""
    with st.sidebar:
        st.subheader("Đổi màu chữ")
        color = st.color_picker("Màu đích", value="#1A7F37")
        st.caption(
            "Chỉ đổi màu chữ của PDF gốc. Không dịch, không đổi nội dung, "
            "font, vị trí hay hình ảnh."
        )

    if uploaded_file is None:
        st.info("Tải một file PDF lên để đổi màu chữ.")
        return

    doc_bytes = uploaded_file.getvalue()
    doc = pymupdf.open(stream=doc_bytes)
    source_key = (uploaded_file.name, len(doc_bytes),
                  hashlib.sha256(doc_bytes).hexdigest())

    if st.button("Đổi màu chữ", type="primary"):
        with st.spinner("Đang đổi màu chữ..."):
            try:
                new_bytes, n_text = recolor_pdf_text(doc_bytes, color)
            except Exception as e:  # noqa: BLE001
                st.error(f"Không đổi được màu chữ: {e}")
                logging.exception("Recolor failed")
                return
        st.session_state.recolored = {
            "source": source_key, "color": color,
            "bytes": new_bytes, "n_text": n_text,
        }

    result = st.session_state.get("recolored")
    if not result or result["source"] != source_key:
        st.info(f"Chọn màu ở thanh bên rồi bấm **Đổi màu chữ** "
                f"({doc.page_count} trang).")
        return

    if result["n_text"] == 0:
        st.warning(
            "Không tìm thấy chữ trong PDF này (có thể là bản scan / ảnh), "
            "nên không có gì để đổi màu."
        )
    else:
        msg = f"Đã đổi màu chữ sang {result['color']}."
        if result["color"] != color:
            msg += " Bấm lại **Đổi màu chữ** để dùng màu mới đã chọn."
        st.success(msg)

    stem = uploaded_file.name.rsplit(".", 1)[0]
    st.download_button(
        "Tải PDF đã đổi màu",
        result["bytes"],
        file_name=f"{stem}_{result['color'].lstrip('#')}.pdf",
        mime="application/pdf",
        on_click="ignore",
    )

    new_doc = pymupdf.open(stream=result["bytes"])
    page_num = 0
    if doc.page_count > 1:
        page_num = st.number_input(
            "Xem trang", min_value=1, max_value=doc.page_count, value=1
        ) - 1
    col1, col2 = st.columns(2)
    with col1:
        st.header("Gốc")
        st.image(get_page_image(doc[page_num]).tobytes(),
                 caption=f"Page {page_num + 1}", use_container_width=True)
    with col2:
        st.header("Đã đổi màu")
        st.image(get_page_image(new_doc[page_num]).tobytes(),
                 caption=f"Page {page_num + 1}", use_container_width=True)


def init_session_state():
    """Initialize session state variables"""
    if 'current_page' not in st.session_state:
        st.session_state.current_page = 0
    if 'translation_started' not in st.session_state:
        st.session_state.translation_started = True
    if 'all_translated' not in st.session_state:
        st.session_state.all_translated = False
    if 'translated_doc' not in st.session_state:
        st.session_state.translated_doc = None
    if 'previous_file' not in st.session_state:
        st.session_state.previous_file = None
    if 'api_settings' not in st.session_state:
        st.session_state.api_settings = {}

def main():
    st.set_page_config(layout="wide", page_title="PDF Translator for Human")
    st.title("PDF Translator for Human")

    # Initialize session state
    init_session_state()

    # Sidebar configuration
    with st.sidebar:
        st.header("Settings")

        # Created before the new-file st.rerun() below so its value is kept
        mode = st.radio(
            "Chế độ",
            options=["Dịch PDF", "Đổi màu chữ"],
            horizontal=True,
            key="mode",
            help="'Đổi màu chữ' chỉ đổi màu chữ của PDF gốc, không dịch."
        )

        uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")
        
        # Reset session state when a new file is uploaded
        if uploaded_file is not None and (st.session_state.previous_file is None or 
                                        uploaded_file.name != st.session_state.previous_file):
            st.session_state.current_page = 0
            st.session_state.translation_started = True
            st.session_state.all_translated = False
            st.session_state.translated_doc = None
            st.session_state.previous_file = uploaded_file.name
            st.session_state.pop("deepl_state", None)
            st.rerun()

    if mode == "Đổi màu chữ":
        recolor_mode(uploaded_file)
        return

    with st.sidebar:
            
        # Add source language selection
        source_lang_name = st.selectbox(
            "Source Language",
            options=list(SOURCE_LANGUAGE_OPTIONS.keys()),
            index=0  # Default to English
        )
        source_lang = SOURCE_LANGUAGE_OPTIONS[source_lang_name]
        
        pages_per_load = st.number_input(
            "Pages per load",
            min_value=1,
            max_value=5,
            value=DEFAULT_PAGES_PER_LOAD
        )
        
        custom_color_label = "Tùy chọn màu…"
        color_choice = st.selectbox(
            "Translation Color",
            options=list(COLOR_MAP.keys()) + [custom_color_label],
            index=0,
            help="Màu chữ của bản dịch. Đổi màu không tốn thêm lượt dịch: "
                 "các đoạn đã dịch được lấy lại từ cache rồi vẽ màu mới."
        )
        if color_choice == custom_color_label:
            text_color = st.color_picker("Chọn màu chữ", value="#CC0000")
        else:
            text_color = color_choice
        
        target_lang = st.selectbox(
            "Target Language",
            options=list(LANGUAGE_OPTIONS.keys()),
            index=0  # Default to Tiếng Việt
        )
        target_lang_code = LANGUAGE_OPTIONS[target_lang]
        
        # Add translator selection
        st.subheader("Translator Settings")
        translator_options = ["DeepL", "Google", "OpenAI Compatible"]
        translator_type = st.radio(
            "Translator",
            options=translator_options,
            index={"DeepL": 0, "Google": 1}.get(TRANSLATOR_CONFIG["type"], 2),
            help="DeepL tự chuyển sang Google Translate khi hết quota."
        )

        # API Configuration based on translator selection
        if translator_type == "DeepL":
            deepl_key = st.text_input(
                "DeepL API Key",
                value=TRANSLATOR_CONFIG["deepl"]["default_api_key"],
                type="password",
                help="Key gói Free kết thúc bằng ':fx'. Lấy key tại "
                     "https://www.deepl.com/your-account/keys"
            ).strip()
            st.session_state.api_settings['deepl_api_key'] = deepl_key
            if not deepl_key:
                st.caption("Chưa có key: sẽ dùng Google Translate.")
            else:
                usage = cached_deepl_usage(deepl_key)
                if usage and usage.get("character_limit"):
                    used = usage.get("character_count", 0)
                    limit = usage["character_limit"]
                    st.progress(min(used / limit, 1.0))
                    st.caption(
                        f"DeepL đã dùng {used:,} / {limit:,} ký tự "
                        f"(còn {max(limit - used, 0):,})"
                    )
            gcloud_key = st.text_input(
                "Google Cloud API Key (dự phòng, tùy chọn)",
                value=TRANSLATOR_CONFIG["deepl"]["google_cloud_api_key"],
                type="password",
                help="Dùng Cloud Translation API khi DeepL hết quota. "
                     "Không có key thì dùng Google Translate miễn phí."
            ).strip()
            st.session_state.api_settings['google_cloud_key'] = gcloud_key
            fallback_box = st.empty()
        elif translator_type == "OpenAI Compatible":
            api_key = st.text_input(
                "API Key",
                value=TRANSLATOR_CONFIG["openai"]["default_api_key"],
                type="password"
            )
            api_base = st.text_input(
                "API Base URL",
                value=TRANSLATOR_CONFIG["openai"]["default_api_base"]
            )
            model = st.text_input(
                "Model Name",
                value=TRANSLATOR_CONFIG["openai"]["default_model"]
            )
            
            # Store API settings
            st.session_state.api_settings.update({
                'api_key': api_key,
                'api_base': api_base,
                'model': model
            })
        else:  # Google Translator
            # No configuration needed for Google Translator
            st.session_state.api_settings.update({
                'api_base': TRANSLATOR_CONFIG["google"]["default_api_base"]
            })

    # Main content area
    if uploaded_file is not None:
        doc_bytes = uploaded_file.read()
        doc = pymupdf.open(stream=doc_bytes)
        reset_done_pages_if_changed((
            uploaded_file.name, len(doc_bytes), source_lang,
            target_lang_code, translator_type, text_color,
        ))
        notice_box = st.empty()

        # Create two columns for side-by-side display
        col1, col2 = st.columns(2)
        
        # Display original pages
        with col1:
            st.header("Original")
            for page_num in range(st.session_state.current_page,
                                min(st.session_state.current_page + pages_per_load, doc.page_count)):
                page = doc[page_num]
                pix = get_page_image(page)
                st.image(pix.tobytes(), caption=f"Page {page_num + 1}", use_container_width=True)
        
        # Translation column
        with col2:
            st.header("Translated")
            
            try:
                # Initialize translator based on user selection
                translator = make_translator(
                    translator_type, source_lang, target_lang_code
                )

                # Translate current batch of pages
                translated_pages = translate_pdf_pages(
                    doc,
                    doc_bytes,
                    st.session_state.current_page,
                    pages_per_load,
                    translator,
                    text_color,
                    translator_type,
                    target_lang_code
                )
                
                # Display translated pages
                for i, trans_doc in enumerate(translated_pages):
                    page = trans_doc[0]
                    pix = get_page_image(page)
                    page_num = st.session_state.current_page + i
                    caption = f"Page {page_num + 1}"
                    if translator_type == "DeepL":
                        caption += " · " + page_engine_label(page_num)
                    st.image(pix.tobytes(), caption=caption, use_container_width=True)

                if translator_type == "DeepL":
                    show_fallback_notice(notice_box)
                    show_fallback_notice(fallback_box)
            
            except Exception as e:
                st.error(f"Translation error: {str(e)}")
                logging.error(f"Translation error: {str(e)}")
                return

        # Navigation and action buttons
        st.markdown("---")  # Add a separator
        button_col1, button_col2, button_col3, button_col4 = st.columns(4)
        
        # Previous Pages button
        with button_col1:
            if st.session_state.current_page > 0:
                if st.button("Previous Pages", use_container_width=True):
                    st.session_state.current_page = max(0, st.session_state.current_page - pages_per_load)
                    st.rerun()
            else:
                st.button("Previous Pages", disabled=True, use_container_width=True)
        
        # Next Pages button
        with button_col2:
            if st.session_state.current_page + pages_per_load < doc.page_count:
                if st.button("Next Pages", use_container_width=True):
                    st.session_state.current_page = min(
                        doc.page_count - 1,
                        st.session_state.current_page + pages_per_load
                    )
                    st.rerun()
            else:
                st.button("Next Pages", disabled=True, use_container_width=True)
        
        # Translate All button
        with button_col3:
            if st.button("Translate All", 
                        disabled=st.session_state.all_translated,
                        use_container_width=True):
                try:
                    # Initialize translator based on user selection
                    translator = make_translator(
                        translator_type, source_lang, target_lang_code
                    )

                    # Translate all pages (kept in session for Download)
                    translate_all_pages(
                        doc,
                        pymupdf.open(),
                        translator,
                        st.empty(),
                        pages_per_load,
                        text_color=text_color,
                        translator_name=translator_type,
                        target_lang=target_lang_code,
                    )

                    st.session_state.all_translated = True
                    st.rerun()
                except Exception as e:
                    st.error(f"Translation error: {str(e)}")
                    logging.error(f"Translation error: {str(e)}")
                    return
        
        # Download button
        with button_col4:
            done_pages = dict(st.session_state.get("done_pages", {}))
            n_done = len(done_pages)
            if n_done == 0:
                st.button("Download", disabled=True, use_container_width=True,
                          help="Chưa có trang nào được dịch.")
            else:
                complete = n_done >= doc.page_count
                stem = uploaded_file.name.rsplit(".", 1)[0]
                if complete:
                    label = "Tải bản dịch (đầy đủ)"
                    file_name = f"{stem}_{target_lang_code}.pdf"
                else:
                    label = f"Tải bản dịch ({n_done}/{doc.page_count} trang)"
                    file_name = f"{stem}_{target_lang_code}_{n_done}-trang.pdf"
                st.download_button(
                    label,
                    # built only when clicked; a snapshot of the pages so far
                    lambda pages=done_pages: build_translated_pdf(pages),
                    file_name=file_name,
                    mime="application/pdf",
                    on_click="ignore",
                    use_container_width=True,
                    help=None if complete else
                    "Chỉ gồm các trang đã dịch. Bấm 'Translate All' để "
                    "dịch và tải toàn bộ tài liệu.",
                )
    else:
        st.info("Please upload a PDF file to begin translation")


    # 使用Google翻译（默认）：
    # streamlit run app.py

    # 使用Google翻译并指定API base：
    # streamlit run app.py --translator google --api-base https://translate.googleapis.com

    # 使用OpenAI兼容模型：
    # python app.py --translator openai --model default_model --api-key sk-xxx --api-base http://localhost:8080/v1

    # 使用OpenAI翻译并指定API base：
    # python app.py --translator openai --api-base https://api.openai.com/v1 --model gpt-4o-mini --api-key sk-xxx


if __name__ == "__main__":
    args = parse_args()
    update_translator_config(args)
    main() 