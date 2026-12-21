"""DeepL translator that switches to Google when DeepL runs out.

Fallback chain: DeepL -> Google Cloud Translation API (if a key is given)
-> free Google Translate. DeepL is used while its quota lasts. When DeepL
answers that the quota is used up (HTTP 456), or the key is rejected / the
language is unsupported, the translator switches to Google for the rest of
the session and remembers the page where the switch happened. The same
happens between Google Cloud and the free Google Translate.
"""

import logging
import time
from typing import Callable, List, Optional

import requests

from deep_translator import GoogleTranslator

DEEPL_FREE_URL = "https://api-free.deepl.com/v2/"
DEEPL_PRO_URL = "https://api.deepl.com/v2/"

# DeepL limits: at most 50 texts and 128 KiB per /translate request.
_MAX_TEXTS_PER_REQUEST = 50
_MAX_CHARS_PER_REQUEST = 100_000

GCLOUD_URL = "https://translation.googleapis.com/language/translate/v2"
# Cloud Translation v2 limits: 128 texts per request; keep requests small.
_GCLOUD_MAX_TEXTS = 100
_GCLOUD_MAX_CHARS = 25_000

ENGINE_DEEPL = "DeepL"
ENGINE_GCLOUD = "Google Cloud"
ENGINE_GOOGLE = "Google"


class DeeplUnavailable(Exception):
    """DeepL can no longer be used in this session (quota, key, language)."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class GoogleCloudUnavailable(DeeplUnavailable):
    """Google Cloud Translation can no longer be used in this session."""


def deepl_base_url(api_key: str) -> str:
    """Free-plan keys end with ':fx' and use a different host."""
    return DEEPL_FREE_URL if api_key.strip().endswith(":fx") else DEEPL_PRO_URL


def deepl_usage(api_key: str, timeout: float = 10) -> Optional[dict]:
    """Return {'character_count': int, 'character_limit': int} or None."""
    try:
        resp = requests.get(
            deepl_base_url(api_key) + "usage",
            headers={"Authorization": f"DeepL-Auth-Key {api_key.strip()}"},
            timeout=timeout,
        )
        if resp.status_code == 200:
            return resp.json()
        logging.warning("DeepL usage check failed: HTTP %s", resp.status_code)
    except requests.RequestException as exc:
        logging.warning("DeepL usage check failed: %s", exc)
    return None


def _deepl_lang(code: str, is_target: bool) -> Optional[str]:
    if not code or code == "auto":
        return None
    code = code.upper()
    if is_target:
        # DeepL wants a regional variant for a few target languages.
        return {"EN": "EN-US", "PT": "PT-BR", "ZH-CN": "ZH-HANS",
                "ZH-TW": "ZH-HANT"}.get(code, code)
    return code.split("-")[0]


class DeeplWithGoogleFallback:
    """Translate with DeepL; fall back to Google Translate when it is out.

    `state` is a dict that survives Streamlit reruns (e.g. a sub-dict of
    st.session_state). It holds:
      - exhausted: bool, DeepL is no longer used
      - reason: why DeepL was dropped
      - gcloud_exhausted / gcloud_reason: same for Google Cloud
      - fallback_from_page: first page (1-based) translated with Google
      - google_pages: set of pages (1-based) that used Google
      - page_engines: {page: set of Google engines used on it}
    """

    def __init__(
        self,
        api_key: str,
        source: str = "en",
        target: str = "vi",
        state: Optional[dict] = None,
        on_switch: Optional[Callable[[int, str], None]] = None,
        timeout: float = 60,
        google_cloud_key: str = "",
    ):
        self.api_key = (api_key or "").strip()
        self._source = source
        self._target = target
        self.model = "deepl-v2"
        self.state = state if state is not None else {}
        self.state.setdefault("exhausted", not self.api_key)
        self.state.setdefault(
            "reason", "" if self.api_key else "Chưa nhập DeepL API key"
        )
        self.gcloud_key = (google_cloud_key or "").strip()
        self.state.setdefault("gcloud_exhausted", not self.gcloud_key)
        self.state.setdefault("gcloud_reason", "")
        self.state.setdefault("fallback_from_page", None)
        self.state.setdefault("google_pages", set())
        self.state.setdefault("page_engines", {})
        self.on_switch = on_switch
        self.timeout = timeout
        self.current_page: Optional[int] = None  # 0-based, set by caller
        self.last_engines: List[str] = []
        self.google = GoogleTranslator(source=source, target=target)
        self._session = requests.Session()

    # ------------------------------------------------------------------ state
    @property
    def exhausted(self) -> bool:
        return bool(self.state.get("exhausted"))

    def _switch_to_google(self, reason: str) -> None:
        if not self.state.get("exhausted"):
            logging.warning("DeepL disabled: %s", reason)
        self.state["exhausted"] = True
        self.state["reason"] = reason

    @property
    def gcloud_exhausted(self) -> bool:
        return bool(self.state.get("gcloud_exhausted"))

    def mark_google_used(self, engine: str = ENGINE_GOOGLE) -> None:
        """Record that the current page used Google (also for cache hits)."""
        self._mark_google_used(engine)

    def _mark_google_used(self, engine: str) -> None:
        if self.current_page is None:
            return
        page = self.current_page + 1
        self.state["google_pages"].add(page)
        self.state["page_engines"].setdefault(page, set()).add(engine)
        first = self.state.get("fallback_from_page")
        if first is None or page < first:
            self.state["fallback_from_page"] = page
            if self.on_switch:
                self.on_switch(page, self.state.get("reason", ""))

    # ----------------------------------------------------------------- DeepL
    def _deepl_request(self, texts: List[str]) -> List[str]:
        body = {
            "text": texts,
            "target_lang": _deepl_lang(self._target, is_target=True),
            "preserve_formatting": True,
        }
        src = _deepl_lang(self._source, is_target=False)
        if src:
            body["source_lang"] = src

        last_error = ""
        for attempt in range(3):
            try:
                resp = self._session.post(
                    deepl_base_url(self.api_key) + "translate",
                    json=body,
                    headers={
                        "Authorization": f"DeepL-Auth-Key {self.api_key}"
                    },
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:
                last_error = f"Lỗi kết nối DeepL: {exc}"
                time.sleep(2 ** attempt)
                continue

            code = resp.status_code
            if code == 200:
                return [t["text"] for t in resp.json()["translations"]]
            if code == 456:
                raise DeeplUnavailable("DeepL đã hết quota (hết ký tự)")
            if code == 403:
                raise DeeplUnavailable("DeepL API key không hợp lệ")
            if code == 400:
                raise DeeplUnavailable(
                    f"DeepL từ chối yêu cầu (HTTP 400): {resp.text[:200]}"
                )
            if code in (429, 500, 502, 503, 504, 529):
                last_error = f"DeepL lỗi tạm thời (HTTP {code})"
                time.sleep(2 ** attempt)
                continue
            raise DeeplUnavailable(f"DeepL lỗi HTTP {code}: {resp.text[:200]}")

        raise DeeplUnavailable(last_error or "DeepL không phản hồi")

    def _deepl_batch(self, texts: List[str]) -> List[str]:
        out: List[str] = []
        chunk: List[str] = []
        size = 0
        for text in texts:
            if chunk and (
                len(chunk) >= _MAX_TEXTS_PER_REQUEST
                or size + len(text) > _MAX_CHARS_PER_REQUEST
            ):
                out.extend(self._deepl_request(chunk))
                chunk, size = [], 0
            chunk.append(text)
            size += len(text)
        if chunk:
            out.extend(self._deepl_request(chunk))
        return out

    # ---------------------------------------------------------------- Google
    def _gcloud_request(self, texts: List[str]) -> List[str]:
        body = {"q": texts, "target": self._target, "format": "text"}
        if self._source and self._source != "auto":
            body["source"] = self._source

        last_error = ""
        for attempt in range(3):
            try:
                resp = self._session.post(
                    GCLOUD_URL,
                    json=body,
                    headers={"X-goog-api-key": self.gcloud_key},
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:
                last_error = f"Lỗi kết nối Google Cloud: {exc}"
                time.sleep(2 ** attempt)
                continue

            code = resp.status_code
            if code == 200:
                return [
                    t["translatedText"]
                    for t in resp.json()["data"]["translations"]
                ]
            try:
                msg = resp.json()["error"]["message"]
            except Exception:  # noqa: BLE001
                msg = resp.text[:200]
            if code in (429, 500, 502, 503, 504):
                last_error = f"Google Cloud lỗi tạm thời (HTTP {code}): {msg}"
                time.sleep(2 ** attempt)
                continue
            if code == 403:
                raise GoogleCloudUnavailable(
                    f"Google Cloud hết quota hoặc chưa bật API/billing: {msg}"
                )
            if code == 400 and "key" in msg.lower():
                raise GoogleCloudUnavailable(
                    "Google Cloud API key không hợp lệ"
                )
            raise GoogleCloudUnavailable(
                f"Google Cloud lỗi HTTP {code}: {msg}"
            )
        raise GoogleCloudUnavailable(last_error or "Google Cloud không phản hồi")

    def _gcloud_batch(self, texts: List[str]) -> List[str]:
        out: List[str] = []
        chunk: List[str] = []
        size = 0
        for text in texts:
            if chunk and (
                len(chunk) >= _GCLOUD_MAX_TEXTS
                or size + len(text) > _GCLOUD_MAX_CHARS
            ):
                out.extend(self._gcloud_request(chunk))
                chunk, size = [], 0
            chunk.append(text)
            size += len(text)
        if chunk:
            out.extend(self._gcloud_request(chunk))
        return out

    def _google_batch(self, texts: List[str]):
        """Google Cloud first (if keyed), else free Google Translate.

        Returns (translations, engine).
        """
        if not self.gcloud_exhausted:
            try:
                result = self._gcloud_batch(texts)
                self._mark_google_used(ENGINE_GCLOUD)
                return result, ENGINE_GCLOUD
            except GoogleCloudUnavailable as exc:
                logging.warning("Google Cloud disabled: %s", exc.reason)
                self.state["gcloud_exhausted"] = True
                self.state["gcloud_reason"] = exc.reason
        return self._free_google_batch(texts), ENGINE_GOOGLE

    def _free_google_batch(self, texts: List[str]) -> List[Optional[str]]:
        self._mark_google_used(ENGINE_GOOGLE)
        out = []
        for text in texts:
            try:
                out.append(self.google.translate(text) or None)
            except Exception as exc:  # noqa: BLE001
                logging.error("Google translate failed: %s", exc)
                out.append(None)  # caller keeps the original text
        return out

    # ------------------------------------------------------------ public API
    def translate_batch(self, texts: List[str]) -> List[Optional[str]]:
        """Translate texts; `last_engines` tells which engine did each one.

        An item is None when Google failed for it (DeepL fails as a whole).
        """
        if not texts:
            self.last_engines = []
            return []
        if not self.exhausted:
            try:
                result = self._deepl_batch(texts)
                self.last_engines = [ENGINE_DEEPL] * len(texts)
                return result
            except DeeplUnavailable as exc:
                # A partly-sent batch is simply redone with Google so a
                # block is never half DeepL / half Google.
                self._switch_to_google(exc.reason)
        result, engine = self._google_batch(texts)
        self.last_engines = [engine] * len(texts)
        return result

    def translate(self, text: str) -> str:
        out = self.translate_batch([text])[0]
        return text if out is None else out
