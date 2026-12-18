#!/usr/bin/env python3
"""
assess.py — LLM-based quality assessment and correction of CSV match results.

Stage 2 of the pipeline: takes the CSV produced by resolve.py (Stage 1),
evaluates each assignment via LLM, runs global search for unresolved entries,
and corrects low-quality matches.

Examples
--------
# Assess all rows (full assessment + global search):
python assess.py --xml Chartres-N-D.xml --csv Chartres-N-D_INDEX_RESOLVED_v8.csv --n 0 --global-search

# Assess only LOW + UNRESOLVED rows:
python assess.py --xml Chartres-N-D.xml --csv Chartres-N-D_INDEX_RESOLVED_v8.csv --n 0 --confidence LOW,UNRESOLVED

# Assess only UNRESOLVED:
python assess.py --xml Chartres-N-D.xml --csv Chartres-N-D_INDEX_RESOLVED_v8.csv --n 0 --confidence UNRESOLVED --window 4
"""

import argparse
import csv
import difflib
import json
import os
import random
import re
import sys
import threading
import time
import unicodedata

import pandas as pd
import requests

# ── Ensure UTF-8 on Windows ──
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ── XML parser ──
try:
    from lxml import etree as ET

    USING_LXML = True
except ImportError:
    from xml.etree import ElementTree as ET  # type: ignore[assignment]

    USING_LXML = False

# ============================================================
# TEI / XML helpers
# ============================================================

TEI = "{http://www.tei-c.org/ns/1.0}"
XML_NS = "{http://www.w3.org/XML/1998/namespace}"
NS = {"tei": "http://www.tei-c.org/ns/1.0"}

G, Y, R, W, B = "\033[92m", "\033[93m", "\033[91m", "\033[0m", "\033[94m"

# ============================================================
# LLM settings
# ============================================================

LLM_BACKEND = "gemini"
GEMINI_MODEL = "gemini-2.5-flash"

USE_VERTEX_AI = True
VERTEX_PROJECT = "cartulaire"
VERTEX_LOCATION = "global"
DEFAULT_GEMINI_WORKERS = 16

BASE_SLEEP_SEC = 1.2
MAX_RETRIES_429 = 10

# ── ILaaS (OpenAI-compatible) ──
ILAAS_BASE_URL = "https://llm.ilaas.fr/v1"
ILAAS_MODEL = "qwen-3-30b"  # set via --model ou auto-détecté depuis /models
ILAAS_API_KEY = ""  # set via env var ILAAS_API_KEY ou --ilaas-key
ILAAS_TIMEOUT = 300

# ── vLLM (OpenAI-compatible) ──
VLLM_BASE_URL = "http://localhost:8000"
VLLM_MODEL = "Qwen/Qwen2.5-72B-Instruct-AWQ"
VLLM_TIMEOUT = 300

# Global semaphore for single-backend calls; Gemini uses per-key semaphores
API_SEM = threading.BoundedSemaphore(1)

# ── Per-key Gemini clients + semaphores (populated in main) ──
_gemini_clients: list = []  # list of (client, semaphore) tuples
_gemini_key_idx = 0
_gemini_key_lock = threading.Lock()


def _get_next_gemini_client():
    """Round-robin across available Gemini clients."""
    global _gemini_key_idx
    with _gemini_key_lock:
        idx = _gemini_key_idx % len(_gemini_clients)
        _gemini_key_idx += 1
    return _gemini_clients[idx]  # (client, semaphore)


def _make_gemini_client():
    from google import genai

    client = genai.Client(
        vertexai=True,
        project=VERTEX_PROJECT,
        location=VERTEX_LOCATION,
    )

    sem = threading.BoundedSemaphore(1)
    return (client, sem)


# ============================================================
# Minimal XML act loading (self-contained)
# ============================================================


def _find_all(root, xpath: str):
    """Namespace-aware findall."""
    try:
        return root.findall(xpath, NS)
    except Exception:
        return root.findall(xpath)


def _detect_tome_from_filename(xml_path: str):
    m = re.search(r"tome[_\s-]*(\d+)", os.path.basename(xml_path), re.IGNORECASE)
    return int(m.group(1)) if m else None


def _detect_tome_from_pb(root) -> int | None:
    for pb in root.iter(f"{TEI}pb"):
        n = pb.get("n", "")
        m = re.match(r"t(\d+)", n)
        if m:
            return int(m.group(1))
    return None


def _reference_page(value: str, tome: int = 1) -> str:
    """Normalise TEI and CSV page keys while preserving suffixes such as bis."""
    match = re.fullmatch(r"(?:(?:t?(\d+)_p?))?(\d+)([a-z]*)", str(value or "").strip().lower())
    if not match:
        return ""
    volume, page, suffix = match.groups()
    return f"t{int(volume or tome)}_p{int(page):03d}{suffix}"


def _transcription_by_page(article, tome: int) -> dict[str, str]:
    pages: dict[str, list[str]] = {}
    page = ""

    def walk(element, in_body: bool = False) -> None:
        nonlocal page
        if not isinstance(element.tag, str) or element.tag == f"{TEI}note":
            return
        if element.tag == f"{TEI}pb":
            page = _reference_page(element.get("n", ""), tome)
            if page:
                pages.setdefault(page, [])
            return
        in_body = in_body or element.tag == f"{TEI}body"
        if page and in_body and element.text:
            pages[page].append(element.text)
        for child in element:
            walk(child, in_body)
            if page and in_body and child.tail:
                pages[page].append(child.tail)
        if page and in_body and element.tag in (f"{TEI}p", f"{TEI}head", f"{TEI}l"):
            pages[page].append(" ")

    walk(article)
    return {key: " ".join("".join(parts).split()) for key, parts in pages.items()}


def _context_for_page(act: dict, page: str) -> str:
    return act.get("page_texts", {}).get(page) or act["text"]


def _page_for_row(row: dict) -> str:
    return _reference_page(row.get("page_code") or "") or _reference_page(row.get("ref_n") or "")


def _collect_witness_texts(art) -> list[str]:
    witnesses: list[str] = []
    for wit_group in art.findall(f".//{TEI}listWit"):
        for wit in wit_group.findall(f".//{TEI}witness"):
            txt = " ".join("".join(wit.itertext()).split()).strip()
            if txt:
                witnesses.append(txt)
    return witnesses


def strip_editorial_metadata(text: str, witness_texts: list[str] | None = None) -> str:
    if witness_texts:
        for wt in witness_texts:
            if wt and wt in text:
                text = text.replace(wt, " ")
    text = re.sub(r"\b(Original|Copie|Vidimus)\b[^.]*\.", " ", text)
    text = re.sub(r"\bINDIQUE:[^.]*\.", " ", text)
    text = re.sub(
        r"\b(Bibl\.\s*nat\.|Arch\.\s*nat\.|Archives|Bibliothèque)\b[^.]*\.", " ", text
    )
    return " ".join(text.split())


def load_acts(xml_path: str) -> dict[str, dict]:
    """Load acts from a TEI XML, keyed by full_id (e.g. 'Chartres-N-D_0072')."""
    if not os.path.exists(xml_path):
        print(f"{R}❌ XML introuvable: {xml_path}{W}")
        return {}

    print(f"{B}📖 Loading XML: {xml_path}{W}")
    if USING_LXML:
        parser = ET.XMLParser(recover=True, encoding="utf-8")
        tree = ET.parse(xml_path, parser=parser)
    else:
        tree = ET.parse(xml_path)
    root = tree.getroot()

    tome = _detect_tome_from_filename(xml_path)
    if tome is None:
        tome = _detect_tome_from_pb(root)
    if tome is None:
        tome = 1

    acts: dict[str, dict] = {}

    articles = _find_all(root, './/tei:text[@subtype="article"]')
    appendix_pieces = _find_all(root, './/tei:back/tei:div[@type="appendice"]/tei:div')
    for art in [*articles, *appendix_pieces]:
        full_id = art.get(f"{XML_NS}id") or art.get("id")
        if not full_id:
            continue

        full_text = " ".join("".join(art.itertext()).split())
        body_elems = art.findall(f".//{TEI}body")
        body_text = ""
        if body_elems:
            body_text = " ".join("".join(body_elems[0].itertext()).split())

        front_text = ""
        for arg_elem in art.findall(f".//{TEI}front//{TEI}argument"):
            front_text += " " + " ".join("".join(arg_elem.itertext()).split())
        front_text = front_text.strip()

        combined = full_text if full_text else body_text
        if not combined:
            continue

        witness_texts = _collect_witness_texts(art)
        combined = strip_editorial_metadata(combined, witness_texts)

        acts[full_id] = {
            "full_id": full_id,
            "text": combined,
            "text_front": front_text,
            "page_texts": _transcription_by_page(art, tome),
        }

    print(f"{G}✅ Loaded {len(acts)} acts from {xml_path}{W}")
    return acts


# ============================================================
# LLM infrastructure (standalone)
# ============================================================


def robust_json_load(s: str):
    if not s:
        return None

    s = str(s).strip()
    # Strip <think>...</think> / <thought>...</thought> reasoning blocks (Qwen3 / Gemma)
    s = re.sub(r"<(?:think|thought)>.*?</(?:think|thought)>", "", s, flags=re.DOTALL | re.IGNORECASE).strip()
    # Strip Markdown fences (common with vLLM / open-source models)
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*```$", "", s)

    try:
        return json.loads(s)
    except Exception:
        pass

    m = re.search(r"(\{.*\}|\[.*\])", s, flags=re.DOTALL)
    if m:
        raw = m.group(1)
        try:
            return json.loads(raw)
        except Exception:
            # Retry once after removing trailing commas before } or ]
            try:
                return json.loads(re.sub(r",\s*([}\]])", r"\1", raw))
            except Exception:
                return None
    return None


def _safe_bool(val, default: bool = True) -> bool:
    """Safely coerce a value to bool — handles 'false'/'true' strings from LLM."""
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.lower().strip() not in ("false", "0", "no", "non")
    return bool(val)


def _sleep_with_jitter(base: float, retry: int):
    t = min(base * (2**retry), 60.0) + random.uniform(0.0, 0.35)
    time.sleep(t)


def _call_gemini(client, prompt: str, base_sleep_sec: float, retry: int, sem=None):
    if sem is None:
        sem = API_SEM
    try:
        with sem:
            if retry == 0:
                time.sleep(base_sleep_sec + random.uniform(0.0, 0.25))
            else:
                _sleep_with_jitter(base_sleep_sec, retry)
            resp = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config={"response_mime_type": "application/json", "temperature": 0},
            )
        return robust_json_load(getattr(resp, "text", "") or "")
    except Exception as e:
        msg = str(e)
        if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
            if retry < MAX_RETRIES_429:
                return _call_gemini(client, prompt, base_sleep_sec, retry + 1, sem=sem)
        return None


def _call_ilaas(prompt: str, retry: int = 0):
    """Call ILaaS OpenAI-compatible /chat/completions endpoint with retries on transient/JSON errors."""
    max_transient_retries = 4
    max_json_retries = 2
    resp = None
    try:
        with API_SEM:
            if retry > 0:
                _sleep_with_jitter(BASE_SLEEP_SEC, retry)
            headers = {
                "Authorization": f"Bearer {ILAAS_API_KEY}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": ILAAS_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "max_tokens": 4096,
                "temperature": 0,
                "response_format": {"type": "json_object"},
            }
            resp = requests.post(
                f"{ILAAS_BASE_URL}/chat/completions",
                headers=headers,
                json=payload,
                timeout=ILAAS_TIMEOUT,
            )
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
        parsed = robust_json_load(content)
        if parsed is None and retry < max_json_retries:
            return _call_ilaas(prompt, retry + 1)
        return parsed
    except requests.exceptions.HTTPError:
        code = getattr(resp, "status_code", None)
        if code == 429 and retry < MAX_RETRIES_429:
            return _call_ilaas(prompt, retry + 1)
        if code in (500, 502, 503, 504) and retry < max_transient_retries:
            return _call_ilaas(prompt, retry + 1)
        print(
            f"\n⚠️  ILaaS HTTP {code}: {getattr(resp, 'text', '')[:300]}",
            file=sys.stderr,
        )
        return None
    except (
        requests.exceptions.Timeout,
        requests.exceptions.ConnectionError,
        requests.exceptions.ChunkedEncodingError,
        requests.exceptions.JSONDecodeError,
        ValueError,
        KeyError,
    ) as e:
        if retry < max_transient_retries:
            return _call_ilaas(prompt, retry + 1)
        print(f"\n⚠️  ILaaS error (after {retry} retries): {type(e).__name__}: {e}", file=sys.stderr)
        return None
    except Exception as e:
        print(f"\n⚠️  ILaaS error: {type(e).__name__}: {e}", file=sys.stderr)
        return None


def _call_vllm(base_url: str, prompt: str, retry: int = 0):
    """Call vLLM OpenAI-compatible /v1/chat/completions endpoint."""
    try:
        with API_SEM:
            if retry > 0:
                _sleep_with_jitter(BASE_SLEEP_SEC, retry)
            payload = {
                "model": VLLM_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": 4096,
                "response_format": {"type": "json_object"},
            }
            resp = requests.post(
                f"{base_url}/v1/chat/completions",
                json=payload,
                timeout=VLLM_TIMEOUT,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            return robust_json_load(content)
    except requests.exceptions.HTTPError:
        if resp.status_code == 429 and retry < MAX_RETRIES_429:  # type: ignore
            _sleep_with_jitter(BASE_SLEEP_SEC, retry)
            return _call_vllm(base_url, prompt, retry + 1)
        print(f"\n⚠️  vLLM HTTP {resp.status_code}: {resp.text[:300]}", file=sys.stderr)
        return None
    except Exception as e:
        print(f"\n⚠️  vLLM error: {e}", file=sys.stderr)
        return None


def call_llm_json(client, prompt: str, base_sleep_sec: float = 1.2):
    if LLM_BACKEND == "ilaas":
        return _call_ilaas(prompt)
    if LLM_BACKEND == "vllm":
        return _call_vllm(client or VLLM_BASE_URL, prompt)
    # If multi-key mode: client may be None, pick round-robin
    if _gemini_clients:
        c, sem = _get_next_gemini_client()
        return _call_gemini(c, prompt, base_sleep_sec=base_sleep_sec, retry=0, sem=sem)
    return _call_gemini(client, prompt, base_sleep_sec=base_sleep_sec, retry=0)


def get_client():
    if LLM_BACKEND == "gemini":
        from google import genai

        return genai.Client(
            vertexai=True,
            project=VERTEX_PROJECT,
            location=VERTEX_LOCATION,
        )

    elif LLM_BACKEND == "ilaas":
        global ILAAS_MODEL, ILAAS_API_KEY
        if not ILAAS_API_KEY:
            ILAAS_API_KEY = os.environ.get("ILAAS_API_KEY", "").strip()
        if not ILAAS_API_KEY:
            raise RuntimeError(
                "Variable d'environnement ILAAS_API_KEY manquante.\n"
                "Windows : set ILAAS_API_KEY=TA_CLE\n"
                "Linux/Mac : export ILAAS_API_KEY=TA_CLE"
            )
        if not ILAAS_MODEL:
            try:
                r = requests.get(
                    f"{ILAAS_BASE_URL}/models",
                    headers={"Authorization": f"Bearer {ILAAS_API_KEY}"},
                    timeout=10,
                )
                r.raise_for_status()
                models = r.json().get("data", [])
                if models:
                    ILAAS_MODEL = models[0]["id"]
                    print(f"{G}✅ ILaaS OK — model auto-détecté: {ILAAS_MODEL}{W}")
                else:
                    raise RuntimeError("Aucun modèle disponible sur ILaaS.")
            except Exception as e:
                raise RuntimeError(f"Cannot reach ILaaS at {ILAAS_BASE_URL}: {e}")
        else:
            print(f"{G}✅ ILaaS OK — model: {ILAAS_MODEL}{W}")
        return "ilaas"

    elif LLM_BACKEND == "vllm":
        global VLLM_MODEL
        try:
            r = requests.get(f"{VLLM_BASE_URL}/v1/models", timeout=10)
            r.raise_for_status()
            models = [m["id"] for m in r.json().get("data", [])]
            if models:
                print(f"{G}✅ vLLM OK — models: {models}{W}")
                if VLLM_MODEL not in models:
                    VLLM_MODEL = models[0]
                    print(f"{Y}   Using model: {VLLM_MODEL}{W}")
            else:
                print(f"{Y}⚠️  vLLM returned no models{W}")
        except Exception as e:
            raise RuntimeError(f"Cannot reach vLLM at {VLLM_BASE_URL}: {e}")
        return VLLM_BASE_URL

    raise ValueError(f"Unknown LLM_BACKEND: {LLM_BACKEND!r}")


# ============================================================
# Helper: context extraction for LLM prompts
# ============================================================

# ── Backend-aware context limits (input chars, conservative) ──
# 1 token ≈ 3.5 chars for French/Latin  →  safe char budgets
CONTEXT_LIMITS: dict[str, int] = {
    "gemini": 800_000,  # Gemini 2.x: 1M tokens → ~800K chars (safe)
    "vllm": 350_000,  # Qwen 128K tokens → ~350K chars
    "ilaas": 80_000,  # Unknown model, assume 32K tokens → ~80K chars
}
PROMPT_TEMPLATE_OVERHEAD = 3_000  # chars reserved for instructions/JSON schema
FULL_TEXT_CHUNK_SIZE = 6_000  # chars per chunk when splitting a long act
FULL_TEXT_CHUNK_OVERLAP = 1_500  # overlap between consecutive chunks

MAX_ACT_CHARS = 4000

RETRY_WINDOW_MULTIPLIER = 2
RETRY_MAX_ACTS = 12
RETRY_CURRENT_ACT_BUDGET = 8000


def _strip_accents_fold(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def _parse_label_keywords(item_label: str) -> list[str]:
    # keep ';' splitting (variants) + also punctuation
    parts = re.split(r"[(),;–—\-]", item_label)
    words: list[str] = []
    STOP = {
        "de",
        "du",
        "des",
        "le",
        "la",
        "les",
        "et",
        "ou",
        "dit",
        "dite",
        "fils",
        "fille",
        "femme",
        "veuve",
        "seigneur",
        "comte",
        "comtesse",
        "abbé",
        "prieur",
        "dame",
        "sieur",
        "roi",
        "reine",
        "duc",
        "évêque",
        # anti faux-positifs toponymiques / mots faibles
        "sur",
        "sous",
        "lez",
        "lès",
        "près",
        "pres",
        "saint",
        "sainte",
        "sanctus",
        "sancta",
        "pays",
        "paroisse",
        "cancellarius",
        "cancellario",
        "cancellarii",
        "archiepiscopus",
        "archiepiscopi",
        "episcopus",
        "episcopi",
        "officialis",
        "curie",
        "dominus",
        "domini",
        "magister",
        "magistri",
        "abbas",
        "abbatis",
        "prior",
        "prioris",
        "bituricensis",
    }
    for part in parts:
        for w in part.split():
            w = w.strip(" .:'\"")
            if len(w) >= 3 and w.lower() not in STOP:
                words.append(w)
    m = re.match(r"(\w+)", item_label)
    if m and m.group(1) not in words:
        words.insert(0, m.group(1))
    return words[:10]


_ANCHOR_EXTRA_STOPWORDS = {
    "alias",
    "autrefois",
    "aujourd",
    "hui",
    "jadis",
    "voir",
    "note",
    "notes",
    "arrondissement",
    "arr",
    "canton",
    "commune",
    "comm",
    "chef",
    "lieu",
    "siècle",
    "siecle",
}


_COMMON_GIVEN_NAMES = {
    "adam",
    "ag nes",
    "agnes",
    "albert",
    "albericus",
    "alberti",
    "alberus",
    "andreas",
    "andre",
    "bernard",
    "bernardus",
    "gautier",
    "galterus",
    "geoffroy",
    "gaufridus",
    "girard",
    "girardus",
    "guido",
    "gui",
    "guillaume",
    "guillelmus",
    "hugo",
    "hugues",
    "jean",
    "johannes",
    "petrus",
    "pierre",
    "radulfus",
    "raoul",
    "renaud",
    "robert",
    "robertus",
    "theobaldus",
    "thibaud",
    "willelmus",
    "yves",
    "ivo",
    "philippus",
    "philippe",
}


_WEAK_EVIDENCE_TOKENS = {
    "alias",
    "armiger",
    "canonicus",
    "clericus",
    "domina",
    "dominus",
    "ecclesia",
    "femina",
    "filius",
    "filia",
    "frater",
    "miles",
    "monachus",
    "mulier",
    "pape",
    "precentor",
    "prior",
    "soror",
    "uxor",
    "veuve",
}


def _label_anchor_forms(item_label: str, max_forms: int = 12) -> list[str]:
    """Return strong forms from the beginning of an index label.

    These are the forms that should anchor a match. Later comma/semicolon
    chunks often contain roles, relatives, or secondary entries; matching only
    those is a frequent false-positive source.
    """
    raw = str(item_label or "")
    if not raw.strip():
        return []

    first_entry = re.split(r"\s+[—–]\s+|;", raw, maxsplit=1)[0]
    first_entry = re.sub(r"\b\d{1,4}\b(?:\s*(?:bis|ter))?", " ", first_entry)
    chunks = [c.strip() for c in first_entry.split(",") if c.strip()]
    if not chunks:
        chunks = [first_entry.strip()]

    candidates: list[str] = []

    def _add(value: str) -> None:
        value = re.sub(r"\s+", " ", str(value or "")).strip(" .:;,-")
        if not value:
            return
        nf = _strip_accents_fold(value)
        if not nf or nf.isdigit() or re.fullmatch(r"[ivxlcdm]+", nf):
            return
        if nf in _MOT_STOPWORDS or nf in _ANCHOR_EXTRA_STOPWORDS:
            return
        if value not in candidates:
            candidates.append(value)

    # Head before parenthesis is the strongest signal: Beaumont (...), Anglais (...).
    head_chunk = chunks[0]
    head_base = re.sub(r"\([^)]*\)", " ", head_chunk).strip()
    _add(head_base)

    # Parentheses may contain the personal name in family-name entries, but do
    # not let a short first name become the only anchor.
    for paren in re.findall(r"\(([^)]+)\)", head_chunk):
        cleaned = re.sub(r"[†*]", " ", paren)
        toks = [
            t
            for t in re.split(r"[^A-Za-zÀ-ÿ]+", cleaned)
            if len(t) >= 4
            and _strip_accents_fold(t) not in _MOT_STOPWORDS
            and _strip_accents_fold(t) not in _ANCHOR_EXTRA_STOPWORDS
        ]
        if len(toks) >= 2:
            _add(" ".join(toks))
        for tok in toks:
            if len(_strip_accents_fold(tok)) >= 5:
                _add(tok)

    # The next comma chunks often contain Latin variants; keep them until the
    # first clearly descriptive chunk.
    descriptive_starts = {
        "abbaye",
        "abbé",
        "abbe",
        "bourgeois",
        "cant",
        "clerc",
        "commune",
        "comte",
        "dame",
        "dans",
        "diocèse",
        "diocese",
        "église",
        "eglise",
        "épouse",
        "epouse",
        "femme",
        "fief",
        "fille",
        "fils",
        "frère",
        "frere",
        "mari",
        "miles",
        "moine",
        "paroisse",
        "père",
        "pere",
        "prieur",
        "sa",
        "ses",
        "son",
        "veuve",
    }
    for chunk in chunks[1:4]:
        if chunk and chunk[0].islower():
            continue
        cf = _strip_accents_fold(chunk)
        first_word = cf.split()[0] if cf.split() else ""
        if first_word in descriptive_starts:
            continue
        if re.search(r"\b\d{1,4}\b", chunk):
            continue
        _add(re.sub(r"\([^)]*\)", " ", chunk))

    forms: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        nf = _strip_accents_fold(candidate)
        toks = [
            t
            for t in re.split(r"[^a-z0-9]+", nf)
            if len(t) >= 3
            and t not in _MOT_STOPWORDS
            and t not in _ANCHOR_EXTRA_STOPWORDS
            and not t.isdigit()
            and not re.fullmatch(r"[ivxlcdm]+", t)
        ]
        if len(toks) >= 2:
            phrase = " ".join(toks)
            if phrase not in seen:
                seen.add(phrase)
                forms.append(phrase)
        for tok in toks:
            if len(tok) < 3:
                continue
            if len(toks) >= 2 and tok in _COMMON_GIVEN_NAMES:
                continue
            if tok not in seen:
                seen.add(tok)
                forms.append(tok)
        if len(forms) >= max_forms:
            break
    return forms[:max_forms]


def _anchor_guidance_block(item_label: str) -> str:
    anchors = _label_anchor_forms(item_label)
    if not anchors:
        return ""
    display = ", ".join(anchors[:8])
    return (
        "\nANCRE DE MATCH — RÈGLE ANTI-FAUX-POSITIF:\n"
        f"• Les formes d'ancrage de cette entrée sont: {display}.\n"
        "• Pour noter 3 ou plus, la citation/mot doit viser cette ancre ou une variante latine directe.\n"
        "• Si la preuve ne correspond qu'à un mot secondaire plus loin dans l'entrée, note au maximum 2.\n"
    )


def _label_token_sets(item_label: str) -> tuple[set[str], set[str]]:
    all_tokens = {
        _strip_accents_fold(k)
        for k in _parse_label_keywords(item_label)
        if len(_strip_accents_fold(k)) >= 3
    }
    anchors = set(_label_anchor_forms(item_label))
    return all_tokens, anchors


def _token_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if len(a) >= 5 and len(b) >= 5 and a[:5] == b[:5]:
        return 0.9
    if len(a) < 4 or len(b) < 4:
        return 0.0
    tri_a = {a[i : i + 3] for i in range(len(a) - 2)}
    tri_b = {b[i : i + 3] for i in range(len(b) - 2)}
    if not tri_a or not tri_b:
        return 0.0
    return len(tri_a & tri_b) / max(len(tri_a), len(tri_b))


def _anchor_hits_in_evidence(anchors: set[str], evidence: str) -> list[str]:
    if not anchors or not evidence:
        return []
    ev_tokens = [
        t
        for t in re.split(r"[^a-z0-9]+", evidence)
        if len(t) >= 3 and t not in _MOT_STOPWORDS
    ]
    ev_token_set = set(ev_tokens)
    hits: list[str] = []
    for anchor in sorted(anchors, key=len, reverse=True):
        if not anchor:
            continue
        if " " in anchor:
            anchor_tokens = [t for t in anchor.split() if t]
            if all(
                t in ev_token_set
                or any(_token_similarity(t, et) >= 0.55 for et in ev_tokens)
                for t in anchor_tokens
            ):
                hits.append(anchor)
            continue
        if anchor in ev_token_set or any(
            _token_similarity(anchor, et) >= 0.55 for et in ev_tokens
        ):
            hits.append(anchor)
    return hits


def _evidence_anchor_status(item_label: str, *evidence_parts: str) -> tuple[bool, str]:
    """Return (ok, reason) for evidence against the label's head anchor.

    ok=False only when evidence overlaps label tokens but misses all usable
    anchor forms. If there is no lexical overlap at all, we leave room for true
    Latin/French equivalences that are not encoded as label variants.
    """
    all_tokens, anchors = _label_token_sets(item_label)
    if not anchors:
        return (True, "no_anchor")

    evidence = _strip_accents_fold(" ".join(str(p or "") for p in evidence_parts))
    if not evidence:
        return (True, "no_evidence")

    anchor_hits = _anchor_hits_in_evidence(anchors, evidence)
    if anchor_hits:
        return (True, f"anchor={','.join(anchor_hits[:3])}")

    non_anchor_hits = sorted(t for t in all_tokens if t and t in evidence and t not in anchors)
    if non_anchor_hits:
        evidence_tokens = {
            t
            for t in re.split(r"[^a-z0-9]+", evidence)
            if len(t) >= 5
            and t not in _MOT_STOPWORDS
            and t not in _ANCHOR_EXTRA_STOPWORDS
            and t not in _COMMON_GIVEN_NAMES
            and t not in _WEAK_EVIDENCE_TOKENS
        }
        unknown_strong = sorted(evidence_tokens - all_tokens)
        has_common_head = bool(set(non_anchor_hits) & _COMMON_GIVEN_NAMES)
        if has_common_head and unknown_strong:
            return (
                True,
                f"possible_latin_variant={','.join(unknown_strong[:3])}",
            )
        return (
            False,
            f"secondary_only={','.join(non_anchor_hits[:3])}; anchors={','.join(sorted(anchors)[:3])}",
        )
    return (True, "no_label_overlap")


def _apply_anchor_guardrail(result: dict) -> dict:
    """Clamp or reject LLM matches that are supported only by secondary words."""
    item_label = str(result.get("item_label") or "")

    def _append_reason(field: str, message: str) -> None:
        old = str(result.get(field) or "").strip()
        result[field] = (old + " | " if old else "") + message

    q = int(result.get("quality") or 0)
    ok, reason = _evidence_anchor_status(
        item_label, result.get("mot_exact", ""), result.get("citation", "")
    )
    if q >= 3 and not ok:
        result["quality"] = 2
        result["found_mention"] = False
        result["anchor_guard_failed"] = True
        result["anchor_guard_reason"] = reason
        _append_reason(
            "quality_explanation",
            f"ANCHOR_GUARD: preuve sur mot secondaire seulement ({reason}).",
        )

    best_act = str(result.get("best_act") or "").strip()
    bq = int(result.get("best_quality") or 0)
    best_ok, best_reason = _evidence_anchor_status(
        item_label, result.get("best_mot", ""), result.get("best_citation", "")
    )
    if best_act and best_act != "NONE" and bq >= 3 and not best_ok:
        if result.get("unresolved_mode"):
            result["best_act"] = "NONE"
            result["best_quality"] = 1
            result["quality"] = min(int(result.get("quality") or 1), 1)
            result["after_quality"] = 1
            result["found_mention"] = False
        else:
            result["best_quality"] = 2
            if not _safe_bool(result.get("current_is_best"), True):
                result["best_act"] = result.get("matched_act") or "NONE"
                result["current_is_best"] = True
        _append_reason(
            "best_explanation",
            f"ANCHOR_GUARD: proposition rejetée, preuve sur mot secondaire seulement ({best_reason}).",
        )
    return result


def _get_context_budget() -> int:
    """Return the max chars available for act content in a single LLM call."""
    return CONTEXT_LIMITS.get(LLM_BACKEND, 80_000) - PROMPT_TEMPLATE_OVERHEAD


def _chunk_act_text(
    text: str,
    chunk_size: int = FULL_TEXT_CHUNK_SIZE,
    overlap: int = FULL_TEXT_CHUNK_OVERLAP,
) -> list[str]:
    """Split a long act text into overlapping chunks.

    Each chunk is chunk_size chars with overlap chars shared with the next.
    Short texts (≤ chunk_size) are returned as a single chunk.
    """
    text = str(text or "").strip()
    if not text or len(text) <= chunk_size:
        return [text] if text else []
    chunks: list[str] = []
    step = chunk_size - overlap
    pos = 0
    while pos < len(text):
        end = min(pos + chunk_size, len(text))
        chunks.append(text[pos:end])
        if end >= len(text):
            break
        pos += step
    return chunks


def _budget_acts_for_prompt(
    candidate_acts: list[tuple[str, str]],
    item_label: str,
    full_text_mode: bool = False,
) -> tuple[list[list[tuple[str, str]]], bool]:
    """Split candidate_acts into batches that fit within the LLM context window.

    Returns (batches, needed_chunking):
      - batches: list of act lists, each fitting in one LLM call
      - needed_chunking: True if the acts had to be split across calls
    """
    budget = _get_context_budget()

    # Estimate total prompt size
    total_chars = 0
    act_sizes: list[int] = []
    for _aid, act_text in candidate_acts:
        if full_text_mode:
            sz = len(str(act_text or ""))
        else:
            sz = min(MAX_ACT_CHARS, 12000 // max(len(candidate_acts), 1))
        act_sizes.append(sz)
        total_chars += sz

    if total_chars <= budget:
        return [candidate_acts], False

    # Need to split into batches
    batches: list[list[tuple[str, str]]] = []
    current_batch: list[tuple[str, str]] = []
    current_size = 0

    for i, (aid, act_text) in enumerate(candidate_acts):
        sz = act_sizes[i]
        # If a single act exceeds budget, chunk it internally (handled by caller)
        if current_size + sz > budget and current_batch:
            batches.append(current_batch)
            current_batch = []
            current_size = 0
        current_batch.append((aid, act_text))
        current_size += sz

    if current_batch:
        batches.append(current_batch)

    return batches, len(batches) > 1


def extract_focused_context(
    act_text: str, item_label: str, max_chars: int = MAX_ACT_CHARS, window: int = 250
) -> str:
    text = str(act_text or "")
    if not text:
        return ""
    if len(text) <= max_chars:
        return text

    text_fold = _strip_accents_fold(text)
    keywords = _parse_label_keywords(item_label)
    kw_fold = [_strip_accents_fold(k) for k in keywords if k]

    spans: list[tuple[int, int]] = []
    for kf in kw_fold:
        for m in re.finditer(re.escape(kf), text_fold):
            a = max(0, m.start() - window)
            b = min(len(text), m.end() + window)
            spans.append((a, b))
            if len(spans) > 30:
                break
        if len(spans) > 30:
            break

    if not spans:
        for kf in kw_fold:
            stem = kf[:4] if len(kf) >= 4 else kf
            for m in re.finditer(re.escape(stem), text_fold):
                a = max(0, m.start() - window)
                b = min(len(text), m.end() + window)
                spans.append((a, b))
                if len(spans) > 20:
                    break
            if len(spans) > 20:
                break

    if spans:
        spans.sort()
        merged: list[list[int]] = []
        for a, b in spans:
            if not merged or a > merged[-1][1]:
                merged.append([a, b])
            else:
                merged[-1][1] = max(merged[-1][1], b)

        chunks: list[str] = []
        total = 0
        for a, b in merged:
            chunk = text[a:b].strip()
            if not chunk:
                continue
            prefix = "[...] " if a > 0 else ""
            suffix = " [...]" if b < len(text) else ""
            chunk = prefix + chunk + suffix
            if total + len(chunk) > max_chars:
                break
            chunks.append(chunk)
            total += len(chunk)
        if chunks:
            return "\n".join(chunks)

    half = max_chars // 2
    return text[:half] + "\n[...]\n" + text[-half:]


# ============================================================
# Prompts
# ============================================================


def _label_variants(item_label: str) -> list[str]:
    # For composite entries like: "Aconvilla ; Ascònvilla ; Ascumvilla"
    parts = [p.strip() for p in item_label.split(";")]
    parts = [p for p in parts if p]
    # Keep only up to 10 to avoid prompt bloat
    if len(parts) >= 2:
        return parts[:10]
    return []


# ============================================================
# Secondary evidence: recover extra distinct mentions in same act
# ============================================================


def _normalize_for_match(s: str) -> str:
    return _strip_accents_fold(str(s or "")).lower().strip()


def _page_words(text: str) -> str:
    text = _strip_accents_fold(text).replace("æ", "ae").replace("œ", "oe")
    return " ".join(re.findall(r"[^\W_]+", text))


def _proof_on_page(row: dict, act: dict, citation: str) -> bool | None:
    page = _page_for_row(row)
    pages = act.get("page_texts", {})
    if not page or not pages:
        return None
    quote = _page_words(citation)
    return bool(quote and f" {quote} " in f" {_page_words(pages.get(page, ''))} ")


def page_review_candidates(row: dict, acts: dict[str, dict]) -> list[dict]:
    """Find literal mentions and contextual leads without validating an identity."""
    label = row.get("item_label") or ""
    head, _, description = label.partition(",")
    forms = [
        _page_words(part)
        for part in re.split(r"\b(?:vel|seu|ou)\b", head, flags=re.IGNORECASE)
    ]
    forms = {form for form in forms if len(form) >= 4}
    qualifiers = list(dict.fromkeys(
        token for token in _page_words(description).split()
        if len(token) >= 4 and token not in _MOT_STOPWORDS
    ))
    important = set(qualifiers) - _WEAK_EVIDENCE_TOKENS - _ANCHOR_EXTRA_STOPWORDS
    matches = []
    for aid in dict.fromkeys(str(row.get("candidates") or "").split()):
        page = acts.get(aid, {}).get("page_texts", {}).get(_page_for_row(row), "")
        words = list(re.finditer(r"[^\W_]+", page))
        tokens = [_page_words(word[0]) for word in words]
        best_context = ""
        best_score = 0
        for i in range(len(words)):
            window_tokens = tokens[i : i + 9]
            window = " ".join(window_tokens)
            found_qualifiers = set(window_tokens).intersection(qualifiers)
            literal = any(window == form or window.startswith(form + " ") for form in forms)
            context = len(found_qualifiers) >= 2 and bool(found_qualifiers & important)
            if literal:
                near_head = set(tokens[i : i + 14]).intersection(qualifiers)
                if qualifiers and (len(near_head) < 2 or not (near_head & important)):
                    literal = False
            if literal:
                matches.append({
                    "candidate_act": aid,
                    "evidence": "libellé et contexte" if qualifiers else "libellé littéral",
                    "citation": page[words[max(0, i - 6)].start() : words[min(i + 24, len(words) - 1)].end()],
                })
                break
            if context:
                ordered = sorted(found_qualifiers, key=qualifiers.index)
                positions = [window_tokens.index(word) for word in ordered]
                score = 20 * len(ordered) - (max(positions) - min(positions))
                if positions == sorted(positions):
                    score += 12
                if score > best_score:
                    best_score = score
                    start = words[max(0, i + min(positions) - 3)].start()
                    end = words[min(len(words) - 1, i + max(positions) + 3)].end()
                    best_context = page[start:end].strip()
        else:
            if best_context:
                matches.append({
                    "candidate_act": aid,
                    "evidence": "contexte seul, graphie à vérifier",
                    "citation": best_context,
                })
    return matches


def _label_forms_for_secondary_evidence(item_label: str) -> list[str]:
    """
    Build plausible search forms from ALL comma/semicolon-separated variants,
    including abbreviated forms like 'G. Accart'.
    """
    raw = str(item_label or "")
    chunks = [c.strip() for c in re.split(r"[;,]", raw) if c.strip()]

    forms: list[str] = []
    seen: set[str] = set()

    def _add(x: str):
        x = re.sub(r"\s+", " ", x).strip(" .")
        xl = x.lower()
        if x and xl not in seen:
            seen.add(xl)
            forms.append(x)

    for chunk in chunks:
        _add(chunk)

        base = re.sub(r"\([^)]*\)", "", chunk).strip()
        _add(base)

        toks = [t for t in re.split(r"[^A-Za-zÀ-ÿ]+", base) if len(t) >= 1]
        if toks:
            _add(" ".join(toks))

        if len(toks) >= 2:
            first = toks[0]
            last = toks[-1]
            _add(f"{first[0]} {last}")
            _add(f"{first[0]}. {last}")

    # Ne jamais rechercher des formes trop faibles seules (ex. "sur", "de", "du").
    # C'est la source classique des faux positifs type Neung-sur-Beuvron => mot "sur".
    filtered: list[str] = []
    for f in forms:
        nf = _normalize_for_match(f)
        if len(nf) <= 2 or nf in _MOT_STOPWORDS:
            continue
        if nf.isdigit() or re.fullmatch(r"[ivxlcdm]+", nf):
            continue
        # Garder les formes composées et les noms propres significatifs.
        filtered.append(f)
    return filtered[:40]


def _sentence_windows_for_patterns(
    text: str, patterns: list[str], window: int = 180
) -> list[tuple[str, str, int]]:
    """
    Return [(matched_form, snippet, pos), ...] and collapse near-duplicate hits
    that point to the same textual occurrence.
    """
    if not text:
        return []

    text_fold = _strip_accents_fold(text)
    raw_hits: list[tuple[str, str, int]] = []
    seen_text_keys: set[tuple[str, str]] = set()

    for pat in patterns:
        pf = _strip_accents_fold(pat)
        if not pf or len(pf) < 2:
            continue

        for m in re.finditer(r"(?<!\w)" + re.escape(pf) + r"(?!\w)", text_fold):
            pos = m.start()
            a = max(0, pos - window)
            b = min(len(text), m.end() + window)
            snippet = " ".join(text[a:b].split()).strip()
            mot = text[m.start() : m.end()].strip() or pat

            key = (_normalize_for_match(mot), _normalize_for_match(snippet)[:160])
            if key in seen_text_keys:
                continue
            seen_text_keys.add(key)
            raw_hits.append((mot, snippet, pos))

    raw_hits.sort(key=lambda x: x[2])

    collapsed: list[tuple[str, str, int]] = []
    for mot, snippet, pos in raw_hits:
        if collapsed and abs(pos - collapsed[-1][2]) < 40:
            continue
        collapsed.append((mot, snippet, pos))

    return collapsed


def _find_span_fold(haystack: str, needle: str) -> tuple[int, int] | None:
    hay = _strip_accents_fold(str(haystack or ""))
    ned = _strip_accents_fold(str(needle or "")).strip()
    if not hay or not ned:
        return None
    match = re.search(r"(?<!\w)" + re.escape(ned) + r"(?!\w)", hay)
    return match.span() if match else None


def _expand_name_span(text: str, start: int, end: int) -> str:
    """Expand a raw substring match to a fuller entity-like span."""
    if not text:
        return ""
    n = len(text)
    start = max(0, min(start, n))
    end = max(start, min(end, n))

    allowed_inner = set(" .'-'\u2019`")

    while start > 0:
        c = text[start - 1]
        if c.isalpha() or c in allowed_inner:
            start -= 1
            continue
        break

    while end < n:
        c = text[end]
        if c.isalpha() or c in allowed_inner:
            end += 1
            continue
        break

    candidate = text[start:end].strip(" ,;:.()[]{}«»\n\t")
    candidate = re.sub(r"\s+", " ", candidate).strip()
    return candidate


def _best_label_form_from_text(text: str, item_label: str, citation: str = "") -> str:
    """Pick the best full form from citation/text, preferring the longest real variant."""
    forms = _label_forms_for_secondary_evidence(item_label)
    if item_label:
        forms.append(str(item_label))
    uniq: list[str] = []
    seen: set[str] = set()
    for f in sorted(forms, key=lambda s: len(str(s or "")), reverse=True):
        nf = _normalize_for_match(f)
        if nf and nf not in seen:
            seen.add(nf)
            uniq.append(str(f))

    for source in [citation, text]:
        if not source:
            continue
        for form in uniq:
            span = _find_span_fold(source, form)
            if span:
                a, b = span
                full = _expand_name_span(source, a, b)
                if full:
                    return full
    return ""


def _repair_mot_from_context(
    raw_mot: str, citation: str, item_label: str, act_text: str = ""
) -> str:
    raw = re.sub(r"\s+", " ", str(raw_mot or "")).strip(" ,;:.()[]{}«»")
    best = _best_label_form_from_text(act_text, item_label, citation=citation)
    if best:
        if not raw or len(_normalize_for_match(raw)) < len(_normalize_for_match(best)):
            return best
    if raw and citation:
        span = _find_span_fold(citation, raw)
        if span:
            a, b = span
            full = _expand_name_span(citation, a, b)
            if full and len(_normalize_for_match(full)) >= len(
                _normalize_for_match(raw)
            ):
                return full
    if raw and act_text:
        span = _find_span_fold(act_text, raw)
        if span:
            a, b = span
            full = _expand_name_span(act_text, a, b)
            if full and len(_normalize_for_match(full)) >= len(
                _normalize_for_match(raw)
            ):
                return full
    return raw


def _normalize_primary_mots_in_result(result: dict, acts: dict[str, dict]) -> None:
    item_label = str(result.get("item_label") or "")

    act_for_best = str(result.get("best_act") or "").strip()
    act_for_current = str(result.get("matched_act") or "").strip()
    if not act_for_best or act_for_best == "NONE":
        act_for_best = act_for_current

    best_text = (
        str(acts.get(act_for_best, {}).get("text") or "") if act_for_best else ""
    )
    cur_text = (
        str(acts.get(act_for_current, {}).get("text") or "") if act_for_current else ""
    )

    citation = str(result.get("citation") or "")
    best_citation = str(result.get("best_citation") or result.get("citation") or "")

    repaired_mot = _repair_mot_from_context(
        result.get("mot_exact", ""), citation, item_label, cur_text
    )
    repaired_best_mot = _repair_mot_from_context(
        result.get("best_mot", ""), best_citation, item_label, best_text
    )

    if repaired_mot:
        result["mot_exact"] = repaired_mot
    if repaired_best_mot:
        result["best_mot"] = repaired_best_mot
    elif repaired_mot and not str(result.get("best_mot") or "").strip():
        result["best_mot"] = repaired_mot


def collect_secondary_evidence(
    item_label: str,
    act_text: str,
    primary_citation: str = "",
    primary_mot: str = "",
    max_items: int = 3,
) -> tuple[list[str], list[str]]:
    """Recover extra distinct mentions in the same act for human review."""
    patterns = _label_forms_for_secondary_evidence(item_label)
    hits = _sentence_windows_for_patterns(act_text, patterns, window=220)

    primary_cit_norm = _normalize_for_match(primary_citation)
    primary_mot_norm = _normalize_for_match(primary_mot)

    alt_cits: list[str] = []
    alt_mots: list[str] = []
    seen_cits: set[str] = set()

    for mot, cit, _pos in hits:
        cit_norm = _normalize_for_match(cit)
        mot_norm = _normalize_for_match(mot)

        if primary_cit_norm and cit_norm == primary_cit_norm:
            continue
        if (
            primary_mot_norm
            and mot_norm == primary_mot_norm
            and primary_cit_norm
            and primary_cit_norm in cit_norm
        ):
            continue
        if cit_norm in seen_cits:
            continue

        seen_cits.add(cit_norm)
        alt_mots.append(mot)
        alt_cits.append(cit)

        if len(alt_cits) >= max_items:
            break

    return alt_mots, alt_cits


def enrich_result_with_secondary_evidence(result: dict, acts: dict[str, dict]) -> dict:
    """Populate alt_mots / alt_citations from the effective act chosen for the row."""
    _normalize_primary_mots_in_result(result, acts)
    item_label = str(result.get("item_label") or "")
    effective_act = ""
    if result.get("unresolved_mode"):
        effective_act = (result.get("best_act") or "").strip()
    else:
        effective_act = (
            result.get("best_act") or result.get("matched_act") or ""
        ).strip()
        if effective_act == "NONE":
            effective_act = (result.get("matched_act") or "").strip()

    if not effective_act or effective_act == "NONE" or effective_act not in acts:
        result.setdefault("alt_mots", [])
        result.setdefault("alt_citations", [])
        return result

    act_text = str(acts[effective_act].get("text") or "")
    primary_mot = result.get("best_mot") or result.get("mot_exact") or ""
    primary_cit = result.get("best_citation") or result.get("citation") or ""
    alt_mots, alt_cits = collect_secondary_evidence(
        item_label=item_label,
        act_text=act_text,
        primary_citation=primary_cit,
        primary_mot=primary_mot,
        max_items=3,
    )
    result["alt_mots"] = alt_mots
    result["alt_citations"] = alt_cits
    return result


def prompt_assess_combined(
    item_label: str,
    current_act_id: str,
    candidate_acts: list[tuple[str, str]],
    sibling_acts: list[str] | None = None,
    current_act_budget: int | None = None,
    original_candidate_ids: list[str] | None = None,
    full_text_mode: bool = False,
) -> str:
    # Build act blocks with keyword-focused context
    acts_block = ""
    n_acts = len(candidate_acts)
    per_act_budget = min(MAX_ACT_CHARS, 12000 // max(n_acts, 1))

    # In full_text_mode, allocate the context budget evenly across acts
    full_text_per_act = _get_context_budget() // max(n_acts, 1)

    for act_id, act_text in candidate_acts:
        marker = "  ◀ ASSIGNATION ACTUELLE" if act_id == current_act_id else ""
        budget = (
            current_act_budget
            if (current_act_budget and act_id == current_act_id)
            else per_act_budget
        )
        if full_text_mode:
            ctx = str(act_text or "")[:full_text_per_act]
        else:
            if act_id in (original_candidate_ids or []):
                budget = max(budget, MAX_ACT_CHARS)
            ctx = extract_focused_context(act_text, item_label, max_chars=budget)
        acts_block += f"\n══ ACTE {act_id}{marker} ══\n{ctx}\n"

    multi = n_acts > 1
    comparison_task = ""
    comparison_fields = ""
    comparison_none = ""

    sibling_block = ""
    if sibling_acts:
        sibling_list = ", ".join(sibling_acts)
        # ── FIX: lister explicitement les candidats disponibles (non réservés) ──
        available_ids = []
        if original_candidate_ids:
            available_ids = [c for c in original_candidate_ids if c not in sibling_acts]
        avail_str = ""
        if available_ids:
            avail_str = (
                f"\nACTES CANDIDATS DISPONIBLES (non réservés): {', '.join(available_ids)}.\n"
                f"PRIVILÉGIE ces actes candidats pour best_act.\n"
            )
        sibling_block = (
            f"\nNOTE MULTI-RÉFÉRENCE: Cette entrée d'index apparaît sur PLUSIEURS pages.\n"
            f"Les actes suivants sont DÉJÀ ASSIGNÉS à d'autres occurrences de cette entrée: {sibling_list}.\n"
            f"Tu NE PEUX PAS proposer ces actes comme best_act — ils sont réservés.\n"
            f"SEULS ces actes sont réservés. Tout autre acte (y compris les candidats ci-dessous) est DISPONIBLE.\n"
            f"{avail_str}"
            f"Tu évalues UNIQUEMENT l'assignation à {current_act_id} et cherches un acte DIFFÉRENT si nécessaire.\n"
        )

    variants = _label_variants(item_label)
    variant_block = ""
    if variants:
        vb = "\n".join([f"- {v}" for v in variants])
        variant_block = (
            "\nIMPORTANT (VARIANTES / ENTRÉE COMPOSITE): L'entrée contient des variantes séparées par ';'.\n"
            "UNE SEULE variante suffit pour valider un match. Variantes possibles:\n"
            f"{vb}\n"
        )
    anchor_block = _anchor_guidance_block(item_label)

    if multi:
        comparison_task = (
            f"\n2. MEILLEUR ACTE: Parmi les {n_acts} actes ci-dessous, lequel mentionne le\n"
            f'   mieux "{item_label}" ? Peut être l\'acte actuel ou un autre.'
        )
        comparison_fields = (
            '  "best_act": "<id de l\'acte qui mentionne le mieux l\'entrée>",\n'
            '  "best_quality": <1-5>,\n'
            '  "best_mot": "forme exacte trouvée dans le meilleur acte",\n'
            '  "best_citation": "courte preuve ≤ 1 phrase",\n'
            '  "current_is_best": true/false,\n'
            '  "best_explanation": "pourquoi cet acte est le meilleur choix"'
        )
        comparison_none = '\nSi AUCUN acte ne mentionne l\'entrée: best_act="NONE", current_is_best=false.'
    else:
        comparison_fields = (
            f'  "best_act": "{current_act_id}",\n'
            '  "best_quality": <1-5>,\n'
            '  "best_mot": "",\n'
            '  "best_citation": "",\n'
            '  "current_is_best": true,\n'
            '  "best_explanation": "seul acte disponible"'
        )

    return f"""Tu es expert en diplomatique médiévale et latin médiéval (chartes 6e–13e s.).

TÂCHE: Évaluer le rattachement d'une entrée d'index à un acte de charte.

ENTRÉE DE L'INDEX: "{item_label}"
{variant_block}
{anchor_block}
ACTE ASSIGNÉ: {current_act_id}
{sibling_block}
1. QUALITÉ: L'entrée "{item_label}" est-elle mentionnée dans l'acte {current_act_id} ?
   Cherche le NOM PROPRE, le LIEU ou l'INSTITUTION — pas juste un mot commun.{comparison_task}

{"═" * 60}
ACTES À EXAMINER:
{acts_block}
{"═" * 60}

TYPE D'ENTITÉ — RÈGLE CRITIQUE:
• Détermine si l'entrée est une PERSONNE, un LIEU ou une INSTITUTION.
• Un match n'est valide que si l'acte mentionne une entité du MÊME TYPE :
  - Personne → doit trouver un nom de personne (pas juste un lieu homonyme)
  - Lieu → doit trouver un toponyme (pas juste une personne portant ce nom)
  - Institution → doit trouver une église, abbaye, chapitre, etc.

CONVENTIONS LATIN MÉDIÉVAL — CRITIQUES pour l'évaluation:
• Déclinaisons latines = match : Albertus/Alberto/Alberti/Albertum → "Albert"
• Génitif de lieu = match : "de Drocis" → "Dreux", "Carnotensis" → "Chartres"
• Titres latins = match : "Abbas/abbatis" → "abbé", "comes/comitis" → "comte"
• Formes abrégées = match : "Guill." → "Guillaume", "Rob." → "Robert"
• Deux langues : "Majus Monasterium" = "Marmoutier", "Parisius" = "Paris"

ÉCHELLE DE QUALITÉ (sois STRICT):
  5 = le nom/lieu est EXPLICITEMENT présent (forme exacte ou déclinaison directe)
  4 = mention CLAIRE sous variante latine, abrégée, ou titre ecclésiastique
  3 = mention INDIRECTE mais identifiable (ex: titre sans nom, lieu voisin)
  2 = lien TÉNU: mot vaguement similaire mais pas la même entité
  1 = AUCUNE mention, rattachement faux

RÈGLE ABSOLUE — CITATION :
La "citation" doit être copiée MOT POUR MOT depuis le texte de l'acte fourni.
N'invente JAMAIS une citation. Si tu ne trouves pas de phrase dans le texte, laisse "citation" vide.
Une citation inventée ou paraphrasée vaut quality=1.

Réponds UNIQUEMENT en JSON (pas de texte autour).
IMPORTANT: "best_quality" = note (1-5) pour le MEILLEUR acte (best_act).
Si best_act == ACTE ASSIGNÉ, best_quality doit être identique à "quality".
{{
  "quality": <1-5>,
  "found_mention": true/false,
  "occurrence_count": <nombre de fois que l'entité apparaît dans l'acte assigné (toutes formes confondues)>,
  "mot_exact": "forme EXACTE trouvée dans l'acte assigné (latin OK, vide si rien)",
  "citation": "phrase copiée verbatim de l'acte (vide si introuvable)",
  "explanation": "raisonnement bref",
{comparison_fields}
}}{comparison_none}
"""


def prompt_global_batch(item_label: str, candidate_acts: list[tuple[str, str]]) -> str:
    """Prompt for global search batch: return top 3 best matching acts."""
    acts_block = ""
    n_acts = len(candidate_acts)
    per_act_budget = min(GLOBAL_SEARCH_PER_ACT_BUDGET, 12000 // max(n_acts, 1))
    for act_id, act_text in candidate_acts:
        ctx = extract_focused_context(act_text, item_label, max_chars=per_act_budget)
        acts_block += f"\n══ ACTE {act_id} ══\n{ctx}\n"

    variants = _label_variants(item_label)
    variant_block = ""
    if variants:
        vb = "\n".join([f"- {v}" for v in variants])
        variant_block = (
            f"\nVARIANTES POSSIBLES (une seule suffit pour valider) :\n{vb}\n"
        )
    anchor_block = _anchor_guidance_block(item_label)

    return f"""Tu es expert en diplomatique médiévale et latin médiéval (chartes 6e–13e s.).

TÂCHE : Parmi les actes ci-dessous, trouve les 3 qui mentionnent le mieux l'entrée d'index.
Si moins de 3 actes mentionnent l'entrée, renvoie uniquement ceux qui la mentionnent vraiment.

ENTRÉE DE L'INDEX : "{item_label}"
{variant_block}
{anchor_block}
TYPE D'ENTITÉ — RÈGLE CRITIQUE :
• Détermine si l'entrée est une PERSONNE, un LIEU ou une INSTITUTION.
• Un match n'est valide que si l'acte mentionne une entité du MÊME TYPE :
  - Personne → doit trouver un nom de personne (pas juste un lieu homonyme)
  - Lieu → doit trouver un toponyme (pas juste une personne portant ce nom)
  - Institution → doit trouver une église, abbaye, chapitre, etc.

CONVENTIONS LATIN MÉDIÉVAL :
• Déclinaisons = match : Albertus/Alberto/Alberti → "Albert"
• Génitif de lieu = match : "de Drocis" → "Dreux"
• Abréviations = match : "Guill." → "Guillaume"

ÉCHELLE DE QUALITÉ (sois STRICT) :
  5 = nom/lieu EXPLICITEMENT présent (forme exacte ou déclinaison directe)
  4 = mention CLAIRE sous variante latine ou abrégée
  3 = mention INDIRECTE mais identifiable
  2 = lien ténu
  1 = aucune mention

RÈGLE ABSOLUE — CITATION :
La "citation" doit être copiée MOT POUR MOT depuis le texte de l'acte fourni ci-dessus.
N'invente JAMAIS une citation. Si tu ne trouves pas de phrase dans le texte, laisse "citation" vide.
Une citation inventée ou paraphrasée vaut quality=1.

{"═" * 60}
ACTES À EXAMINER :
{acts_block}
{"═" * 60}

Réponds UNIQUEMENT en JSON, sans texte autour :
{{
  "top": [
    {{"act": "<id>", "quality": <1-5>, "mot": "forme exacte trouvée dans l'acte", "citation": "phrase copiée verbatim de l'acte (vide si introuvable)"}},
    {{"act": "<id>", "quality": <1-5>, "mot": "forme exacte trouvée dans l'acte", "citation": "phrase copiée verbatim de l'acte (vide si introuvable)"}},
    {{"act": "<id>", "quality": <1-5>, "mot": "forme exacte trouvée dans l'acte", "citation": "phrase copiée verbatim de l'acte (vide si introuvable)"}}
  ]
}}
Si aucun acte ne mentionne l'entrée : {{"top": []}}
"""


def prompt_assess_unresolved(
    item_label: str,
    candidate_acts: list[tuple[str, str]],
    sibling_acts: list[str] | None = None,
    original_candidate_ids: list[str] | None = None,
    full_text_mode: bool = False,
) -> str:
    acts_block = ""
    n_acts = len(candidate_acts)
    per_act_budget = min(MAX_ACT_CHARS, 12000 // max(n_acts, 1))

    full_text_per_act = _get_context_budget() // max(n_acts, 1)

    for act_id, act_text in candidate_acts:
        if full_text_mode:
            ctx = str(act_text or "")[:full_text_per_act]
        else:
            budget = MAX_ACT_CHARS if act_id in (original_candidate_ids or []) else per_act_budget
            ctx = extract_focused_context(act_text, item_label, max_chars=budget)
        acts_block += f"\n══ ACTE {act_id} ══\n{ctx}\n"

    sibling_block = ""
    if sibling_acts:
        sibling_list = ", ".join(sibling_acts)
        # ── FIX: lister explicitement les candidats disponibles (non réservés) ──
        available_ids = []
        if original_candidate_ids:
            available_ids = [c for c in original_candidate_ids if c not in sibling_acts]
        avail_str = ""
        if available_ids:
            avail_str = (
                f"\nACTES CANDIDATS DISPONIBLES (non réservés): {', '.join(available_ids)}.\n"
                f"PRIVILÉGIE ces actes candidats pour best_act.\n"
            )
        sibling_block = (
            f"\nNOTE MULTI-RÉFÉRENCE: Cette entrée d'index apparaît sur PLUSIEURS pages.\n"
            f"Les actes suivants sont DÉJÀ ASSIGNÉS à d'autres occurrences de cette entrée: {sibling_list}.\n"
            f"Tu NE PEUX PAS proposer ces actes comme best_act — ils sont réservés.\n"
            f"SEULS ces actes sont réservés. Tout autre acte est DISPONIBLE.\n"
            f"{avail_str}"
            f"Propose uniquement un acte DIFFÉRENT, ou NONE si aucun autre acte ne convient.\n"
        )

    variants = _label_variants(item_label)
    variant_block = ""
    if variants:
        vb = "\n".join([f"- {v}" for v in variants])
        variant_block = (
            "\nIMPORTANT (VARIANTES / ENTRÉE COMPOSITE): L'entrée contient des variantes séparées par ';'.\n"
            "UNE SEULE variante suffit pour valider un match. Variantes possibles:\n"
            f"{vb}\n"
        )
    anchor_block = _anchor_guidance_block(item_label)

    return f"""Tu es expert en diplomatique médiévale et latin médiéval (chartes 6e–13e s.).

TÂCHE: Cette ligne est UNRESOLVED (pas d'acte assigné). Tu dois choisir le MEILLEUR acte
parmi la liste fournie, ou NONE si aucun ne mentionne l'entrée.

ENTRÉE DE L'INDEX: "{item_label}"
{variant_block}
{anchor_block}
{sibling_block}

{"═" * 60}
ACTES À EXAMINER:
{acts_block}
{"═" * 60}

TYPE D'ENTITÉ — RÈGLE CRITIQUE:
• Détermine si l'entrée est une PERSONNE, un LIEU ou une INSTITUTION.
• Un match n'est valide que si l'acte mentionne une entité du MÊME TYPE :
  - Personne → doit trouver un nom de personne (pas juste un lieu homonyme)
  - Lieu → doit trouver un toponyme (pas juste une personne portant ce nom)
  - Institution → doit trouver une église, abbaye, chapitre, etc.

ÉCHELLE DE QUALITÉ (sois STRICT):
  5 = le nom/lieu est EXPLICITEMENT présent
  4 = mention claire sous variante latine/abrégée
  3 = mention indirecte mais identifiable
  2 = lien ténu
  1 = aucune mention

Réponds UNIQUEMENT en JSON :
{{
  "best_act": "<id>" | "NONE",
  "best_quality": <1-5>,
  "found_mention": true/false,
  "occurrence_count": <nombre de fois que l'entité apparaît dans best_act (toutes formes confondues), 0 si NONE>,
  "best_mot": "forme exacte trouvée (latin OK, vide si NONE)",
  "best_citation": "≤ 1 phrase de preuve (vide si NONE)",
  "best_explanation": "raisonnement bref"
}}
"""


# ============================================================
# Core assessment logic
# ============================================================


def _candidates_first(candidates: list[str], other_ids: set[str]) -> list[str]:
    return list(dict.fromkeys([*candidates, *sorted(other_ids)]))


def get_neighbor_acts(
    acts: dict[str, dict], current_act_id: str, candidate_ids: list[str], window: int
) -> list[str]:
    all_ids = sorted(acts.keys())
    id_set = set(candidate_ids)

    if current_act_id in all_ids:
        idx = all_ids.index(current_act_id)
        for i in range(max(0, idx - window), min(len(all_ids), idx + window + 1)):
            id_set.add(all_ids[i])

    for cid in candidate_ids:
        if cid in all_ids:
            idx = all_ids.index(cid)
            for i in range(max(0, idx - 1), min(len(all_ids), idx + 2)):
                id_set.add(all_ids[i])

    return _candidates_first(candidate_ids, id_set)


def get_neighbor_acts_from_seeds(
    acts: dict[str, dict], seed_ids: list[str], window: int
) -> list[str]:
    """For UNRESOLVED rows: expand around each candidate id."""
    all_ids = sorted(acts.keys())
    id_set = set(seed_ids)
    for sid in seed_ids:
        if sid in all_ids:
            idx = all_ids.index(sid)
            for i in range(max(0, idx - window), min(len(all_ids), idx + window + 1)):
                id_set.add(all_ids[i])
    return _candidates_first(seed_ids, id_set)


def assess_one_entry(
    client,
    row: dict,
    acts: dict[str, dict],
    window: int,
    row_idx: int,
    total: int,
    sibling_acts: list[str] | None = None,
) -> dict:

    item_label = row.get("item_label", "")
    matched_act = (row.get("matched_act", "") or "").strip()
    candidates_str = row.get("candidates", "") or ""
    match_method = row.get("match_method", "") or ""
    confidence = (row.get("confidence", "") or "").strip()

    page = _page_for_row(row)
    candidate_ids = candidates_str.split() if candidates_str else []
    if sibling_acts is None:
        sibling_acts = []

    result = {
        "row_index": row_idx,
        "page_code": page,
        "confidence": confidence,
        "item_label": item_label,
        "matched_act": matched_act,
        "candidates": candidates_str,
        "match_method": match_method,
        "is_multi_ref": len(sibling_acts) > 0,
        "sibling_acts": " ".join(sibling_acts) if sibling_acts else "",
        "sibling_covered": False,
        "quality": None,
        "found_mention": None,
        "occurrence_count": 0,
        "mot_exact": "",
        "citation": "",
        "quality_explanation": "",
        "best_act": None,
        "current_is_best": None,
        "best_mot": "",
        "best_citation": "",
        "best_explanation": "",
        "best_quality": None,
        "after_quality": None,
        "error": None,
        "retry_performed": False,
        "initial_quality": None,
        "initial_best_act": None,
        "retry_window": None,
        "retry_n_acts": None,
        "unresolved_mode": False,
    }

    # ──────────────────────────────────────────────────────────
    # UNRESOLVED mode (no matched_act): choose best_act among candidates
    # ──────────────────────────────────────────────────────────
    if not matched_act:
        result["unresolved_mode"] = True
        print(
            f"  [{row_idx + 1}/{total}] {item_label} → (UNRESOLVED) ...",
            end=" ",
            flush=True,
        )

        if not candidate_ids:
            result["error"] = "UNRESOLVED row has no candidates"
            result["best_act"] = "NONE"
            result["best_quality"] = 1
            result["quality"] = 1
            result["found_mention"] = False
            print(f"{R}no candidates{W}")
            return result

        # expand around candidates with given window
        neighbor_ids = get_neighbor_acts_from_seeds(acts, candidate_ids, window)
        compare_acts = [
            (aid, _context_for_page(acts[aid], page))
            for aid in neighbor_ids if aid in acts
        ][:min(8 + window, 30)]

        prompt = prompt_assess_unresolved(
            item_label,
            compare_acts,
            sibling_acts=sibling_acts,
            original_candidate_ids=candidate_ids,
        )
        resp = call_llm_json(client, prompt)

        if resp and isinstance(resp, dict):
            best_act = resp.get("best_act", "NONE")
            bq = resp.get("best_quality", 1)
            result["best_act"] = best_act
            result["best_quality"] = bq
            result["best_mot"] = resp.get("best_mot", "")
            result["best_citation"] = resp.get("best_citation", "")
            result["best_explanation"] = resp.get("best_explanation", "")
            result["found_mention"] = resp.get("found_mention", False)
            result["occurrence_count"] = int(resp.get("occurrence_count") or 0)
            result["quality"] = 1
            result["current_is_best"] = False  # there is no current assignment
            result["after_quality"] = bq if best_act not in ("", None, "NONE") else 1

            # ── FIX: Post-LLM guardrail for UNRESOLVED ──
            provided_act_ids_unres = set(aid for aid, _ in compare_acts)
            if (
                best_act
                and best_act != "NONE"
                and best_act not in provided_act_ids_unres
            ):
                print(
                    f" | {R}GUARDRAIL: best_act={best_act} not in provided acts → NONE{W}",
                    end="",
                )
                result["best_act"] = "NONE"
                result["best_quality"] = 1
                result["quality"] = 1
                result["after_quality"] = 1
                result["best_explanation"] = (
                    f"GUARDRAIL: LLM proposed {best_act} which was not in the provided act list."
                )
            _apply_anchor_guardrail(result)
        else:
            result["error"] = "LLM returned no valid JSON"
            result["best_act"] = "NONE"
            result["best_quality"] = 1
            result["quality"] = 1
            result["found_mention"] = False

        q = int(result["best_quality"] or 0)
        q_color = G if q >= 4 else (Y if q >= 3 else R)
        print(f"best_quality={q_color}{q}/5{W}", end="", flush=True)

        best_act = result.get("best_act", "NONE")
        if best_act and best_act != "NONE":
            print(f" | propose={Y}{best_act}{W}")
        else:
            print(f" | {R}NONE{W}")

        return result

    # ──────────────────────────────────────────────────────────
    # Normal mode (matched_act exists): rate + find best among neighbors
    # ──────────────────────────────────────────────────────────
    act_data = acts.get(matched_act)
    if not act_data:
        result["error"] = f"Act {matched_act} not found in XML"
        result["quality"] = 0
        print(
            f"  [{row_idx + 1}/{total}] {item_label} → {matched_act}: {R}ACT NOT FOUND{W}"
        )
        return result

    act_text = _context_for_page(act_data, page)
    print(
        f"  [{row_idx + 1}/{total}] {item_label} → {matched_act} ...",
        end=" ",
        flush=True,
    )

    # ── Detect if matched_act is suspiciously far from candidates → treat as UNRESOLVED ──
    all_ids = sorted(acts.keys())

    def _act_index(aid):
        try:
            return all_ids.index(aid)
        except ValueError:
            return -1

    matched_idx = _act_index(matched_act)
    cand_indices = [_act_index(c) for c in candidate_ids if _act_index(c) >= 0]
    min_delta = (
        min(abs(matched_idx - ci) for ci in cand_indices)
        if cand_indices and matched_idx >= 0
        else 0
    )
    out_of_candidates = candidate_ids and matched_act not in candidate_ids

    if out_of_candidates:
        # Évaluer d'abord l'acte actuel — si score 4 ou 5 avec citation solide, on garde
        # On passe quand même par le chemin normal, et on ne bascule en UNRESOLVED
        # que si le score Gemini final est < 4
        print(f"{Y}[hors-candidats delta={min_delta}, évaluation avant rejet]{W}", end=" ", flush=True)

        neighbor_ids_check = get_neighbor_acts(acts, matched_act, candidate_ids, window)
        max_acts_check = min(8 + window // 2, 20)
        compare_acts_check: list[tuple[str, str]] = [(matched_act, act_text)]
        for aid in neighbor_ids_check:
            if aid == matched_act:
                continue
            ad = acts.get(aid)
            if ad:
                compare_acts_check.append((aid, _context_for_page(ad, page)))
            if len(compare_acts_check) >= max_acts_check:
                break

        prompt_check = prompt_assess_combined(
            item_label,
            matched_act,
            compare_acts_check,
            sibling_acts=sibling_acts,
            original_candidate_ids=candidate_ids,
        )
        resp_check = call_llm_json(client, prompt_check)

        score_check = 0
        if resp_check and isinstance(resp_check, dict):
            score_check = int(resp_check.get("quality") or 0)
            # Mot vide → pas de preuve réelle même si score élevé
            if score_check >= 3 and _is_trivial_mot(resp_check.get("mot_exact", "")):
                print(f" | {Y}mot trivial '{resp_check.get('mot_exact','')}' → score clampé à 2{W}", end=" ")
                score_check = 2
            anchor_ok, anchor_reason = _evidence_anchor_status(
                item_label,
                resp_check.get("mot_exact", ""),
                resp_check.get("citation", ""),
            )
            if score_check >= 3 and not anchor_ok:
                print(
                    f" | {Y}ancre absente ({anchor_reason}) → score clampé à 2{W}",
                    end=" ",
                )
                score_check = 2

        if score_check >= 4:
            # Score solide → on garde, on continue le chemin normal avec ce résultat
            print(
                f"{G}[score={score_check} ≥ 4 → acte conservé]{W}", end=" ", flush=True
            )
            result["quality"] = resp_check.get("quality", score_check)
            result["found_mention"] = resp_check.get("found_mention", False)
            result["occurrence_count"] = int(resp_check.get("occurrence_count") or 0)
            result["mot_exact"] = resp_check.get("mot_exact", "")
            result["citation"] = resp_check.get("citation", "")
            result["quality_explanation"] = resp_check.get("explanation", "")
            result["best_act"] = resp_check.get("best_act", matched_act)
            result["current_is_best"] = _safe_bool(
                resp_check.get("current_is_best"), True
            )
            result["best_mot"] = resp_check.get("best_mot", "")
            result["best_citation"] = resp_check.get("best_citation", "")
            result["best_explanation"] = resp_check.get("best_explanation", "")
            result["best_quality"] = resp_check.get("best_quality", None)
            _apply_anchor_guardrail(result)
            result["after_quality"] = score_check
            q_color = G if score_check >= 4 else Y
            print(f"quality={q_color}{score_check}/5{W}")
            return result

        # Score < 4 → faux positif probable, relancer en mode UNRESOLVED
        print(f"{R}[score={score_check} < 4 → UNRESOLVED]{W}", end=" ", flush=True)
        result["unresolved_mode"] = True
        neighbor_ids = get_neighbor_acts_from_seeds(acts, candidate_ids, window)
        compare_acts_unres: list[tuple[str, str]] = []
        max_acts_fp = min(8 + window, 30)
        for aid in neighbor_ids:
            ad = acts.get(aid)
            if ad:
                compare_acts_unres.append((aid, _context_for_page(ad, page)))
            if len(compare_acts_unres) >= max_acts_fp:
                break
        prompt = prompt_assess_unresolved(
            item_label,
            compare_acts_unres,
            sibling_acts=sibling_acts,
            original_candidate_ids=candidate_ids,
        )
        resp = call_llm_json(client, prompt)
        if resp and isinstance(resp, dict):
            best_act = resp.get("best_act", "NONE")
            bq = resp.get("best_quality", 1)
            result["best_act"] = best_act
            result["best_quality"] = bq
            result["best_mot"] = resp.get("best_mot", "")
            result["best_citation"] = resp.get("best_citation", "")
            result["best_explanation"] = resp.get("best_explanation", "")
            result["found_mention"] = resp.get("found_mention", False)
            result["occurrence_count"] = int(resp.get("occurrence_count") or 0)
            result["quality"] = max(score_check, 1)
            result["current_is_best"] = False
            result["after_quality"] = bq if best_act not in ("", None, "NONE") else 1

            # ── FIX: Post-LLM guardrail for fallback UNRESOLVED ──
            provided_act_ids_fp = set(aid for aid, _ in compare_acts_unres)
            if best_act and best_act != "NONE" and best_act not in provided_act_ids_fp:
                print(
                    f" | {R}GUARDRAIL: best_act={best_act} not in provided acts → NONE{W}",
                    end="",
                )
                result["best_act"] = "NONE"
                result["best_quality"] = 1
                result["quality"] = 1
                result["after_quality"] = 1
                result["best_explanation"] = (
                    f"GUARDRAIL: LLM proposed {best_act} which was not in the provided act list."
                )
            _apply_anchor_guardrail(result)
        else:
            result["error"] = "LLM returned no valid JSON"
            result["best_act"] = "NONE"
            result["best_quality"] = 1
            result["quality"] = 1
            result["found_mention"] = False
        q = int(result["best_quality"] or 0)
        q_color = G if q >= 4 else (Y if q >= 3 else R)
        print(f"best_quality={q_color}{q}/5{W}", end="", flush=True)
        best_act = result.get("best_act", "NONE")
        if best_act and best_act != "NONE":
            print(f" | propose={Y}{best_act}{W}")
        else:
            print(f" | {R}NONE{W}")
        return result

    # Normal path — build compare_acts from neighbors
    neighbor_ids = get_neighbor_acts(acts, matched_act, candidate_ids, window)
    max_acts_normal = min(8 + window // 2, 20)
    compare_acts: list[tuple[str, str]] = [(matched_act, act_text)]
    for aid in neighbor_ids:
        if aid == matched_act:
            continue
        ad = acts.get(aid)
        if ad:
            compare_acts.append((aid, _context_for_page(ad, page)))
        if len(compare_acts) >= max_acts_normal:
            break

    prompt = prompt_assess_combined(
        item_label,
        matched_act,
        compare_acts,
        sibling_acts=sibling_acts,
        original_candidate_ids=candidate_ids,
    )
    resp = call_llm_json(client, prompt)

    if resp and isinstance(resp, dict):
        result["quality"] = resp.get("quality", 0)
        result["found_mention"] = resp.get("found_mention", False)
        result["occurrence_count"] = int(resp.get("occurrence_count") or 0)
        result["mot_exact"] = resp.get("mot_exact", "")
        result["citation"] = resp.get("citation", "")
        result["quality_explanation"] = resp.get("explanation", "")
        result["best_act"] = resp.get("best_act", matched_act)
        result["current_is_best"] = _safe_bool(resp.get("current_is_best"), True)
        result["best_mot"] = resp.get("best_mot", "")
        result["best_citation"] = resp.get("best_citation", "")
        result["best_explanation"] = resp.get("best_explanation", "")
        result["best_quality"] = resp.get("best_quality", None)
        _apply_anchor_guardrail(result)
    else:
        result["error"] = "LLM returned no valid JSON"
        result["quality"] = 0
        result["current_is_best"] = True
        result["best_act"] = matched_act

    q = result["quality"] or 0
    # Si le mot identifiant est un mot vide, le match n'est pas fiable
    if int(q) >= 3 and _is_trivial_mot(result.get("mot_exact", "")):
        print(f" | {Y}mot trivial '{result.get('mot_exact','')}' → quality clampée à 2{W}", end="")
        result["quality"] = 2
        q = 2
    q_color = G if int(q) >= 4 else (Y if int(q) >= 3 else R)
    print(f"quality={q_color}{q}/5{W}", end="", flush=True)

    # ── Phase 2 : si score < 3, full text sur candidats ±1 voisin ──
    # En cas d'égalité de score, on préfère l'acte candidat direct.
    p2_provided_ids: set[str] = set()
    if int(result.get("quality") or 0) < 3 and candidate_ids:
        all_ids_sorted = sorted(acts.keys())
        p2_ids: list[str] = []
        candidate_set = set(candidate_ids)
        # Candidats + leurs voisins ±1, candidats en premier pour priorité tie-break
        for aid in candidate_ids:
            if aid not in p2_ids:
                p2_ids.append(aid)
            if aid in all_ids_sorted:
                idx = all_ids_sorted.index(aid)
                for nb in [idx - 1, idx + 1]:
                    if 0 <= nb < len(all_ids_sorted):
                        nb_id = all_ids_sorted[nb]
                        if nb_id not in p2_ids:
                            p2_ids.append(nb_id)
        p2_acts: list[tuple[str, str]] = []
        for aid in p2_ids:
            ad = acts.get(aid)
            if ad:
                p2_acts.append((aid, _context_for_page(ad, page)))
                p2_provided_ids.add(aid)
        if p2_acts:
            # ── Check if acts fit in a single LLM call; batch if not ──
            batches, needed_chunking = _budget_acts_for_prompt(
                p2_acts, item_label, full_text_mode=True
            )
            n_batches = len(batches)
            print(
                f" → {Y}score<3, phase2 full-text ({len(p2_acts)} actes: {len(candidate_ids)} cands ±1"
                f"{f', {n_batches} batches' if needed_chunking else ''}){W}",
                end=" ",
                flush=True,
            )

            best_p2_resp = None
            best_p2_quality = -1

            for batch_i, batch_acts in enumerate(batches):
                p2_prompt = prompt_assess_combined(
                    item_label,
                    matched_act,
                    batch_acts,
                    sibling_acts=sibling_acts,
                    original_candidate_ids=candidate_ids,
                    full_text_mode=True,
                )
                p2_resp = call_llm_json(client, p2_prompt)
                if p2_resp and isinstance(p2_resp, dict):
                    q = int(p2_resp.get("quality") or 0)
                    if q > best_p2_quality:
                        best_p2_quality = q
                        best_p2_resp = p2_resp

            p2_resp = best_p2_resp
            if (
                p2_resp
                and isinstance(p2_resp, dict)
                and int(p2_resp.get("quality") or 0) >= 2
            ):
                p2_best = (p2_resp.get("best_act") or "").strip()
                p2_bq = int(p2_resp.get("best_quality") or p2_resp.get("quality") or 0)
                # Tie-break : si le LLM propose un voisin (hors candidats directs) mais que
                # l'acte assigné est un candidat direct avec le même score → préférer le candidat.
                if (
                    p2_best
                    and p2_best not in candidate_set
                    and matched_act in candidate_set
                ):
                    if int(p2_resp.get("quality") or 0) >= p2_bq:
                        p2_best = matched_act
                result["quality"] = p2_resp.get("quality", 0)
                result["found_mention"] = p2_resp.get("found_mention", False)
                result["occurrence_count"] = int(p2_resp.get("occurrence_count") or 0)
                result["mot_exact"] = p2_resp.get("mot_exact", "")
                result["citation"] = p2_resp.get("citation", "")
                result["quality_explanation"] = p2_resp.get("explanation", "")
                result["best_act"] = (
                    p2_best if p2_best else p2_resp.get("best_act", matched_act)
                )
                result["current_is_best"] = _safe_bool(
                    p2_resp.get("current_is_best"), True
                )
                result["best_mot"] = p2_resp.get("best_mot", "")
                result["best_citation"] = p2_resp.get("best_citation", "")
                result["best_explanation"] = "PHASE2_FULLTEXT: " + str(
                    p2_resp.get("best_explanation", "")
                )
                result["best_quality"] = p2_resp.get("best_quality", None)
                _apply_anchor_guardrail(result)
                q = result["quality"] or 0
                q_color = G if int(q) >= 4 else (Y if int(q) >= 3 else R)
                print(f"quality={q_color}{q}/5{W}", end="", flush=True)
            else:
                print(f"{R}phase2 no match{W}", end="", flush=True)

    # ── Retry with wider window if NONE ──
    first_best = result.get("best_act", "")
    first_quality = result.get("quality", 0)
    if first_best == "NONE" and window > 0:
        retry_win = window * RETRY_WINDOW_MULTIPLIER
        result["retry_performed"] = True
        result["initial_quality"] = first_quality
        result["initial_best_act"] = first_best
        result["retry_window"] = retry_win
        print(f" → {Y}NONE, retrying ±{retry_win}{W}", end=" ", flush=True)

        retry_neighbor_ids = get_neighbor_acts(
            acts, matched_act, candidate_ids, retry_win
        )
        retry_compare: list[tuple[str, str]] = [(matched_act, act_text)]
        for aid in retry_neighbor_ids:
            if aid == matched_act:
                continue
            ad = acts.get(aid)
            if ad:
                retry_compare.append((aid, _context_for_page(ad, page)))
            if len(retry_compare) >= RETRY_MAX_ACTS:
                break
        result["retry_n_acts"] = len(retry_compare)

        retry_prompt = prompt_assess_combined(
            item_label,
            matched_act,
            retry_compare,
            sibling_acts=sibling_acts,
            current_act_budget=RETRY_CURRENT_ACT_BUDGET,
            original_candidate_ids=candidate_ids,
        )
        retry_resp = call_llm_json(client, retry_prompt)
        if retry_resp and isinstance(retry_resp, dict):
            result["quality"] = retry_resp.get("quality", 0)
            result["found_mention"] = retry_resp.get("found_mention", False)
            result["mot_exact"] = retry_resp.get("mot_exact", "")
            result["citation"] = retry_resp.get("citation", "")
            result["quality_explanation"] = retry_resp.get("explanation", "")
            result["best_act"] = retry_resp.get("best_act", matched_act)
            result["current_is_best"] = _safe_bool(
                retry_resp.get("current_is_best"), True
            )
            result["best_mot"] = retry_resp.get("best_mot", "")
            result["best_citation"] = retry_resp.get("best_citation", "")
            result["best_explanation"] = retry_resp.get("best_explanation", "")
            result["best_quality"] = retry_resp.get("best_quality", None)
            _apply_anchor_guardrail(result)
            q = result["quality"] or 0
            q_color = G if int(q) >= 4 else (Y if int(q) >= 3 else R)
            print(
                f"quality={q_color}{q}/5{W} ({len(retry_compare)} acts)",
                end="",
                flush=True,
            )
        else:
            print(f"{R}retry failed{W}", end="", flush=True)

    # ── FIX: Post-LLM validation guardrail ──
    # Build set of all act IDs that were actually provided to the LLM (phases 1 + 2)
    provided_act_ids = set(aid for aid, _ in compare_acts) | p2_provided_ids
    available_candidate_ids = [
        c for c in candidate_ids if c not in (sibling_acts or [])
    ]
    best_act_raw = (result.get("best_act") or "").strip()

    if best_act_raw and best_act_raw != "NONE" and best_act_raw != matched_act:
        # Case 1: LLM proposed an act that wasn't even in the provided list → reject
        if best_act_raw not in provided_act_ids:
            print(
                f" | {R}GUARDRAIL: best_act={best_act_raw} not in provided acts → fallback to {matched_act}{W}",
                end="",
            )
            result["best_act"] = matched_act
            result["current_is_best"] = True
            result["best_explanation"] = (
                f"GUARDRAIL: LLM proposed {best_act_raw} which was not in the provided act list. "
                f"Falling back to current assignment {matched_act}."
            )

        # Case 2: LLM proposed a sibling (already assigned to same label) → handled below in sibling-covered

    # ── sibling-covered post-process ──
    is_best = result.get("current_is_best", True)
    best_act = result.get("best_act", "")
    if (
        (not is_best)
        and best_act
        and best_act != matched_act
        and best_act in sibling_acts
    ):
        result["sibling_covered"] = True
        result["current_is_best"] = True
        result["best_explanation"] = (
            f"LLM suggested {best_act} but it is already assigned to another row of this label "
            f"— this row likely corresponds to a different page occurrence."
        )
        print(f" | {G}confirmed (sibling: {best_act}){W}")
    elif not is_best and best_act and best_act != matched_act and best_act != "NONE":
        bq_display = result.get("best_quality") or "?"
        bq_color = (
            G if int(bq_display or 0) >= 4 else (Y if int(bq_display or 0) >= 3 else R)
        )
        print(f" | better={Y}{best_act}{W} {bq_color}({bq_display}/5){W}")
    else:
        print(f" | {G}confirmed{W}")

    # ── after_quality projection ──
    try:
        bq = int(result.get("best_quality") or 0)
    except Exception:
        bq = 0
    try:
        qcur = int(result.get("quality") or 0)
    except Exception:
        qcur = 0
    if bq <= 0:
        bq = qcur
    result["best_quality"] = bq

    will_change = (
        (result.get("current_is_best") is False)
        and (result.get("best_act") not in (None, "", "NONE"))
        and (not result.get("sibling_covered", False))
        and (result.get("best_act") != matched_act)
    )
    result["after_quality"] = bq if will_change else qcur

    # ── Si score final < 3 → forcer UNRESOLVED pour global search ──
    final_q = int(result["after_quality"] or 0)
    if final_q < 3:
        print(f" | {R}score {final_q} < 3 → UNRESOLVED (global search){W}")
        result["unresolved_mode"] = True
        result["matched_act"] = ""
        result["best_act"] = "NONE"
        result["best_quality"] = 1
        result["quality"] = 1
        result["after_quality"] = 1
        result["current_is_best"] = True
        result["citation"] = ""
        result["mot_exact"] = ""
        result["best_citation"] = ""
        result["best_mot"] = ""

    return result


# ============================================================
# Post-assessment dedup: same label → same act collision guard
# ============================================================


def _norm_label_for_dedup(label: str) -> str:
    """Normalize label for dedup comparison."""
    s = _strip_accents_fold(label).strip()
    s = re.sub(r"[^a-z0-9 ]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _norm_citation_for_dedupe(citation: str) -> str:
    c = str(citation or "").strip()
    if not c:
        return ""
    c = _strip_accents_fold(c)
    c = re.sub(r"\s+", " ", c)
    return c[:200]


_MOT_STOPWORDS = {
    # latin
    "de", "in", "et", "ad", "ex", "per", "cum", "pro", "ab", "a", "ut", "non",
    "se", "que", "qui", "vel", "seu", "ac", "at", "aut", "nec", "est", "sunt",
    "nos", "nos", "vos", "eis", "sibi", "inde", "ubi", "ibi", "iam", "tam",
    # français médiéval/moderne
    "de", "du", "des", "le", "la", "les", "en", "et", "sur", "par", "au",
    "aux", "un", "une", "ou", "ni", "si", "ne", "que", "qui", "se",
}


def _is_trivial_mot(mot: str) -> bool:
    """Return True if mot_exact is a stop word carrying no identifying value."""
    m = _strip_accents_fold(str(mot or "").strip().lower())
    return len(m) <= 2 or m in _MOT_STOPWORDS


def _citation_is_exploitable(citation: str, min_len: int = 25) -> bool:
    c = str(citation or "").strip()
    if len(c) < min_len:
        return False
    # rejet des citations trop génériques / bruit d'appareil critique minimal
    generic_patterns = [
        r"^datum\b",
        r"^actum\b",
        r"^anno\b",
        r"^mense\b",
        r"^apud\b",
        r"d'apres gaigneres",
        r"sceaux pendaient",
    ]
    cf = _strip_accents_fold(c)
    if any(re.search(p, cf) for p in generic_patterns):
        return False
    return True


def _row_dupe_priority(row, conf_rank: dict, method_rank: dict) -> tuple:
    conf = conf_rank.get(str(row.get("confidence", "") or "").strip().upper(), 0)
    if str(row.get("confidence", "") or "").strip().upper() in (
        "RESOLVED_QA",
        "RESOLVED_GLOBAL",
    ):
        conf = max(conf, 4)
    meth = method_rank.get(str(row.get("match_method", "") or "").strip(), 0)
    cit = str(row.get("citation_preuve", "") or "")
    exploitable = 1 if _citation_is_exploitable(cit) else 0
    cit_len = len(cit.strip())
    cand_match = (
        1
        if str(row.get("matched_act", "") or "").strip()
        in set(str(row.get("candidates", "") or "").split())
        else 0
    )
    return (exploitable, cand_match, conf, meth, cit_len)


def _direct_index_references(df: pd.DataFrame) -> pd.Series:
    if "link_type" in df.columns:
        return df["link_type"].eq("index_reference")
    return pd.Series(False, index=df.index)


def _same_act_group_split(df, grp, conf_rank: dict, method_rank: dict):
    """For rows sharing same normalized label + same matched_act:
    - if rows have DISTINCT page numbers (page_pbN), keep them all (legitimate multi-ref:
      the same entity appears on several different pages within the same act)
    - elif several rows have DISTINCT exploitable citations, keep them all (legitimate multi-ref)
    - else choose winner by exploitable citation first, then candidates/conf/method/citation length
    Returns (keep_indices, loser_indices, winner_idx_or_None).
    """
    idxs = grp.index.tolist()

    # ── PRIORITÉ 1 : pages distinctes = multi-ref légitime garantie ──
    # Chaque <ref n="NNN-PPP"> dans l'index correspond à une occurrence précise
    # sur la page PPP de l'acte NNN. Si les pages diffèrent, ce sont des
    # occurrences différentes dans l'acte → garder toutes les rows.
    if "page_pbN" in df.columns:
        pages = [str(df.at[i, "page_pbN"]).strip() for i in idxs]
        if len(set(p for p in pages if p)) > 1:
            # Toutes les rows sont légitimes
            return set(idxs), [], None

    # ── PRIORITÉ 2 : citations exploitables distinctes ──
    exploitable = []
    seen_cits = set()
    for i in idxs:
        cit_norm = _norm_citation_for_dedupe(df.at[i, "citation_preuve"])
        if _citation_is_exploitable(df.at[i, "citation_preuve"]) and cit_norm:
            exploitable.append((i, cit_norm))
            seen_cits.add(cit_norm)

    if len(seen_cits) >= 2:
        keep = {i for i, cit in exploitable}
        losers = [i for i in idxs if i not in keep]
        return keep, losers, None

    # ── Sinon : vraie dupe, garder le meilleur ──
    scored = sorted(
        idxs,
        key=lambda i: _row_dupe_priority(df.loc[i], conf_rank, method_rank),
        reverse=True,
    )
    winner_idx = scored[0]
    keep = {winner_idx}
    losers = [i for i in scored[1:]]
    return keep, losers, winner_idx


def preprocess_resolve_dupes(df: pd.DataFrame) -> pd.DataFrame:
    """Détecte et corrige les doublons produits par resolve.py AVANT l'assessment.

    Cas visé : deux (ou plus) rows avec le même item_label ET le même matched_act,
    mais des candidats différents (pages différentes de l'index).
    resolve.py n'a pas trouvé de fallback pour la row perdante et l'a laissée
    sur le même acte que la gagnante.

    Stratégie :
      - Gagnante : row avec la meilleure citation (non vide) + confidence la plus
        haute (HIGH > MEDIUM > LOW > UNRESOLVED) + méthode la plus fiable
        (GLOBAL_HUNGARIAN > PHASE0_UNIQUE_ACT > ASSESS_QA > MANUAL_FIX).
      - Perdante(s) : matched_act vidé → seront traitées en mode UNRESOLVED
        avec leurs propres candidats lors de l'assessment.

    La colonne match_method de la perdante est marquée "DUPE_RESOLVE" pour
    traçabilité. La colonne confidence passe à "UNRESOLVED".

    Ne touche pas aux multi-refs légitimes : si l'acte mentionne l'entité
    autant de fois qu'il y a de claimants (occurrence_count > 1 connu),
    on laisse passer — mais à ce stade pré-assessment on n'a pas ce chiffre,
    donc on se base uniquement sur les heuristiques de qualité.
    """
    CONF_RANK = {
        "HIGH": 4,
        "RESOLVED_QA": 4,
        "RESOLVED_GLOBAL": 4,
        "MEDIUM": 3,
        "LOW": 2,
        "UNRESOLVED": 1,
        "": 0,
    }
    METHOD_RANK = {
        "GLOBAL_HUNGARIAN": 5,
        "PHASE0_UNIQUE_ACT": 4,
        "ASSESS_QA": 3,
        "MANUAL_FIX": 2,
        "ASSESS_QA_NO_MATCH": 1,
        "UNRESOLVED": 0,
        "": 0,
    }

    if "matched_act" not in df.columns or "item_label" not in df.columns:
        return df

    df = df.copy()
    n_fixed = 0

    # Grouper par (item_label normalisé, matched_act)
    df["_norm_label"] = df["item_label"].apply(_norm_label_for_dedup)
    df["_matched_act_strip"] = df["matched_act"].str.strip()

    groups = df[(df["_matched_act_strip"] != "") & ~_direct_index_references(df)].groupby(
        ["_norm_label", "_matched_act_strip"]
    )

    for (norm_label, act), grp in groups:
        if len(grp) <= 1:
            continue

        # Scorer chaque row : (conf_rank, method_rank, citation_len)
        def _row_score(row) -> tuple:
            conf = CONF_RANK.get(
                str(row.get("confidence", "") or "").strip().upper(), 0
            )
            meth = METHOD_RANK.get(str(row.get("match_method", "") or "").strip(), 0)
            cit_len = len(str(row.get("citation_preuve", "") or ""))
            return (conf, meth, cit_len)

        keep_idxs, loser_idxs, winner_idx = _same_act_group_split(
            df, grp, CONF_RANK, METHOD_RANK
        )

        if winner_idx is None:
            print(
                f"  {G}[DUPE_RESOLVE_SKIP]{W} '{grp.iloc[0].get('item_label', '')}' : multi-ref légitime dans le même acte (citations exploitables distinctes)"
            )

        for loser_idx in loser_idxs:
            old_act = df.at[loser_idx, "matched_act"]
            old_method = df.at[loser_idx, "match_method"]
            old_conf = df.at[loser_idx, "confidence"]
            old_cit = df.at[loser_idx, "citation_preuve"]

            df.at[loser_idx, "matched_act"] = ""
            df.at[loser_idx, "citation_preuve"] = ""
            df.at[loser_idx, "gemini_mot"] = ""
            df.at[loser_idx, "confidence"] = "UNRESOLVED"
            df.at[loser_idx, "match_method"] = "DUPE_RESOLVE"
            if winner_idx is None:
                df.at[loser_idx, "gemini_reason_match"] = (
                    f"DUPE_RESOLVE: même acte {old_act}, mais autre row avec citation exploitable distincte dans le même acte. "
                    f"Réassignement nécessaire pour cette row sans preuve suffisante."
                )
            else:
                df.at[loser_idx, "gemini_reason_match"] = (
                    f"DUPE_RESOLVE: même acte {old_act} que row {winner_idx}; row {winner_idx} prioritaire "
                    f"car citation_preuve exploitable sur cet acte. Réassignement nécessaire."
                )

            print(
                f"  {Y}[DUPE_RESOLVE]{W} '{df.at[loser_idx, 'item_label']}' row {loser_idx}: "
                f"acte {old_act} libéré (citation_exploitable={_citation_is_exploitable(old_cit)}, méthode={old_method})"
            )
            n_fixed += 1

    df.drop(columns=["_norm_label", "_matched_act_strip"], inplace=True)

    if n_fixed:
        print(
            f"\n{Y}🔧 preprocess_resolve_dupes: {n_fixed} row(s) libérée(s) → UNRESOLVED{W}\n"
        )

    return df


def cleanup_csv_dupes(csv_path: str) -> int:
    """Nettoie les doublons dans le CSV source AVANT l'assessment.

    Tourne sur le CSV entier (pas seulement sampled) pour attraper les dupes
    cross-run produites par des passes d'assess successives.

    Deux passes :
      Pass A — même item_label + même matched_act
               → le perdant (moins bon score) : matched_act vidé → UNRESOLVED
      Pass B — même item_label + même citation_preuve, actes différents
               → vérifier si c'est une multi-ref légitime (actes vraiment distincts)
               → si dupes pures (même acte) : déjà couverts par Pass A
               → si citation identique dans actes différents mais même label :
                 perdant vidé seulement si la citation est "trop courte" pour
                 être une vraie multi-ref (< 30 chars = formule générique)

    Scoring : HIGH > RESOLVED_QA ≥ RESOLVED_GLOBAL > MEDIUM > ASSESS_QA > LOW > UNRESOLVED
              + longueur citation comme tiebreaker.

    Retourne le nombre de rows corrigées.
    """
    CONF_RANK = {
        "HIGH": 5,
        "RESOLVED_QA": 4,
        "RESOLVED_GLOBAL": 4,
        "MEDIUM": 3,
        "LOW": 2,
        "UNRESOLVED": 1,
        "ASSESS_QA": 3,
        "": 0,
    }
    METHOD_RANK = {
        "GLOBAL_HUNGARIAN": 5,
        "PHASE0_UNIQUE_ACT": 4,
        "ASSESS_QA": 3,
        "MANUAL_FIX": 2,
        "ASSESS_QA_NO_MATCH": 1,
        "DUPE_RESOLVE": 0,
        "UNRESOLVED": 0,
        "": 0,
    }
    MIN_CITATION_GENERIC = (
        30  # citations < 30 chars = formule générique (pas multi-ref légitime)
    )

    df = pd.read_csv(csv_path, sep=";", encoding="utf-8-sig", dtype=str).fillna("")
    n_fixed = 0

    def _row_score(row) -> tuple:
        conf = CONF_RANK.get(str(row.get("confidence", "") or "").strip().upper(), 0)
        # RESOLVED_QA / RESOLVED_GLOBAL sont des valeurs de confidence
        if str(row.get("confidence", "")).strip().upper() in (
            "RESOLVED_QA",
            "RESOLVED_GLOBAL",
        ):
            conf = 4
        meth = METHOD_RANK.get(str(row.get("match_method", "") or "").strip(), 0)
        cit_len = len(str(row.get("citation_preuve", "") or ""))
        return (conf, meth, cit_len)

    df["_norm_label"] = df["item_label"].apply(_norm_label_for_dedup)
    df["_act_strip"] = df["matched_act"].str.strip()
    df["_cit_norm"] = df["citation_preuve"].apply(
        lambda c: _strip_accents_fold(str(c).strip())[:120]
    )

    # ── Pass A : même label + même acte ──
    groups_a = df[(df["_act_strip"] != "") & ~_direct_index_references(df)].groupby(
        ["_norm_label", "_act_strip"]
    )
    for (norm_label, act), grp in groups_a:
        if len(grp) <= 1:
            continue
        keep_idxs, loser_idxs, winner_idx = _same_act_group_split(
            df, grp, CONF_RANK, METHOD_RANK
        )
        if winner_idx is None:
            print(
                f"  {G}[CLEANUP_A_SKIP]{W} '{grp.iloc[0].get('item_label', '')}' : multi-ref légitime dans le même acte (citations exploitables distinctes)"
            )
        for loser_idx in loser_idxs:
            old_act = df.at[loser_idx, "matched_act"]
            old_conf = df.at[loser_idx, "confidence"]
            old_cit = df.at[loser_idx, "citation_preuve"]
            df.at[loser_idx, "matched_act"] = ""
            df.at[loser_idx, "citation_preuve"] = ""
            df.at[loser_idx, "gemini_mot"] = ""
            df.at[loser_idx, "confidence"] = "UNRESOLVED"
            df.at[loser_idx, "match_method"] = "DUPE_RESOLVE"
            if winner_idx is None:
                df.at[loser_idx, "gemini_reason_match"] = (
                    f"CLEANUP_DUPE_A: même acte {old_act}, mais autre row avec citation exploitable distincte dans le même acte. "
                    f"Réassignement nécessaire pour cette row sans preuve suffisante."
                )
            else:
                df.at[loser_idx, "gemini_reason_match"] = (
                    f"CLEANUP_DUPE_A: même acte {old_act} que row {winner_idx}; row {winner_idx} prioritaire "
                    f"car citation_preuve exploitable sur cet acte. Réassignement nécessaire."
                )
            print(
                f"  {Y}[CLEANUP_A]{W} '{df.at[loser_idx, 'item_label']}' row {loser_idx}: "
                f"acte {old_act} libéré (citation_exploitable={_citation_is_exploitable(old_cit)}, conf={old_conf})"
            )
            n_fixed += 1

    # ── Pass B : même label + même citation courte/générique, actes différents ──
    # (citations longues > 30 chars dans actes différents = multi-ref légitime possible)
    df["_act_strip"] = df["matched_act"].str.strip()  # refresh après Pass A
    cit_mask = (df["_cit_norm"].str.len() > 0) & (
        df["citation_preuve"].str.len() < MIN_CITATION_GENERIC
    )
    groups_b = df[cit_mask & (df["_act_strip"] != "")].groupby(
        ["_norm_label", "_cit_norm"]
    )
    for (norm_label, cit_norm), grp in groups_b:
        if len(grp) <= 1:
            continue
        # Actes distincts → multi-ref possible, mais citation trop courte = formule générique
        acts_in_group = set(grp["_act_strip"].tolist())
        scored = sorted(
            grp.index.tolist(), key=lambda i: _row_score(df.loc[i]), reverse=True
        )
        winner_idx = scored[0]
        for loser_idx in scored[1:]:
            old_act = df.at[loser_idx, "matched_act"]
            old_cit = df.at[loser_idx, "citation_preuve"]
            old_conf = df.at[loser_idx, "confidence"]
            df.at[loser_idx, "citation_preuve"] = ""
            df.at[loser_idx, "gemini_mot"] = ""
            # Ne pas vider matched_act si actes distincts (peut être multi-ref réelle)
            # Mais signaler pour review
            df.at[loser_idx, "gemini_reason_match"] = (
                f"CLEANUP_DUPE_B: citation générique partagée avec row {winner_idx} "
                f"('{old_cit[:60]}'). Citation vidée, acte {old_act} conservé pour review."
            )
            print(
                f"  {Y}[CLEANUP_B]{W} '{df.at[loser_idx, 'item_label']}' row {loser_idx}: "
                f"citation générique vidée (acte {old_act} conservé, conf={old_conf})"
            )
            n_fixed += 1

    df.drop(columns=["_norm_label", "_act_strip", "_cit_norm"], inplace=True)

    # ── Pass C : rows DUPE_RESOLVE/UNRESOLVED sans matched_act mais avec citation orpheline ──
    # Héritage d'anciens runs qui ne vidaient pas citation_preuve. On nettoie.
    if "match_method" in df.columns and "matched_act" in df.columns:
        orphan_mask = (
            (df["matched_act"].str.strip() == "")
            & (df["citation_preuve"].str.strip() != "")
            & (df["match_method"].isin(["DUPE_RESOLVE", "ASSESS_QA_NO_MATCH"]))
        )
        orphan_indices = df[orphan_mask].index.tolist()
        for idx in orphan_indices:
            old_cit = df.at[idx, "citation_preuve"]
            df.at[idx, "citation_preuve"] = ""
            df.at[idx, "gemini_mot"] = ""
            print(
                f"  {Y}[CLEANUP_C]{W} '{df.at[idx, 'item_label']}' row {idx}: "
                f"citation orpheline vidée (méthode={df.at[idx, 'match_method']})"
            )
            n_fixed += 1

    # ── Pass E : même citation_preuve dans actes différents, cross-label ──
    # Ex: deux labels distincts (variantes du même nom) pointent le même acte avec
    # la même citation → légitime. Mais si citation identique dans actes DIFFÉRENTS
    # pour le même label → un des deux est faux.
    df["_act_strip2"] = df["matched_act"].str.strip()
    df["_cit_norm2"] = df["citation_preuve"].apply(
        lambda c: (
            _strip_accents_fold(str(c).strip())[:120]
            if len(str(c).strip()) >= MIN_CITATION_GENERIC
            else ""
        )
    )
    df["_norm_label3"] = df["item_label"].apply(_norm_label_for_dedup)
    cit_e_mask = (df["_cit_norm2"] != "") & (df["_act_strip2"] != "")
    groups_e = df[cit_e_mask].groupby(["_norm_label3", "_cit_norm2"])
    for (norm_label, cit_norm), grp in groups_e:
        if len(grp) <= 1:
            continue
        acts_in_grp = set(grp["_act_strip2"].tolist())
        if len(acts_in_grp) <= 1:
            continue  # même acte → déjà géré par Pass A
        # Même label, même citation, actes différents → un seul peut être correct
        scored = sorted(
            grp.index.tolist(), key=lambda i: _row_score(df.loc[i]), reverse=True
        )
        winner_idx = scored[0]
        for loser_idx in scored[1:]:
            old_act = df.at[loser_idx, "matched_act"]
            old_conf = df.at[loser_idx, "confidence"]
            df.at[loser_idx, "citation_preuve"] = ""
            df.at[loser_idx, "gemini_mot"] = ""
            df.at[loser_idx, "gemini_reason_match"] = (
                f"CLEANUP_E: même citation que row {winner_idx} dans un acte différent "
                f"({old_act} vs {df.at[winner_idx, 'matched_act']}). Citation vidée."
            )
            print(
                f"  {Y}[CLEANUP_E]{W} '{df.at[loser_idx, 'item_label']}' row {loser_idx}: "
                f"citation dupe cross-acte vidée (acte {old_act}, conf={old_conf})"
            )
            n_fixed += 1
    df.drop(columns=["_act_strip2", "_cit_norm2", "_norm_label3"], inplace=True)

    # ── Pass D : dupes global_suggestion_citation ──
    # Même (label_norm, cit_norm) → un seul gagnant par label, les autres vidés.
    # Labels différents avec même citation = multi-ref légitime → OK.
    if "global_suggestion_citation" in df.columns:
        df["_gs_cit_norm"] = df["global_suggestion_citation"].apply(
            lambda c: (
                _strip_accents_fold(str(c).strip())[:120]
                if len(str(c).strip()) >= 15
                else ""
            )
        )
        df["_gs_label_norm"] = df["item_label"].apply(_norm_label_for_dedup)
        gs_mask = df["_gs_cit_norm"] != ""
        groups_d = df[gs_mask].groupby(["_gs_label_norm", "_gs_cit_norm"])
        for (norm_label, cit_norm), grp in groups_d:
            if len(grp) <= 1:
                continue
            scored = sorted(
                grp.index.tolist(),
                key=lambda i: (int(df.at[i, "global_suggestion_quality"] or 0), -i),
                reverse=True,
            )
            winner_idx = scored[0]
            for loser_idx in scored[1:]:
                old_gs = df.at[loser_idx, "global_suggestion"]
                df.at[loser_idx, "global_suggestion"] = ""
                df.at[loser_idx, "global_suggestion_quality"] = ""
                df.at[loser_idx, "global_suggestion_mot"] = ""
                df.at[loser_idx, "global_suggestion_citation"] = ""
                df.at[loser_idx, "global_suggestion_explanation"] = (
                    f"CLEANUP_D: global_suggestion_citation dupe avec row {winner_idx} "
                    f"(original: {old_gs})"
                )
                print(
                    f"  {Y}[CLEANUP_D]{W} '{df.at[loser_idx, 'item_label']}' row {loser_idx}: "
                    f"global_suggestion dupe vidée (était {old_gs})"
                )
                n_fixed += 1
        df.drop(columns=["_gs_cit_norm", "_gs_label_norm"], inplace=True)

    if n_fixed:
        df.to_csv(csv_path, sep=";", index=False, encoding="utf-8-sig")
        print(
            f"\n{Y}🔧 cleanup_csv_dupes: {n_fixed} correction(s) écrites dans {csv_path}{W}\n"
        )
    else:
        print(f"{G}✅ cleanup_csv_dupes: aucun doublon détecté dans le CSV{W}")

    return n_fixed


# ============================================================
# Multi-ref analysis: count real mentions in act text
# ============================================================


def _count_label_mentions_in_act(item_label: str, act_text: str) -> int:
    """Heuristic: count how many times item_label's main keyword(s) appear
    in the act text (accent-folded, case-insensitive).

    Returns the max count across all keyword variants (not the sum, to avoid
    double-counting 'Albertus' and 'Albert' hitting the same passage).
    """
    if not act_text or not item_label:
        return 0

    text_fold = _strip_accents_fold(act_text)
    keywords = _parse_label_keywords(item_label)
    if not keywords:
        return 0

    variants = [v.strip() for v in item_label.split(";") if v.strip()]
    all_forms: list[str] = []
    for v in variants:
        vf = _strip_accents_fold(v).strip()
        if len(vf) >= 3:
            all_forms.append(vf)
    for kw in keywords:
        kwf = _strip_accents_fold(kw)
        if len(kwf) >= 3 and kwf not in all_forms:
            all_forms.append(kwf)

    if not all_forms:
        return 0

    max_count = 0
    for form in all_forms:
        try:
            if len(form) <= 4:
                pattern = r"\b" + re.escape(form) + r"\b"
            else:
                pattern = re.escape(form)
            hits = len(re.findall(pattern, text_fold))
            if hits > max_count:
                max_count = hits
        except re.error:
            pass

    return max_count


def preprocess_multiref_analysis(
    df: pd.DataFrame,
    acts: dict[str, dict],
) -> tuple[pd.DataFrame, dict[tuple[str, str], int]]:
    """Analyse pré-assessment des multi-refs pour distinguer :
      1. Vrai multi-ref légitime (l'entité apparaît N fois dans l'acte)
      2. Faux doublon / erreur XML (N refs mais < N occurrences réelles)
      3. Ref mal assignée (entité absente de l'acte B, mais présente dans acte A)

    Returns:
      - df modifié (rows excédentaires libérées)
      - verified_slots: dict (label, act) → nombre d'occurrences vérifiées
        par analyse texte (pour remplacer label_act_slots dans le worker)
    """
    CONF_RANK = {
        "HIGH": 4,
        "RESOLVED_QA": 4,
        "RESOLVED_GLOBAL": 4,
        "MEDIUM": 3,
        "LOW": 2,
        "UNRESOLVED": 1,
        "": 0,
    }
    METHOD_RANK = {
        "GLOBAL_HUNGARIAN": 5,
        "PHASE0_UNIQUE_ACT": 4,
        "ASSESS_QA": 3,
        "MANUAL_FIX": 2,
        "ASSESS_QA_NO_MATCH": 1,
        "DUPE_RESOLVE": 0,
        "UNRESOLVED": 0,
        "": 0,
    }

    if "matched_act" not in df.columns or "item_label" not in df.columns:
        return df, {}

    df = df.copy()
    n_freed = 0
    n_xml_errors = 0
    verified_slots: dict[tuple[str, str], int] = {}

    df["_mra_norm_label"] = df["item_label"].apply(_norm_label_for_dedup)
    df["_mra_act_strip"] = df["matched_act"].str.strip()

    # ── Pass 1: Same label + same act with N > 1 rows ──
    groups_same_act = df[df["_mra_act_strip"] != ""].groupby(
        ["_mra_norm_label", "_mra_act_strip"]
    )

    for (norm_label, act_id), grp in groups_same_act:
        n_rows = len(grp)
        raw_label = grp.iloc[0].get("item_label", "")

        act_data = acts.get(act_id)
        if not act_data:
            verified_slots[(raw_label, act_id)] = n_rows
            continue

        mention_count = _count_label_mentions_in_act(
            raw_label, act_data.get("text", "")
        )
        verified_slots[(raw_label, act_id)] = max(mention_count, 1)

        if n_rows <= 1:
            continue

        if mention_count >= n_rows:
            print(
                f"  {G}[MULTIREF_OK]{W} '{raw_label}' × {n_rows} in {act_id} "
                f"(mentions={mention_count} ≥ rows={n_rows})"
            )
            continue

        # ── Not enough real mentions for all rows → free the weakest ──
        n_to_keep = max(mention_count, 1)
        n_to_free = n_rows - n_to_keep

        idxs = grp.index.tolist()

        def _score(idx):
            row = df.loc[idx]
            conf = CONF_RANK.get(
                str(row.get("confidence", "") or "").strip().upper(), 0
            )
            meth = METHOD_RANK.get(str(row.get("match_method", "") or "").strip(), 0)
            cit = str(row.get("citation_preuve", "") or "")
            exploitable = 1 if _citation_is_exploitable(cit) else 0
            return (exploitable, conf, meth, len(cit.strip()))

        scored = sorted(idxs, key=_score, reverse=True)
        losers = scored[n_to_keep:]

        for loser_idx in losers:
            df.at[loser_idx, "matched_act"] = ""
            df.at[loser_idx, "confidence"] = "UNRESOLVED"
            df.at[loser_idx, "match_method"] = "MULTIREF_XML_ERROR"
            df.at[loser_idx, "gemini_reason_match"] = (
                f"MULTIREF_ANALYSIS: {n_rows} rows revendiquent {act_id} pour '{raw_label}', "
                f"mais seulement {mention_count} mention(s) détectée(s) dans l'acte. "
                f"Row libérée pour réassignement par le LLM."
            )
            n_freed += 1
            n_xml_errors += 1

        print(
            f"  {Y}[MULTIREF_XML_ERROR]{W} '{raw_label}' × {n_rows} in {act_id}: "
            f"mentions={mention_count}, freed {n_to_free} row(s)"
        )

    # ── Pass 2: Same label + different acts ──
    groups_by_label = df[df["_mra_act_strip"] != ""].groupby("_mra_norm_label")

    for norm_label, grp in groups_by_label:
        unique_acts = grp["_mra_act_strip"].unique()
        if len(unique_acts) <= 1:
            continue

        raw_label = grp.iloc[0].get("item_label", "")

        act_mentions: dict[str, int] = {}
        for act_id in unique_acts:
            act_data = acts.get(act_id)
            if act_data:
                act_mentions[act_id] = _count_label_mentions_in_act(
                    raw_label, act_data.get("text", "")
                )
            else:
                act_mentions[act_id] = 0

        for idx in grp.index:
            act_id = df.at[idx, "_mra_act_strip"]
            if act_mentions.get(act_id, 0) == 0:
                sibling_with_mention = [
                    a for a in unique_acts if a != act_id and act_mentions.get(a, 0) > 0
                ]
                if sibling_with_mention:
                    df.at[idx, "matched_act"] = ""
                    df.at[idx, "confidence"] = "UNRESOLVED"
                    df.at[idx, "match_method"] = "MULTIREF_NO_MENTION"
                    df.at[idx, "gemini_reason_match"] = (
                        f"MULTIREF_ANALYSIS: '{raw_label}' non détecté dans {act_id} "
                        f"(0 mention), mais présent dans {', '.join(sibling_with_mention)}. "
                        f"Row libérée pour réassignement via LLM."
                    )
                    n_freed += 1
                    print(
                        f"  {Y}[MULTIREF_NO_MENTION]{W} '{raw_label}' row {idx}: "
                        f"0 mention dans {act_id}, présent dans "
                        f"{', '.join(sibling_with_mention)} → UNRESOLVED"
                    )

    df.drop(columns=["_mra_norm_label", "_mra_act_strip"], inplace=True)

    if n_freed:
        print(
            f"\n{Y}🔧 preprocess_multiref_analysis: {n_freed} row(s) libérée(s) "
            f"({n_xml_errors} erreurs XML, {n_freed - n_xml_errors} sans mention){W}\n"
        )
    else:
        print(f"  {G}Aucune correction multi-ref nécessaire.{W}")

    return df, verified_slots


def dedup_best_act_collisions(
    results: list[dict], acts: dict[str, dict] | None = None
) -> list[dict]:
    """Post-assessment guard: if two results with the same normalised label
    both propose the same effective act (best_act or matched_act), the
    lower-scoring one is flagged as a collision.

    Guard-rails to preserve legitimate multi-refs:
      1. occurrence_count >= nb_rows → LLM confirmed multiple occurrences
      2. All citations distinct and exploitable → real multi-ref
      3. Text mentions count >= nb_rows → text confirms multi-ref
    """
    groups: dict[tuple[str, str], list[int]] = {}
    for i, r in enumerate(results):
        label = _norm_label_for_dedup(r.get("item_label", ""))
        if not label:
            continue

        if r.get("unresolved_mode"):
            eff_act = (r.get("best_act") or "").strip()
        elif r.get("current_is_best") is False and r.get("best_act") not in (
            None,
            "",
            "NONE",
        ):
            eff_act = r["best_act"].strip()
        else:
            eff_act = (r.get("matched_act") or "").strip()

        if not eff_act or eff_act == "NONE":
            continue

        groups.setdefault((label, eff_act), []).append(i)

    n_collisions = 0
    for (label, act), indices in groups.items():
        if len(indices) <= 1:
            continue

        # Guard 1: occurrence_count confirms multi-ref
        max_occ = max(int(results[i].get("occurrence_count") or 0) for i in indices)
        if max_occ >= len(indices):
            continue

        # Guard 2: all citations distinct and exploitable
        def _norm_cit(idx: int) -> str:
            r = results[idx]
            cit = (r.get("best_citation") or r.get("citation") or "").strip()
            return _strip_accents_fold(cit)[:120] if len(cit) >= 15 else ""

        cit_keys = [_norm_cit(i) for i in indices]
        non_empty = [c for c in cit_keys if c]
        if len(non_empty) == len(indices) and len(set(non_empty)) == len(indices):
            continue

        # Guard 3: text mentions count confirms multi-ref
        if acts:
            raw_label = results[indices[0]].get("item_label", "")
            act_data = acts.get(act)
            if act_data and raw_label:
                text_mentions = _count_label_mentions_in_act(
                    raw_label, act_data.get("text", "")
                )
                if text_mentions >= len(indices):
                    continue

        def _score(idx: int) -> int:
            r = results[idx]
            if r.get("unresolved_mode"):
                return int(r.get("best_quality") or 0)
            return int(r.get("quality") or 0)

        scored = sorted(indices, key=_score, reverse=True)
        winner_idx = scored[0]

        for loser_idx in scored[1:]:
            r = results[loser_idx]
            winner_r = results[winner_idx]

            old_best = r.get("best_act", "")
            old_bq = r.get("best_quality", 0)

            if r.get("unresolved_mode"):
                r["best_act"] = "DEDUP_COLLISION"
                r["best_quality"] = 1
                r["quality"] = 1
                r["found_mention"] = False
                r["after_quality"] = 1
            else:
                r["unresolved_mode"] = True
                r["matched_act"] = ""
                r["best_act"] = "NONE"
                r["best_quality"] = 1
                r["quality"] = 1
                r["found_mention"] = False
                r["after_quality"] = 1
                r["current_is_best"] = True

            r["best_explanation"] = (
                f'DEDUP: row {winner_r.get("row_index", "?")} (same label "{r.get("item_label", "")}")'
                f" already assigned to {act} with higher score."
                f" Original proposal: {old_best} (quality={old_bq})."
            )
            n_collisions += 1

    if n_collisions:
        print(f"\n{Y}🔄 Post-assessment dedup: {n_collisions} collision(s) flagged{W}")

    return results


def dedup_same_citation_same_mot(
    results: list[dict], acts: dict[str, dict] | None = None
) -> list[dict]:
    """Dédup conservative.

    On ne dédup QUE le cas sûr :
      - même label
      - même acte
      - même citation
      - même mention (mot)
      - ET le texte de l'acte ne contient PAS assez de mentions pour couvrir
        toutes les rows (sinon c'est un multi-ref légitime).
    """
    MIN_CITATION_LEN = 15

    def _eff_act(r: dict) -> str:
        if r.get("unresolved_mode"):
            return (r.get("best_act") or "").strip()
        if r.get("current_is_best") is False and r.get("best_act") not in (
            None,
            "",
            "NONE",
        ):
            return r["best_act"].strip()
        return (r.get("matched_act") or "").strip()

    def _eff_citation(r: dict) -> str:
        return (r.get("best_citation") or r.get("citation") or "").strip()

    def _eff_mot(r: dict) -> str:
        return (r.get("best_mot") or r.get("mot_exact") or "").strip()

    def _norm_mot(s: str) -> str:
        s = _strip_accents_fold(str(s or "").strip())
        s = re.sub(r"\s+", " ", s)
        return s

    def _already_flagged(r: dict) -> bool:
        expl = r.get("best_explanation") or ""
        return "DEDUP" in expl

    def _score(idx: int) -> tuple:
        r = results[idx]
        aq = int(r.get("after_quality") or r.get("quality") or 0)
        return (-aq, idx)

    groups_a: dict[tuple, list[int]] = {}

    for i, r in enumerate(results):
        if _already_flagged(r):
            continue

        act = _eff_act(r)
        if not act or act in ("NONE", "DEDUP_COLLISION"):
            continue

        cit = _eff_citation(r)
        if not cit or len(cit) < MIN_CITATION_LEN:
            continue

        label = _norm_label_for_dedup(r.get("item_label", ""))
        cit_norm = _strip_accents_fold(cit)[:120]
        mot_norm = _norm_mot(_eff_mot(r))

        # Group by (label, act, citation, mot) — if mot differs, it's
        # a different mention in the same act → don't dedup
        groups_a.setdefault((label, act, cit_norm, mot_norm), []).append(i)

    n_a = 0

    for key, indices in groups_a.items():
        if len(indices) <= 1:
            continue

        active = [i for i in indices if not _already_flagged(results[i])]
        if len(active) <= 1:
            continue

        # Text guard-rail: if act text has enough mentions for all rows → skip
        label_key, act_key, _, _ = key
        if acts and act_key:
            act_data = acts.get(act_key)
            raw_label = results[active[0]].get("item_label", "")
            if act_data and raw_label:
                total_on_act = sum(
                    1
                    for r in results
                    if _norm_label_for_dedup(r.get("item_label", "")) == label_key
                    and _eff_act(r) == act_key
                    and _eff_act(r) not in ("NONE", "DEDUP_COLLISION", "")
                    and "DEDUP" not in (r.get("best_explanation") or "")
                )
                text_mentions = _count_label_mentions_in_act(
                    raw_label, act_data.get("text", "")
                )
                if text_mentions >= total_on_act:
                    continue

        scored = sorted(active, key=_score)
        winner_idx = scored[0]
        winner_r = results[winner_idx]

        for loser_idx in scored[1:]:
            r = results[loser_idx]
            old_act = _eff_act(r)
            old_cit = _eff_citation(r)
            old_mot = _eff_mot(r)

            r["unresolved_mode"] = True
            r["matched_act"] = ""
            r["best_act"] = "NONE"
            r["best_quality"] = 1
            r["quality"] = 1
            r["after_quality"] = 1
            r["found_mention"] = False
            r["current_is_best"] = True
            r["citation"] = ""
            r["mot_exact"] = ""
            r["best_citation"] = ""
            r["best_mot"] = ""
            r["quality_explanation"] = ""
            r["evidence_source"] = ""
            r["evidence_note_xmlid"] = ""
            r["best_explanation"] = (
                f"DEDUP_CIT_ACT_MOT: même label + même acte + même citation + même mot que row {int(winner_r.get('row_index', -1)) + 1} "
                f'("{winner_r.get("item_label", "")}"). '
                f"Original: acte={old_act}, mot='{old_mot}', citation='{old_cit[:60]}'"
            )
            n_a += 1

    if n_a:
        print(
            f"\n{Y}🔄 Dedup citation+mot: {n_a} collision(s) sur (label, acte, citation, mot){W}"
        )

    return results


# ============================================================
# FALSE_MULTIREF: flag excess refs where XML has more refs than
# actual entity mentions in the act text
# ============================================================


def flag_false_multirefs(
    results: list[dict],
    acts: dict[str, dict],
    source_csv_path: str,
) -> list[dict]:
    """Post-assessment pass: compare the number of refs (rows) per (label, act)
    against the number of real entity mentions in the act text.

    If refs > mentions → the weakest excess rows are tagged FALSE_MULTIREF.
    This runs on the FULL CSV (not just assessed rows) to get accurate counts,
    then applies the flag to the results list.
    """
    df = pd.read_csv(source_csv_path, sep=";", encoding="utf-8-sig", dtype=str).fillna(
        ""
    )

    result_map: dict[int, dict] = {
        r["row_index"]: r for r in results if "row_index" in r
    }

    def _effective_act(r: dict) -> str:
        ba = (r.get("best_act") or "").strip()
        ma = (r.get("matched_act") or "").strip()
        unresolved = r.get("unresolved_mode", False)
        current_is_best = _safe_bool(r.get("current_is_best"), True)

        if ba in ("FALSE_MULTIREF", "DEDUP_COLLISION", "NONE", ""):
            return ma
        if unresolved or not current_is_best:
            return ba
        return ma

    effective_acts: dict[int, str] = {}
    for idx in df.index:
        effective_acts[idx] = (df.at[idx, "matched_act"] or "").strip()

    for row_idx, r in result_map.items():
        if row_idx in df.index:
            eff = _effective_act(r)
            if eff:
                effective_acts[row_idx] = eff

    label_act_groups: dict[tuple[str, str], list[int]] = {}
    for idx in df.index:
        lbl = (df.at[idx, "item_label"] or "").strip()
        act = effective_acts.get(idx, "")
        if not lbl or not act:
            continue
        norm_lbl = _norm_label_for_dedup(lbl)
        label_act_groups.setdefault((norm_lbl, act), []).append(idx)

    n_flagged = 0

    for (norm_lbl, act_id), idxs in label_act_groups.items():
        if len(idxs) <= 1:
            continue

        raw_label = df.at[idxs[0], "item_label"]
        act_data = acts.get(act_id)
        if not act_data:
            continue

        mentions = _count_label_mentions_in_act(raw_label, act_data.get("text", ""))
        n_refs = len(idxs)

        if mentions >= n_refs:
            continue

        n_to_keep = max(mentions, 1)

        def _row_quality(idx):
            r = result_map.get(idx)
            if r:
                aq = int(
                    r.get("after_quality")
                    or r.get("best_quality")
                    or r.get("quality")
                    or 0
                )
                has_cit = (
                    1
                    if (r.get("best_citation") or r.get("citation") or "").strip()
                    else 0
                )
                return (aq, has_cit)
            aq = 0
            for col in ("after_quality", "qa_after_quality"):
                if col in df.columns:
                    val = df.at[idx, col] or ""
                    if val:
                        aq = int(val)
                        break
            has_cit = (
                1
                if (
                    df.at[idx, "citation_preuve"]
                    if "citation_preuve" in df.columns
                    else ""
                ).strip()
                else 0
            )
            return (aq, has_cit)

        scored = sorted(idxs, key=_row_quality, reverse=True)
        losers = scored[n_to_keep:]

        for loser_idx in losers:
            r = result_map.get(loser_idx)
            if r:
                r["best_act"] = "FALSE_MULTIREF"
                r["best_quality"] = 0
                r["quality"] = 0
                r["after_quality"] = 0
                r["confidence"] = "FALSE_MULTIREF"
                r["found_mention"] = False
                r["current_is_best"] = True
                r["best_explanation"] = (
                    f"FALSE_MULTIREF: {n_refs} refs pour '{raw_label}' dans {act_id}, "
                    f"mais seulement {mentions} mention(s) dans le texte. "
                    f"Ref excédentaire (erreur XML/index)."
                )
            else:
                synthetic = {
                    "row_index": loser_idx,
                    "item_label": raw_label,
                    "matched_act": "",
                    "best_act": "FALSE_MULTIREF",
                    "best_quality": 0,
                    "quality": 0,
                    "after_quality": 0,
                    "confidence": "FALSE_MULTIREF",
                    "found_mention": False,
                    "current_is_best": True,
                    "unresolved_mode": True,
                    "is_multi_ref": True,
                    "best_explanation": (
                        f"FALSE_MULTIREF: {n_refs} refs pour '{raw_label}' dans {act_id}, "
                        f"mais seulement {mentions} mention(s) dans le texte. "
                        f"Ref excédentaire (erreur XML/index)."
                    ),
                }
                results.append(synthetic)
                result_map[loser_idx] = synthetic

            n_flagged += 1
            print(
                f"  {Y}[FALSE_MULTIREF]{W} '{raw_label[:50]}' row {loser_idx}: "
                f"{act_id} ({n_refs} refs, {mentions} mentions)"
            )

    if n_flagged:
        print(f"\n{Y}🏷️  flag_false_multirefs: {n_flagged} row(s) → FALSE_MULTIREF{W}\n")
    else:
        print(f"  {G}Aucune FALSE_MULTIREF détectée.{W}")

    return results


# ============================================================
# Global search: full-XML tournament scan for UNRESOLVED rows
# ============================================================

GLOBAL_SEARCH_PER_ACT_BUDGET = (
    1500  # chars per act in global scan (more context = better matches)
)
GLOBAL_SEARCH_BATCH_SIZE = (
    15  # acts per Gemini call (smaller batches = more detail per act)
)
GLOBAL_SEARCH_MIN_QUALITY = 4  # minimum quality to keep as suggestion


def _global_search_one(
    item_label: str,
    acts: dict[str, dict],
    candidate_ids: list[str] | None = None,
    skip_first_if_not_candidate: bool = False,
) -> dict:
    """Scan every act in the XML to find the best match for item_label.

    Two-pass tournament keeping top-3 per batch to avoid elimination bias:
      1. Send acts in parallel batches of GLOBAL_SEARCH_BATCH_SIZE.
         Each batch returns its top 3 candidates with quality scores.
      2. All finalists (up to 3 × n_batches) face off in a final call.
         The final call returns the single global best.

    Returns a dict with keys: best_act, best_quality, best_mot, best_citation, best_explanation.
    """
    all_ids = sorted(acts.keys())
    if not all_ids:
        return {"best_act": "NONE", "best_quality": 0}

    # Pour Maintenon uniquement : skip le premier acte s'il n'est pas candidat.
    # NDMA-AB_0001 est un acte introductif très dense (généalogie + liste de témoins)
    # qui aspirerait tous les labels dans le tournoi global.
    if (
        skip_first_if_not_candidate
        and all_ids
        and all_ids[0] not in (candidate_ids or [])
    ):
        all_ids = all_ids[1:]

    def _run_batch(batch_ids: list[str]) -> list[dict]:
        """Returns up to 3 candidates: [{"act", "quality", "mot", "citation"}, ...]"""
        candidate_acts = []
        for aid in batch_ids:
            ad = acts.get(aid)
            if ad:
                ctx = extract_focused_context(
                    ad["text"], item_label, max_chars=GLOBAL_SEARCH_PER_ACT_BUDGET
                )
                candidate_acts.append((aid, ctx))
        if not candidate_acts:
            return []
        prompt = prompt_global_batch(item_label, candidate_acts)
        resp = call_llm_json(None, prompt)
        if resp and isinstance(resp, dict):
            top = resp.get("top", [])
            if isinstance(top, list):
                # Validate and keep only entries with quality >= 2
                valid = [
                    e
                    for e in top
                    if isinstance(e, dict)
                    and (e.get("act") or "").strip() not in ("", "NONE")
                    and int(e.get("quality") or 0) >= 2
                ]
                return valid[:3]
        return []

    # Pass 1 — parallel batches
    batches = [
        all_ids[i : i + GLOBAL_SEARCH_BATCH_SIZE]
        for i in range(0, len(all_ids), GLOBAL_SEARCH_BATCH_SIZE)
    ]
    all_batch_results: list[list[dict]] = [None] * len(batches)  # type: ignore[list-item]
    batch_lock = threading.Lock()
    n_parallel = max(1, len(_gemini_clients))
    semaphore = threading.BoundedSemaphore(n_parallel)

    def _throttled_worker(bi: int, batch: list[str]):
        result = _run_batch(batch)
        with batch_lock:
            all_batch_results[bi] = result

    threads = []
    for bi, batch in enumerate(batches):
        t = threading.Thread(target=_throttled_worker, args=(bi, batch), daemon=True)
        threads.append(t)
        t.start()
    for t in threads:
        t.join()

    # Collect all finalists (top 3 per batch), deduplicated, sorted by quality desc
    seen_acts: set[str] = set()
    finalists: list[dict] = []
    for batch_top in all_batch_results:
        if not batch_top:
            continue
        for entry in batch_top:
            act_id = (entry.get("act") or "").strip()
            if act_id and act_id not in seen_acts:
                seen_acts.add(act_id)
                finalists.append(entry)

    if not finalists:
        return []

    # Sort by quality desc so the final call sees the strongest candidates first
    finalists.sort(key=lambda e: int(e.get("quality") or 0), reverse=True)

    # If only one finalist, return it directly as a list
    if len(finalists) == 1:
        e = finalists[0]
        return [
            {
                "act": e.get("act", "NONE"),
                "quality": int(e.get("quality") or 0),
                "mot": e.get("mot", ""),
                "citation": e.get("citation", ""),
                "explanation": "Global search finalist (single candidate)",
            }
        ]

    # Pass 2 — final face-off using the full unresolved prompt for richer output
    finalist_ids = [e["act"] for e in finalists]
    finalist_acts = []
    for aid in finalist_ids:
        ad = acts.get(aid)
        if ad:
            finalist_acts.append((aid, ad["text"]))

    if not finalist_acts:
        return []

    prompt = prompt_assess_unresolved(item_label, finalist_acts, sibling_acts=None)
    resp = call_llm_json(None, prompt)
    if resp and isinstance(resp, dict):
        # Build ranked list: winner first, then remaining finalists sorted by batch quality
        best_act = (resp.get("best_act") or "").strip()
        winner_entry = {
            "act": best_act,
            "quality": int(resp.get("best_quality") or 0),
            "mot": resp.get("best_mot", ""),
            "citation": resp.get("best_citation", ""),
            "explanation": resp.get("best_explanation", ""),
        }
        # Remaining finalists from batch (excluding the winner), already sorted by quality desc
        rest = [
            {
                "act": e.get("act", ""),
                "quality": int(e.get("quality") or 0),
                "mot": e.get("mot", ""),
                "citation": e.get("citation", ""),
                "explanation": "Global search batch finalist",
            }
            for e in finalists
            if e.get("act") != best_act
            and (e.get("act") or "").strip() not in ("", "NONE")
        ]
        ranked = [winner_entry] + rest if (best_act and best_act != "NONE") else rest
        return ranked

    # Fallback: return finalists ranked by batch quality
    return [
        {
            "act": e.get("act", ""),
            "quality": int(e.get("quality") or 0),
            "mot": e.get("mot", ""),
            "citation": e.get("citation", ""),
            "explanation": "Global search — final LLM call failed, batch fallback",
        }
        for e in finalists
        if (e.get("act") or "").strip() not in ("", "NONE")
    ]


def _global_label_overlap_bonus(item_label: str, cand: dict) -> tuple[int, str]:
    """Heuristic: bonus when citation/mot clearly identifies the label entity.

    Anti-faux-positifs :
    - Tokens courts (<5 chars) = prénoms courants (adam, jean...) : faible signal.
    - Bonus plein uniquement si ≥2 tokens forts (len≥5) ou 1 token très long (len≥7).
    - 1 token fort seul → bonus modéré.
    - Tokens courts seuls → bonus minimal.
    """
    cit = str(cand.get("citation") or "").strip()
    mot = str(cand.get("mot") or "").strip()
    text = f"{cit} {mot}".strip()
    if not text:
        return (0, "no_text")

    tokens = []
    for kw in _parse_label_keywords(item_label):
        kwf = _strip_accents_fold(kw)
        if len(kwf) >= 4:
            tokens.append(kwf)
    tokens = list(dict.fromkeys(tokens))[:8]
    if not tokens:
        return (0, "no_label_tokens")

    tf = _strip_accents_fold(text)
    hits = [t for t in tokens if t in tf]
    if not hits:
        return (0, "no_overlap")

    strong_hits = [t for t in hits if len(t) >= 5]
    long_hits = [t for t in hits if len(t) >= 7]

    if _citation_is_exploitable(cit):
        if len(strong_hits) >= 2 or long_hits:
            bonus = 100 + min(20, 10 * max(0, len(strong_hits) - 1))
            return (bonus, f"citation_overlap={','.join(hits[:3])}")
        if strong_hits:
            return (50, f"citation_overlap_weak={strong_hits[0]}")
        return (20, f"citation_overlap_short={hits[0]}")

    if mot and hits:
        if strong_hits:
            return (
                35 + min(10, 5 * max(0, len(strong_hits) - 1)),
                f"mot_overlap={','.join(strong_hits[:3])}",
            )
        return (15, f"mot_overlap_short={hits[0]}")

    return (0, "no_overlap")


def _global_quality_bonus(q: int) -> int:
    if q >= 5:
        return 20
    if q >= 4:
        return 10
    if q >= 3:
        return 5
    return 0


def _global_assignment_score(
    row: dict, cand: dict, acts: dict[str, dict], min_cit_len: int = 15
) -> tuple[int, list[str]]:
    act_id = (cand.get("act") or "").strip()
    q = int(cand.get("quality") or 0)
    cit = str(cand.get("citation") or "").strip()

    act = acts.get(act_id)
    if not act or not _citation_is_exploitable(cit, min_len=max(25, min_cit_len)):
        return (0, ["rejected: no_exploitable_citation"])
    page_proof = _proof_on_page(row, act, cit)
    if page_proof is False:
        return (0, ["rejected: citation_outside_reference_page"])
    if page_proof is None and _page_for_row(row) and act_id not in row.get("candidates", "").split():
        return (0, ["rejected: reference_page_unverified"])

    anchor_ok, anchor_reason = _evidence_anchor_status(
        row.get("item_label", ""), cand.get("mot", ""), cit
    )
    if not anchor_ok:
        return (0, [f"rejected: anchor_guard {anchor_reason}"])

    reasons: list[str] = []
    score = 0

    overlap_bonus, overlap_reason = _global_label_overlap_bonus(
        row.get("item_label", ""), cand
    )
    if overlap_bonus:
        score += overlap_bonus
        reasons.append(f"+{overlap_bonus} {overlap_reason}")

    q_bonus = _global_quality_bonus(q)
    if q_bonus:
        score += q_bonus
        reasons.append(f"+{q_bonus} quality={q}")

    return score, reasons


def _assign_group_optimally(
    rows: list[dict],
    distinct_matches: list[dict],
    acts: dict[str, dict],
    min_cit_len: int = 15,
) -> tuple[list[tuple[dict, dict | None, int, list[str]]], str]:
    """Maximise the total row↔candidate score on the whole label group.
    Returns assignments as [(row, cand_or_none, score, reasons), ...].
    """
    if not rows:
        return [], "empty"
    if not distinct_matches:
        return [(r, None, 0, ["no_candidate"]) for r in rows], "no_candidates"

    rows_ordered = sorted(rows, key=lambda r: int(r.get("row_index") or 0))
    m = len(distinct_matches)
    n = len(rows_ordered)

    score_matrix = []
    reason_matrix = []
    for r in rows_ordered:
        srow = []
        rrow = []
        for cand in distinct_matches:
            s, reasons = _global_assignment_score(
                r, cand, acts, min_cit_len=min_cit_len
            )
            srow.append(s)
            rrow.append(reasons)
        score_matrix.append(srow)
        reason_matrix.append(rrow)

    solver = "dp"
    assignments: list[tuple[dict, dict | None, int, list[str]]] = []

    try:
        import numpy as np  # type: ignore
        from scipy.optimize import linear_sum_assignment  # type: ignore

        # add dummy NONE columns so rows can stay unassigned with score 0
        cols = max(m, n)
        mat = np.zeros((n, cols), dtype=float)
        for i in range(n):
            for j in range(m):
                mat[i, j] = score_matrix[i][j]
        row_ind, col_ind = linear_sum_assignment(-mat)  # maximise
        chosen_cols = {ri: ci for ri, ci in zip(row_ind.tolist(), col_ind.tolist())}
        for i, r in enumerate(rows_ordered):
            ci = chosen_cols.get(i, cols - 1)
            if ci < m and score_matrix[i][ci] > 0:
                assignments.append(
                    (
                        r,
                        distinct_matches[ci],
                        int(score_matrix[i][ci]),
                        reason_matrix[i][ci],
                    )
                )
            else:
                assignments.append((r, None, 0, ["best_score<=0"]))
        solver = "hungarian"
    except Exception:
        # Exact DP on a capped candidate pool if scipy is unavailable.
        # Keep the globally strongest candidates plus those best for each row.
        top_idx = sorted(
            range(m),
            key=lambda j: int(distinct_matches[j].get("quality") or 0),
            reverse=True,
        )
        keep = set(top_idx[: min(m, max(8, 2 * n + 4, 12))])
        for i in range(n):
            best_for_row = sorted(
                range(m), key=lambda j: score_matrix[i][j], reverse=True
            )[:6]
            keep.update(best_for_row)
        cand_idx = sorted(keep)
        capped = [distinct_matches[j] for j in cand_idx]
        s2 = [[score_matrix[i][j] for j in cand_idx] for i in range(n)]
        r2 = [[reason_matrix[i][j] for j in cand_idx] for i in range(n)]
        m2 = len(capped)

        from functools import lru_cache

        @lru_cache(maxsize=None)
        def dp(i: int, used_mask: int):
            if i >= n:
                return (0, ())
            best_total = 0
            best_choice = (-1,)
            # option NONE
            nxt_total, nxt_path = dp(i + 1, used_mask)
            best_total = nxt_total
            best_choice = (-1,) + nxt_path
            for j in range(m2):
                if used_mask & (1 << j):
                    continue
                s = s2[i][j]
                if s <= 0:
                    continue
                nxt_total, nxt_path = dp(i + 1, used_mask | (1 << j))
                total = s + nxt_total
                if total > best_total:
                    best_total = total
                    best_choice = (j,) + nxt_path
            return best_total, best_choice

        _, path = dp(0, 0)
        for i, r in enumerate(rows_ordered):
            j = path[i] if i < len(path) else -1
            if j is not None and j >= 0 and s2[i][j] > 0:
                assignments.append((r, capped[j], int(s2[i][j]), r2[i][j]))
            else:
                assignments.append((r, None, 0, ["best_score<=0"]))

    return assignments, solver


def run_global_search(
    results: list[dict],
    acts: dict[str, dict],
    source_csv_path: str,
    min_quality: int = GLOBAL_SEARCH_MIN_QUALITY,
    xml_path: str = "",
):
    """Pour chaque label UNRESOLVED-NONE, lance un tournoi global puis fait une
    vraie assignation optimale sur tout le groupe de rows du label.

    Nouvelle logique:
      1. tournoi global → ranked list de candidats distincts
      2. pour chaque row × candidat, calcul d'un score:
         +100 si la citation recoupe clairement le label
         +20 / +10 / +5 selon la quality globale
         -25 si aucune citation
      3. recherche de l'affectation maximisant le score total du groupe
      4. si le match global obtenu est meilleur, on le réinjecte directement via
         best_act / best_quality / best_citation / best_explanation pour le merge final
         (au lieu d'écrire seulement global_suggestion*)
    """
    unresolved_none = [
        r
        for r in results
        if r.get("unresolved_mode")
        and (r.get("best_act") or "NONE") in ("NONE", "", "DEDUP_COLLISION")
    ]

    if not unresolved_none:
        print(f"{Y}⚹️  Global search: no UNRESOLVED-NONE rows to scan.{W}")
        return

    print(
        f"\n{B}🌐 Global search: scanning full XML for {len(unresolved_none)} UNRESOLVED-NONE rows...{W}"
    )

    label_groups: dict[str, list[dict]] = {}
    for r in unresolved_none:
        lbl = _norm_label_for_dedup(r.get("item_label", ""))
        label_groups.setdefault(lbl, []).append(r)

    MIN_CIT_LEN = 15
    df_existing = pd.read_csv(
        source_csv_path, sep=";", encoding="utf-8-sig", dtype=str
    ).fillna("")
    citation_index: dict[tuple[str, str], int] = {}
    act_index: dict[tuple[str, str], int] = {}
    if "item_label" in df_existing.columns:
        for row_i, row in df_existing.iterrows():
            lbl = (row.get("item_label") or "").strip()
            lbl_norm = _norm_label_for_dedup(lbl)
            act = (row.get("matched_act") or "").strip()
            cit = (row.get("citation_preuve") or "").strip()
            if act and lbl:
                act_index.setdefault((lbl_norm, act), row_i)
            if cit and lbl and len(cit) >= MIN_CIT_LEN:
                citation_index.setdefault(
                    (lbl_norm, _strip_accents_fold(cit)[:120]), row_i
                )

    n_suggested = 0
    processed = 0

    for norm_label, rows in label_groups.items():
        item_label = rows[0].get("item_label", "")
        n_rows = len(rows)
        processed += n_rows

        print(
            f"  [{processed}/{len(unresolved_none)}] {item_label}"
            + (f" ({n_rows} rows)" if n_rows > 1 else "")
            + " ...",
            end=" ",
            flush=True,
        )

        group_candidate_ids = []
        for _r in rows:
            for _c in str(_r.get("candidates") or "").split():
                if _c and _c not in group_candidate_ids:
                    group_candidate_ids.append(_c)
        gs_ranked = _global_search_one(
            item_label,
            acts,
            candidate_ids=group_candidate_ids,
            skip_first_if_not_candidate="maintenon" in xml_path.lower(),
        )
        for r in rows:
            r["_gs_ranked"] = gs_ranked

        if not gs_ranked:
            for r in rows:
                r["global_suggestion"] = ""
                r["global_suggestion_quality"] = 0
                r["global_suggestion_mot"] = ""
                r["global_suggestion_citation"] = ""
                r["global_suggestion_explanation"] = (
                    "Global search: no candidates found"
                )
            print(f"{R}NONE{W}")
            continue

        distinct_matches: list[dict] = []
        seen_keys: set[tuple[str, str]] = set()
        for cand in gs_ranked:
            ca = (cand.get("act") or "").strip()
            cc = (cand.get("citation") or "").strip()
            cc_norm = _strip_accents_fold(cc)[:120] if len(cc) >= MIN_CIT_LEN else ""
            if not ca or ca == "NONE":
                continue
            if int(cand.get("quality") or 0) < min_quality:
                continue
            key = (ca, cc_norm)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            distinct_matches.append(cand)

        # Filtrer les candidats déjà bloqués cross-run (même label+citation sur autre row)
        filtered_matches: list[dict] = []
        for cand in distinct_matches:
            ca = (cand.get("act") or "").strip()
            cc = (cand.get("citation") or "").strip()
            cc_norm = _strip_accents_fold(cc)[:120]
            blocked = False
            if cc and len(cc) >= MIN_CIT_LEN:
                existing = citation_index.get((norm_label, cc_norm))
                if existing is not None and existing not in {
                    int(r.get("row_index") or -1) for r in rows
                }:
                    blocked = True
            if not blocked:
                filtered_matches.append(cand)
        distinct_matches = filtered_matches

        assignments, solver_name = _assign_group_optimally(
            rows, distinct_matches, acts, min_cit_len=MIN_CIT_LEN
        )
        assigned_log: list[str] = []

        for r, cand, score, reasons in assignments:
            row_idx = r.get("row_index")
            if cand is None:
                r["global_suggestion"] = ""
                r["global_suggestion_quality"] = 0
                r["global_suggestion_mot"] = ""
                r["global_suggestion_citation"] = ""
                r["global_suggestion_explanation"] = (
                    "Global search optimal assignment: no positive-score candidate"
                )
                assigned_log.append(f"row{row_idx}=NONE")
                continue

            ca = (cand.get("act") or "").strip()
            cc = (cand.get("citation") or "").strip()
            bq = int(cand.get("quality") or 0)
            cmot = cand.get("mot", "")
            expl = cand.get("explanation", "")
            reason_str = "; ".join(reasons)

            # Trace conservée pour debug, mais la vraie réinjection se fait via best_*.
            r["global_suggestion"] = ca
            r["global_suggestion_quality"] = bq
            r["global_suggestion_mot"] = cmot
            r["global_suggestion_citation"] = cc
            r["global_suggestion_explanation"] = (
                f"{expl} [optimal score={score}; {reason_str}]"
            )

            # Mettre à jour le résultat pour que merge_results_into_source_csv écrive directement matched_act/...
            current_q = int(r.get("best_quality") or r.get("quality") or 0)
            MIN_ASSIGNMENT_SCORE = 30
            if bq > current_q and score >= MIN_ASSIGNMENT_SCORE:
                r["best_act"] = ca
                r["best_quality"] = bq
                r["best_mot"] = cmot
                r["best_citation"] = cc
                r["best_explanation"] = (
                    f"Global optimal assignment: {expl} [score={score}; {reason_str}]"
                )
                r["found_mention"] = True
                r["after_quality"] = bq
                r["current_is_best"] = False
                r["global_assignment_used"] = True
                r["quality"] = max(int(r.get("quality") or 0), 1)
                n_suggested += 1
                assigned_log.append(f"row{row_idx}={ca}(q={bq},score={score})")
            else:
                assigned_log.append(f"row{row_idx}=KEEP(q={current_q})")

        if n_rows == 1:
            r = assignments[0][0]
            gs = r.get("best_act", "") or r.get("global_suggestion", "")
            bq = int(r.get("best_quality") or r.get("global_suggestion_quality") or 0)
            q_color = G if bq >= 4 else (Y if bq >= 3 else R)
            if gs and gs not in ("", "NONE", "DEDUP_COLLISION"):
                print(f"{G}→ {gs}{W} quality={q_color}{bq}/5{W} [{solver_name}]")
            else:
                print(f"{R}NONE{W} [{solver_name}]")
        else:
            ok_n = len(
                [x for x in assigned_log if "=NONE" not in x and "KEEP" not in x]
            )
            print(
                f"{G}{ok_n}/{n_rows} assigned{W} [{solver_name}] | "
                + ", ".join(assigned_log)
            )

    print(f"\n{G}✅ Global search done — {n_suggested} optimal assignment(s) found{W}")


# ============================================================
# Report generation
# ============================================================


def generate_report(
    results: list[dict],
    csv_path: str,
    xml_path: str,
    n: int,
    total: int,
    xml_extra: list[str] | None = None,
) -> str:
    lines: list[str] = []
    lines.append("=" * 80)
    lines.append("  LLM-BASED QUALITY ASSESSMENT REPORT")
    lines.append("=" * 80)
    lines.append(f"  CSV:  {csv_path}")
    lines.append(f"  XML:  {xml_path}")
    if xml_extra:
        for xp in xml_extra:
            lines.append(f"  XML+: {xp}")
    lines.append(
        f"  Rows assessed: {len(results)} / {n} {'(all)' if n == total else 'requested'}"
    )
    lines.append(
        f"  LLM backend:  {LLM_BACKEND} ({GEMINI_MODEL if LLM_BACKEND == 'gemini' else VLLM_MODEL})"
    )
    lines.append("=" * 80)
    lines.append("")

    lines.append("─" * 80)
    lines.append("  DETAILED RESULTS")
    lines.append("─" * 80)

    for r in results:
        q = r.get("quality") or 0
        label = r.get("item_label", "?")
        matched = r.get("matched_act", "") or "(none)"
        method = r.get("match_method", "?")
        conf = r.get("confidence", "")

        lines.append("")
        lines.append(
            f'  ▸ [{r["row_index"] + 1}] "{label}"'
            + (f"   [confidence={conf}]" if conf else "")
        )
        lines.append(f"    Matched act:    {matched}  (method: {method})")
        lines.append(f"    Candidates:     {r.get('candidates', '')}")
        if r.get("unresolved_mode"):
            lines.append("    Mode:           UNRESOLVED → choose best_act")
        if r.get("is_multi_ref"):
            lines.append(
                f"    Multi-ref:      YES — siblings: {r.get('sibling_acts', '')}"
            )
        if r.get("retry_performed"):
            lines.append(
                f"    Retry:          YES — initial NONE → retried ±{r.get('retry_window', '?')}"
                f" ({r.get('retry_n_acts', '?')} acts)"
            )
        lines.append(
            f"    Quality:        {q}/5  {'✓ found' if int(q) >= 3 and r.get('found_mention') else '✗ not found'}"
        )

        try:
            aq = int(r.get("after_quality") or 0)
        except Exception:
            aq = 0
        if aq and aq != int(q):
            lines.append(f"    After (projected): {aq}/5")

        if r.get("mot_exact"):
            lines.append(f"    Mot exact:      {r['mot_exact']}")
        if r.get("citation"):
            lines.append(f"    Citation:       {r['citation']}")
        if r.get("quality_explanation"):
            lines.append(f"    Explanation:    {r['quality_explanation']}")

        best_act = r.get("best_act", "")
        sibling_covered = r.get("sibling_covered", False)

        if r.get("page_review_required"):
            lines.append(f"    ⚠ VÉRIFICATION DE PAGE: {best_act} (citation à vérifier sur la page du renvoi)")
            if r.get("best_citation"):
                lines.append(f"      Citation:    {r['best_citation']}")
        elif r.get("unresolved_mode"):
            if best_act in ("FALSE_MULTIREF", "DEDUP_COLLISION"):
                lines.append(f"    ⚠ MULTI-RENVOI: {best_act}")
                if r.get("best_explanation"):
                    lines.append(f"      Why:         {r['best_explanation']}")
            elif best_act and best_act != "NONE":
                lines.append(
                    f"    ✅ PROPOSED ACT: {best_act}  (best_quality={r.get('best_quality')})"
                )
                if r.get("best_mot"):
                    lines.append(f"      Mot:         {r.get('best_mot')}")
                if r.get("best_citation"):
                    lines.append(f"      Citation:    {r.get('best_citation')}")
                if r.get("best_explanation"):
                    lines.append(f"      Why:         {r.get('best_explanation')}")
            else:
                lines.append("    ⚠ NO MATCH FOUND in any candidate act")
                if r.get("best_explanation"):
                    lines.append(f"      Why:         {r.get('best_explanation')}")
        else:
            is_best = r.get("current_is_best", True)
            if sibling_covered:
                lines.append(
                    f"    ✓ Confirmed (sibling-covered): LLM suggested {best_act} but already assigned elsewhere"
                )
                if r.get("best_explanation"):
                    lines.append(f"      Detail:      {r['best_explanation']}")
            elif (
                not is_best and best_act and best_act != matched and best_act != "NONE"
            ):
                lines.append(f"    ⚠ BETTER MATCH: {best_act}")
                if r.get("best_mot"):
                    lines.append(f"      Mot:         {r['best_mot']}")
                if r.get("best_citation"):
                    lines.append(f"      Citation:    {r['best_citation']}")
                if r.get("best_explanation"):
                    lines.append(f"      Why:         {r['best_explanation']}")
            elif best_act == "NONE":
                lines.append("    ⚠ NO MATCH FOUND in any candidate act")
                if r.get("best_explanation"):
                    lines.append(f"      Why:         {r['best_explanation']}")
            elif int(q) >= 3:
                lines.append("    ✓ Current assignment confirmed as best")
                if r.get("best_explanation"):
                    lines.append(f"      Why:         {r['best_explanation']}")

        if r.get("error"):
            lines.append(f"    ⚠ ERROR: {r['error']}")

    lines.append("")
    lines.append("=" * 80)
    lines.append("  SUMMARY")
    lines.append("=" * 80)

    valid = [
        r
        for r in results
        if r.get("quality") is not None and int(r.get("quality") or 0) > 0
    ]
    if valid:
        qualities = [int(r["quality"]) for r in valid]
        avg_q = sum(qualities) / len(qualities)

        perfect = sum(1 for q in qualities if q >= 5)
        good = sum(1 for q in qualities if q >= 4)
        acceptable = sum(1 for q in qualities if q >= 3)
        doubtful = sum(1 for q in qualities if q == 2)
        wrong = sum(1 for q in qualities if q <= 1)

        lines.append(f"  Total assessed:        {len(valid)}")
        lines.append(f"  Average quality:       {avg_q:.2f} / 5")
        lines.append(
            f"  Perfect (5/5):         {perfect:3d}  ({100 * perfect / len(valid):.1f}%)"
        )
        lines.append(
            f"  Good (4/5):            {good - perfect:3d}  ({100 * (good - perfect) / len(valid):.1f}%)"
        )
        lines.append(
            f"  Acceptable (3/5):      {acceptable - good:3d}  ({100 * (acceptable - good) / len(valid):.1f}%)"
        )
        lines.append(
            f"  Doubtful (2/5):        {doubtful:3d}  ({100 * doubtful / len(valid):.1f}%)"
        )
        lines.append(
            f"  Wrong (1/5):           {wrong:3d}  ({100 * wrong / len(valid):.1f}%)"
        )
        lines.append("")

        # ── Récap par score (quality actuelle) ──
        lines.append("  RÉPARTITION PAR SCORE (match actuel):")
        for score in [5, 4, 3, 2, 1]:
            n_score = sum(1 for q in qualities if q == score)
            bar = "█" * int(20 * n_score / len(valid)) if n_score else ""
            lines.append(
                f"    {score}/5 : {n_score:4d}  ({100 * n_score / len(valid):5.1f}%)  {bar}"
            )
        lines.append("")

        # ── Récap after_quality (après amélioration potentielle) ──
        after_qs = [
            int(r.get("after_quality") or 0)
            for r in valid
            if int(r.get("after_quality") or 0) > 0
        ]
        if after_qs:
            lines.append("  RÉPARTITION PAR SCORE (après best_act proposé):")
            for score in [5, 4, 3, 2, 1]:
                n_score = sum(1 for q in after_qs if q == score)
                bar = "█" * int(20 * n_score / len(after_qs)) if n_score else ""
                lines.append(
                    f"    {score}/5 : {n_score:4d}  ({100 * n_score / len(after_qs):5.1f}%)  {bar}"
                )
            lines.append("")

        unresolved_rows = sum(1 for r in valid if r.get("unresolved_mode", False))
        proposed = sum(
            1
            for r in valid
            if r.get("unresolved_mode", False)
            and not r.get("page_review_required")
            and r.get("best_act") not in ("", None, "NONE", "FALSE_MULTIREF", "DEDUP_COLLISION")
        )
        none = sum(
            1
            for r in valid
            if r.get("unresolved_mode", False) and r.get("best_act") in ("", None, "NONE")
        )
        if unresolved_rows:
            lines.append(f"  UNRESOLVED rows:       {unresolved_rows}")
            lines.append(f"    ↳ proposed best_act: {proposed}")
            lines.append(f"    ↳ still NONE:        {none}")
            lines.append(f"    ↳ page ou multi-renvoi à vérifier: {unresolved_rows - proposed - none}")

        confirmed_direct = sum(
            1
            for r in valid
            if (not r.get("unresolved_mode", False))
            and r.get("current_is_best", True)
            and int(r["quality"]) >= 3
            and not r.get("sibling_covered", False)
        )
        sibling_cov = sum(1 for r in valid if r.get("sibling_covered", False))
        confirmed = confirmed_direct + sibling_cov
        better_found = sum(
            1
            for r in valid
            if (not r.get("unresolved_mode", False))
            and (not r.get("current_is_best", True))
            and not r.get("page_review_required")
            and r.get("best_act", "") not in ("", "NONE", r.get("matched_act"))
        )
        no_match_normal = sum(
            1
            for r in valid
            if (not r.get("unresolved_mode", False)) and r.get("best_act") == "NONE"
        )
        multi_ref = sum(1 for r in valid if r.get("is_multi_ref", False))

        lines.append(
            f"  Assignment confirmed:  {confirmed:3d}  ({100 * confirmed / len(valid):.1f}%)"
        )
        if sibling_cov:
            lines.append(f"    ↳ of which sibling-covered: {sibling_cov:3d}")
        lines.append(
            f"  Better match found:    {better_found:3d}  ({100 * better_found / len(valid):.1f}%)"
        )
        lines.append(
            f"  No match anywhere:     {no_match_normal:3d}  ({100 * no_match_normal / len(valid):.1f}%)"
        )
        lines.append(
            f"  Multi-ref entries:     {multi_ref:3d}  ({100 * multi_ref / len(valid):.1f}%)"
        )

        dedup_collisions = sum(
            1 for r in valid if "DEDUP" in (r.get("best_explanation") or "")
        )
        if dedup_collisions:
            lines.append(
                f"  Dedup collisions:      {dedup_collisions:3d}  ({100 * dedup_collisions / len(valid):.1f}%)"
            )

        global_assigned = sum(
            1 for r in valid if r.get("global_assignment_used", False)
        )
        if global_assigned:
            lines.append(
                f"  Global search assigned: {global_assigned:3d}  (tagged RESOLVED_GLOBAL — à valider manuellement)"
            )
    else:
        lines.append("  No valid results to summarize.")

    errors = sum(1 for r in results if r.get("error"))
    if errors:
        lines.append(f"\n  Errors: {errors}")

    lines.append("")
    lines.append("=" * 80)
    return "\n".join(lines)


# ============================================================
# CSV output of detailed results
# ============================================================


def write_results_csv(results: list[dict], out_path: str):
    """Legacy standalone CSV output (kept for --out-csv override)."""
    if not results:
        return
    fieldnames = [
        "row_index",
        "confidence",
        "item_label",
        "matched_act",
        "candidates",
        "match_method",
        "unresolved_mode",
        "is_multi_ref",
        "sibling_acts",
        "sibling_covered",
        "quality",
        "found_mention",
        "occurrence_count",
        "mot_exact",
        "citation",
        "quality_explanation",
        "best_act",
        "current_is_best",
        "best_mot",
        "best_citation",
        "best_explanation",
        "best_quality",
        "after_quality",
        "retry_performed",
        "initial_quality",
        "initial_best_act",
        "retry_window",
        "retry_n_acts",
        "global_assignment_used",
        "error",
    ]
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=fieldnames, delimiter=";", quoting=csv.QUOTE_MINIMAL
        )
        writer.writeheader()
        for r in results:
            writer.writerow({k: r.get(k, "") for k in fieldnames})
    print(f"{G}✅ Results CSV (standalone): {out_path}{W}")


# Colonnes d'assessment à injecter dans le CSV source (préfixe qa_)
QA_COLS = [
    "qa_quality",
    "qa_found_mention",
    "qa_mot_exact",
    "qa_citation",
    "qa_explanation",
    "qa_best_act",
    "qa_current_is_best",
    "qa_best_mot",
    "qa_best_citation",
    "qa_best_explanation",
    "qa_best_quality",
    "qa_after_quality",
    "qa_unresolved_mode",
    "qa_is_multi_ref",
    "qa_sibling_covered",
    "qa_retry_performed",
    "qa_error",
]


# ============================================================
# Redistribute distinct citations across sibling rows
# ============================================================


def _effective_act_for_result(r: dict) -> str:
    """Return the effective act that should supply proof text for a result."""
    if r.get("unresolved_mode"):
        act = (r.get("best_act") or "").strip()
    else:
        act = (r.get("best_act") or r.get("matched_act") or "").strip()
        if act == "NONE":
            act = (r.get("matched_act") or "").strip()
    if not act or act in ("NONE", "DEDUP_COLLISION"):
        act = (r.get("matched_act") or "").strip()
    if not act or act in ("NONE", "DEDUP_COLLISION"):
        return ""
    return act


def collect_all_distinct_evidence(
    item_label: str, act_text: str, max_items: int = 12
) -> tuple[list[str], list[str]]:
    """Collect all distinct textual occurrences for a label in one act."""
    patterns = _label_forms_for_secondary_evidence(item_label)
    hits = _sentence_windows_for_patterns(act_text, patterns, window=220)
    mots: list[str] = []
    cits: list[str] = []
    seen_cits: set[str] = set()
    for mot, cit, _pos in hits:
        # Ne pas utiliser une occurrence dont le "mot" est seulement un mot faible.
        if _is_trivial_mot(mot):
            continue
        cit_norm = _normalize_for_match(cit)
        if not cit_norm or cit_norm in seen_cits:
            continue
        seen_cits.add(cit_norm)
        mots.append(mot)
        cits.append(cit)
        if len(cits) >= max_items:
            break
    return mots, cits


_ACT_ID_FOR_MULTI_OCC_RE = re.compile(
    r"\b[A-Za-z0-9][A-Za-z0-9_.-]*_\d+[A-Za-z0-9_.-]*\b"
)


def _infer_original_act_for_multi_occ(row, acts: dict[str, dict]) -> str:
    """Recover the act cleared by an older DUPE_RESOLVE cleanup when possible."""
    orig_act = str(row.get("original_matched_act") or "").strip()
    if orig_act in acts:
        return orig_act

    reason = str(row.get("gemini_reason_match") or "")
    for act_id in _ACT_ID_FOR_MULTI_OCC_RE.findall(reason):
        if act_id in acts:
            return act_id

    candidates = str(row.get("candidates") or "")
    candidate_ids = [
        act_id for act_id in _ACT_ID_FOR_MULTI_OCC_RE.findall(candidates) if act_id in acts
    ]
    if len(candidate_ids) == 1:
        return candidate_ids[0]
    return ""



def preflag_multi_occ_citations_in_csv(csv_path: str, acts: dict[str, dict]) -> int:
    """Scan the whole source CSV for obvious multi-occurrence bugs.

    This is a cheap pre-pass: it never calls the LLM. It marks rows so a later
    focused assess run can handle only the affected refs.
    """
    if not os.path.exists(csv_path):
        return 0

    df = pd.read_csv(
        csv_path, sep=";", encoding="utf-8-sig", dtype=str, engine="python"
    ).fillna("")
    required = {"item_label", "matched_act"}
    if not required.issubset(df.columns):
        return 0
    for col in (
        "citation_preuve",
        "gemini_mot",
        "confidence",
        "match_method",
        "gemini_reason_match",
    ):
        if col not in df.columns:
            df[col] = ""
    if "original_matched_act" not in df.columns:
        df["original_matched_act"] = df["matched_act"]
    else:
        blank_orig = df["original_matched_act"].str.strip() == ""
        has_current = df["matched_act"].str.strip() != ""
        df.loc[blank_orig & has_current, "original_matched_act"] = df.loc[
            blank_orig & has_current, "matched_act"
        ]

    changed = 0
    n_same_cite = 0
    n_false_multiref = 0
    n_dupe_restore = 0

    df["_mo_label"] = df["item_label"].apply(_norm_label_for_dedup)
    df["_mo_act"] = df["matched_act"].str.strip()
    groups = df[(df["_mo_act"] != "") & ~_direct_index_references(df)].groupby(
        ["_mo_label", "_mo_act"]
    )

    for (_label_norm, act_id), grp in groups:
        if len(grp) <= 1 or act_id not in acts:
            continue
        raw_label = str(grp.iloc[0].get("item_label") or "")
        act_text = str(acts[act_id].get("text") or "")
        all_mots, all_cits = collect_all_distinct_evidence(
            raw_label, act_text, max_items=max(len(grp) + 5, 10)
        )
        distinct_occ = len(all_cits)
        if distinct_occ == 0:
            existing_cit_keys = {
                _norm_citation_for_dedupe(str(df.at[idx, "citation_preuve"] or ""))
                for idx in grp.index
                if str(df.at[idx, "citation_preuve"] or "").strip()
            }
            existing_cit_keys.discard("")
            if 0 < len(existing_cit_keys) < len(grp):
                distinct_occ = len(existing_cit_keys)

        # Case B: more refs than real textual occurrences => free excess weak rows.
        if distinct_occ and distinct_occ < len(grp):

            def _score_idx(idx: int) -> tuple:
                cit = str(df.at[idx, "citation_preuve"] or "")
                conf = str(df.at[idx, "confidence"] or "").upper()
                conf_rank = {
                    "HIGH": 4,
                    "RESOLVED_QA": 4,
                    "RESOLVED_GLOBAL": 4,
                    "MEDIUM": 3,
                    "LOW": 2,
                    "UNRESOLVED": 1,
                }.get(conf, 0)
                return (1 if _citation_is_exploitable(cit) else 0, conf_rank, len(cit))

            keep = set(
                sorted(grp.index.tolist(), key=_score_idx, reverse=True)[:distinct_occ]
            )
            for idx in grp.index:
                if idx in keep:
                    continue
                old_act = df.at[idx, "matched_act"]
                df.at[idx, "matched_act"] = ""
                df.at[idx, "citation_preuve"] = ""
                df.at[idx, "gemini_mot"] = ""
                df.at[idx, "confidence"] = "UNRESOLVED"
                df.at[idx, "match_method"] = "FALSE_MULTIREF_CANDIDATE"
                df.at[idx, "gemini_reason_match"] = (
                    f"PRE_MULTI_OCC: {len(grp)} refs claim {old_act} for '{raw_label}', "
                    f"but only {distinct_occ} distinct textual occurrence(s) were found. "
                    "Row freed for reassessment."
                )
                changed += 1
                n_false_multiref += 1
            continue

        # Case A: enough occurrences but duplicate proof text; clear duplicate proofs.
        if distinct_occ >= len(grp):
            cit_groups: dict[str, list[int]] = {}
            for idx in grp.index:
                cit = str(df.at[idx, "citation_preuve"] or "").strip()
                if not cit:
                    continue
                cit_key = _strip_accents_fold(cit)[:160]
                cit_groups.setdefault(cit_key, []).append(idx)
            for _cit_key, idxs in cit_groups.items():
                if len(idxs) <= 1:
                    continue
                for idx in idxs[1:]:
                    df.at[idx, "citation_preuve"] = ""
                    df.at[idx, "gemini_mot"] = ""
                    df.at[idx, "confidence"] = "SAME_CITE_MULTI_OCC"
                    old_method = str(df.at[idx, "match_method"] or "")
                    if "SAME_CITE_MULTI_OCC" not in old_method:
                        df.at[idx, "match_method"] = (
                            old_method + "+SAME_CITE_MULTI_OCC"
                        ).strip("+")
                    df.at[idx, "gemini_reason_match"] = (
                        f"PRE_MULTI_OCC: duplicate proof citation for '{raw_label}' "
                        f"in {act_id}, while {distinct_occ} distinct occurrences exist. "
                        "Proof cleared for redistribution."
                    )
                    changed += 1
                    n_same_cite += 1

    # Case C: old DUPE_RESOLVE row was cleared, but original act has multiple
    # occurrences. Restore it and mark it for a focused reassessment pass.
    for idx, row in df.iterrows():
        if str(row.get("matched_act") or "").strip():
            continue
        method = str(row.get("match_method") or "").strip().upper()
        confidence = str(row.get("confidence") or "").strip().upper()
        if "DUPE_RESOLVE" not in method and confidence != "DUPE_RESOLVE":
            continue
        orig_act = _infer_original_act_for_multi_occ(row, acts)
        if not orig_act or orig_act not in acts:
            continue
        if not str(row.get("original_matched_act") or "").strip():
            df.at[idx, "original_matched_act"] = orig_act
        raw_label = str(row.get("item_label") or "")
        act_text = str(acts[orig_act].get("text") or "")
        _all_mots, all_cits = collect_all_distinct_evidence(
            raw_label, act_text, max_items=10
        )
        if len(all_cits) < 2:
            continue
        df.at[idx, "matched_act"] = orig_act
        df.at[idx, "citation_preuve"] = ""
        df.at[idx, "gemini_mot"] = ""
        df.at[idx, "confidence"] = "DUPE_RESOLVE_MULTI_OCC"
        old_method = str(df.at[idx, "match_method"] or "")
        if "DUPE_RESOLVE_MULTI_OCC" not in old_method:
            df.at[idx, "match_method"] = (
                old_method + "+DUPE_RESOLVE_MULTI_OCC"
            ).strip("+")
        df.at[idx, "gemini_reason_match"] = (
            f"PRE_MULTI_OCC: DUPE_RESOLVE restored to {orig_act} for '{raw_label}', "
            f"because {len(all_cits)} distinct occurrences exist. Proof needs redistribution."
        )
        changed += 1
        n_dupe_restore += 1

    df.drop(columns=["_mo_label", "_mo_act"], inplace=True)
    if changed:
        df.to_csv(csv_path, sep=";", index=False, encoding="utf-8-sig")
        print(
            f"\n{Y}preflag_multi_occ_citations_in_csv: {changed} row(s) marked/fixed "
            f"(same-cite={n_same_cite}, false-multiref={n_false_multiref}, "
            f"dupe-restore={n_dupe_restore}){W}\n"
        )
    else:
        print(f"{G}preflag_multi_occ_citations_in_csv: no obvious multi-occ bug{W}")
    return changed

def redistribute_group_citations(
    results: list[dict], acts: dict[str, dict]
) -> list[dict]:
    """
    Distribute distinct occurrences across sibling rows sharing the same
    normalized label and effective act.
    Row 1 gets occurrence 1, row 2 gets occurrence 2, etc.
    """
    groups: dict[tuple[str, str, str], list[dict]] = {}
    for r in results:
        item_label = str(r.get("item_label") or "").strip()
        act = _effective_act_for_result(r)
        if not item_label or not act or act not in acts:
            continue
        key = (_norm_label_for_dedup(item_label), act, _page_for_row(r))
        groups.setdefault(key, []).append(r)

    for (_norm_lbl, act, page), group in groups.items():
        if len(group) < 2:
            continue
        group.sort(key=lambda x: int(x.get("row_index", 10**9)))
        item_label = str(group[0].get("item_label") or "")
        act_text = _context_for_page(acts[act], page)
        all_mots, all_cits = collect_all_distinct_evidence(
            item_label, act_text, max_items=max(len(group) + 6, 10)
        )
        if not all_cits:
            continue

        for i, r in enumerate(group):
            assigned_idx = i if i < len(all_cits) else len(all_cits) - 1
            assigned_mot = (
                all_mots[assigned_idx] if assigned_idx < len(all_mots) else ""
            )
            assigned_cit = all_cits[assigned_idx]

            r["assigned_citation_preuve"] = assigned_cit
            r["assigned_mot_preuve"] = assigned_mot
            r["alt_mots"] = []
            r["alt_citations"] = []

            r["best_citation"] = assigned_cit
            r["best_mot"] = assigned_mot

            # Important: pour les lignes déjà confirmées (current_is_best=True),
            # merge_results_into_source_csv réécrit citation_preuve depuis r["citation"],
            # pas depuis r["best_citation"]. Sans cela, les multi-occurrences
            # restaient avec la même vieille citation dans le CSV final.
            if not r.get("unresolved_mode") and _safe_bool(r.get("current_is_best"), True):
                r["citation"] = assigned_cit
                r["mot_exact"] = assigned_mot

            if i >= len(all_cits):
                r["multi_occ_warning"] = (
                    f"MULTI_OCC_INSUFFICIENT_EVIDENCE: {len(group)} refs pour {act}, "
                    f"mais seulement {len(all_cits)} occurrence(s) distincte(s) trouvée(s)."
                )

            _orig_act = r.get("matched_act_original") or r.get("matched_act") or ""
            if (
                r.get("best_act") in ("DEDUP_COLLISION", "NONE", "")
                and _orig_act
                and assigned_cit
            ):
                r["best_act"] = _orig_act
                r["unresolved_mode"] = False
                r["current_is_best"] = True
                r["found_mention"] = True
                r["best_quality"] = int(r.get("quality") or 5)
                r["after_quality"] = int(r.get("quality") or 5)

            if assigned_cit:
                label_str = str(r.get("item_label") or "").strip()
                if assigned_mot:
                    r["best_explanation"] = (
                        f"L'acte {act} contient explicitement la forme « {assigned_mot} », "
                        f"visible dans la citation retenue : {assigned_cit}"
                    )
                else:
                    r["best_explanation"] = (
                        f"L'acte {act} contient une occurrence pertinente pour « {label_str} », "
                        f"visible dans la citation retenue : {assigned_cit}"
                    )

    return results


def merge_results_into_source_csv(
    results: list[dict],
    source_csv_path: str,
    acts: dict[str, dict] | None = None,
    out_path: str | None = None,
    min_score: int = 0,
):
    """Ecrase les colonnes existantes du CSV source avec les resultats de l'assessment.
    Si min_score > 0 : seuls les matchs avec best_quality >= min_score sont ecrits.
    Si out_path est None -> ecrase le fichier source in-place.

    Check cross-run : avant d'écrire une citation_preuve, on vérifie dans le CSV
    existant si ce (label, citation) est déjà assigné à une autre ligne → skip pour
    éviter les dupes entre runs successifs.
    """
    df = pd.read_csv(source_csv_path, sep=";", encoding="utf-8-sig", dtype=str).fillna(
        ""
    )

    # Preserve original matched_act from resolve.py before any overwrite
    if "matched_act" in df.columns and "original_matched_act" not in df.columns:
        df["original_matched_act"] = df["matched_act"]

    MIN_CIT_LEN = 15
    # ── Index cross-run citations : (norm_label, norm_citation) → row_index ──
    citation_index: dict[tuple[str, str], int] = {}
    if "citation_preuve" in df.columns and "item_label" in df.columns:
        for row_i, row in df.iterrows():
            cit = (row.get("citation_preuve") or "").strip()
            lbl = (row.get("item_label") or "").strip()
            if cit and lbl and len(cit) >= MIN_CIT_LEN:
                key = (_norm_label_for_dedup(lbl), _strip_accents_fold(cit)[:120])
                citation_index.setdefault(key, row_i)

    # ── Index cross-run actes : (norm_label, matched_act) → row_index ──
    # Empêche deux rows du même label de finir sur le même acte après merge
    act_index: dict[tuple[str, str], int] = {}
    if "matched_act" in df.columns and "item_label" in df.columns:
        for row_i, row in df.iterrows():
            act = (row.get("matched_act") or "").strip()
            lbl = (row.get("item_label") or "").strip()
            if act and lbl:
                key = (_norm_label_for_dedup(lbl), act)
                act_index.setdefault(key, row_i)

    n_changed = 0
    n_confirmed = 0
    n_cit_skipped = 0

    for r in results:
        idx = r.get("row_index")
        if idx is None or idx not in df.index:
            continue

        unresolved = r.get("unresolved_mode", False)
        # ── FIX: coercion robuste via _safe_bool (Gemini peut renvoyer "false" au lieu de False) ──
        current_is_best = _safe_bool(r.get("current_is_best"), True)
        best_act = (r.get("best_act") or "").strip()
        original_act = df.at[idx, "matched_act"].strip() if "matched_act" in df.columns else ""

        if r.get("error"):
            continue
        # Proposition hors de la page du renvoi : elle est refusée, et la ligne
        # suit le même chemin qu'une absence de correspondance (no_match ci-dessous).
        page_refused = bool(r.get("page_review_required"))
        if page_refused and not unresolved:
            continue

        # Skip if quality is below min_score threshold
        if min_score > 0:
            effective_quality = int(r.get("best_quality") or r.get("quality") or 0)
            if effective_quality < min_score:
                continue

        # Seul un identifiant d'acte réel peut être écrit (pas FALSE_MULTIREF & co).
        real_best = bool(best_act) and (acts is None or best_act in acts)
        act_changes = (
            not page_refused
            and real_best
            and best_act not in ("NONE", "DEDUP_COLLISION", "")
            and (best_act != original_act or (unresolved and int(r.get("best_quality") or 0) >= 3))
            and (unresolved or not current_is_best)
        )

        # Cas faux positif confirmé : unresolved + NONE → vider matched_act
        no_match = (
            unresolved
            and (page_refused or not real_best or best_act in ("NONE", "DEDUP_COLLISION"))
            and original_act  # il y avait un acte avant
        )
        # Garde-fou de page : si l'acte actuel est le seul candidat transcrit sur la
        # page du renvoi, l'absence de preuve vient de la graphie de l'index (souvent
        # mal océrisée), pas du lien. On le garde, marqué PAGE_SEULE.
        page_only_keep = False
        if no_match and acts and original_act in acts:
            page = _page_for_row(df.loc[idx].to_dict())
            cands = str(df.at[idx, "candidates"] if "candidates" in df.columns else "").split()
            on_page = [c for c in cands if page in (acts.get(c) or {}).get("page_texts", {})]
            page_only_keep = on_page == [original_act]
        anchor_mismatch = (
            bool(r.get("anchor_guard_failed"))
            and original_act
            and not act_changes
            and not no_match
        )

        if act_changes:
            new_cit = (r.get("best_citation") or "").strip()
            lbl = (r.get("item_label") or "").strip()

            # ── Check cross-run : (label, acte) déjà assigné à une autre row ──
            act_key = (_norm_label_for_dedup(lbl), best_act)
            existing_act_row = act_index.get(act_key)
            if existing_act_row is not None and existing_act_row != idx:
                # Multi-ref légitime : si les deux citations sont distinctes et exploitables,
                # on autorise l'écriture au lieu de bloquer.
                existing_cit = (
                    str(df.at[existing_act_row, "citation_preuve"] or "").strip()
                    if existing_act_row in df.index
                    else ""
                )
                new_cit_check = (r.get("best_citation") or "").strip()
                both_exploitable = (
                    _citation_is_exploitable(existing_cit)
                    and _citation_is_exploitable(new_cit_check)
                    and _strip_accents_fold(existing_cit)[:120]
                    != _strip_accents_fold(new_cit_check)[:120]
                )
                if not both_exploitable:
                    print(
                        f"{Y}  ⚠ act dupe skipped (row {idx} ← {best_act} déjà à row {existing_act_row}, label={lbl[:40]}){W}"
                    )
                    n_cit_skipped += 1
                    continue
                else:
                    print(
                        f"{G}  ✓ multi-ref légitime (row {idx} + row {existing_act_row} → {best_act}, citations distinctes){W}"
                    )

            # ── Check cross-run : (label, citation) déjà assignée à une autre row ──
            if new_cit and lbl and len(new_cit) >= MIN_CIT_LEN:
                cit_key = (
                    _norm_label_for_dedup(lbl),
                    _strip_accents_fold(new_cit)[:120],
                )
                existing_row = citation_index.get(cit_key)
                if existing_row is not None and existing_row != idx:
                    print(
                        f"{Y}  ⚠ citation dupe skipped (row {idx} ← déjà à row {existing_row}, label={lbl[:40]}){W}"
                    )
                    n_cit_skipped += 1
                    continue
                citation_index[cit_key] = idx

            # Enregistrer l'acte dans l'index pour protéger les écritures suivantes
            act_index[act_key] = idx

            df.at[idx, "matched_act"] = best_act
            df.at[idx, "gemini_reason_match"] = r.get("best_explanation") or ""
            df.at[idx, "citation_preuve"] = new_cit
            df.at[idx, "gemini_mot"] = r.get("best_mot") or ""
            df.at[idx, "match_method"] = (
                "GLOBAL_HUNGARIAN" if r.get("global_assignment_used") else "ASSESS_QA"
            )
            if unresolved:
                # ── FIX: tagger distinctement les résolutions globales vs assess normales ──
                if r.get("global_assignment_used"):
                    df.at[idx, "confidence"] = "RESOLVED_GLOBAL"
                else:
                    df.at[idx, "confidence"] = "RESOLVED_QA"
            for gcol in (
                "global_suggestion",
                "global_suggestion_quality",
                "global_suggestion_mot",
                "global_suggestion_citation",
                "global_suggestion_explanation",
            ):
                if gcol in df.columns:
                    df.at[idx, gcol] = ""
            n_changed += 1
        elif anchor_mismatch:
            df.at[idx, "matched_act"] = ""
            df.at[idx, "confidence"] = "ANCHOR_MISMATCH"
            df.at[idx, "gemini_reason_match"] = (
                r.get("quality_explanation")
                or r.get("best_explanation")
                or "ANCHOR_GUARD: preuve appuyée sur un mot secondaire du label."
            )
            df.at[idx, "citation_preuve"] = ""
            df.at[idx, "gemini_mot"] = ""
            old_method = str(df.at[idx, "match_method"] or "")
            df.at[idx, "match_method"] = (
                old_method + "+ANCHOR_GUARD"
            ).strip("+")
            for gcol in (
                "global_suggestion",
                "global_suggestion_quality",
                "global_suggestion_mot",
                "global_suggestion_citation",
                "global_suggestion_explanation",
            ):
                if gcol in df.columns:
                    df.at[idx, gcol] = ""
            n_changed += 1
        elif no_match and page_only_keep:
            df.at[idx, "confidence"] = "PAGE_SEULE"
            df.at[idx, "gemini_reason_match"] = (
                f"{original_act} est le seul acte transcrit sur la page du renvoi ; "
                "vedette non retrouvée telle quelle (graphie d'index à vérifier)."
            )
            df.at[idx, "citation_preuve"] = ""
            df.at[idx, "gemini_mot"] = ""
            n_changed += 1
        elif no_match:
            label_key = _norm_label_for_dedup(r.get("item_label") or "")
            act_key = (label_key, original_act)
            old_citation = df.at[idx, "citation_preuve"] if "citation_preuve" in df.columns else ""
            citation_key = (label_key, _strip_accents_fold(old_citation)[:120])
            df.at[idx, "matched_act"] = ""
            df.at[idx, "confidence"] = "UNRESOLVED"
            df.at[idx, "gemini_reason_match"] = (
                r.get("best_explanation")
                or r.get("quality_explanation")
                or "Évaluation sans correspondance retenue dans les candidats"
            )
            df.at[idx, "citation_preuve"] = ""
            df.at[idx, "gemini_mot"] = ""
            df.at[idx, "match_method"] = "ASSESS_QA_NO_MATCH"
            for key, index in ((act_key, act_index), (citation_key, citation_index)):
                if index.get(key) == idx:
                    index.pop(key)
            for column in ("occ_offset", "cand_nearest", "cand_delta", "in_footnote"):
                if column in df.columns:
                    df.at[idx, column] = ""
            for gcol in (
                "global_suggestion",
                "global_suggestion_quality",
                "global_suggestion_mot",
                "global_suggestion_citation",
                "global_suggestion_explanation",
            ):
                if gcol in df.columns:
                    df.at[idx, gcol] = ""
            n_changed += 1
        else:
            if not original_act or int(r.get("quality") or 0) < 3:
                continue
            if r.get("quality_explanation"):
                df.at[idx, "gemini_reason_match"] = r["quality_explanation"]
            # Priorité aux citations redistribuées pour corriger le bug multi-occurrences.
            final_cit = (r.get("assigned_citation_preuve") or r.get("citation") or "").strip()
            final_mot = (r.get("assigned_mot_preuve") or r.get("mot_exact") or "").strip()
            if final_cit:
                df.at[idx, "citation_preuve"] = final_cit
            if final_mot:
                df.at[idx, "gemini_mot"] = final_mot
            if r.get("multi_occ_warning"):
                df.at[idx, "gemini_reason_match"] = r["multi_occ_warning"]
            # Fix : row était UNRESOLVED mais match confirmé (quality >= 3) → RESOLVED_QA
            if str(df.at[idx, "confidence"]).strip().upper() == "UNRESOLVED":
                if int(r.get("quality") or 0) >= 3:
                    df.at[idx, "confidence"] = "RESOLVED_QA"
            n_confirmed += 1

    dest = out_path or source_csv_path
    # ── FIX: robust write with fallback if file is locked (e.g. Excel on Windows) ──
    try:
        df.to_csv(dest, sep=";", index=False, encoding="utf-8-sig")
    except PermissionError:
        fallback = dest.replace(".csv", "_UPDATED.csv")
        print(
            f"\n{R}❌ ERREUR: impossible d'écrire dans {dest} (fichier verrouillé — fermez Excel !){W}"
        )
        print(f"{Y}   → Sauvegarde dans: {fallback}{W}")
        df.to_csv(fallback, sep=";", index=False, encoding="utf-8-sig")
        dest = fallback
    except Exception as e:
        fallback = dest.replace(".csv", "_UPDATED.csv")
        print(f"\n{R}❌ ERREUR écriture CSV: {e}{W}")
        print(f"{Y}   → Sauvegarde dans: {fallback}{W}")
        df.to_csv(fallback, sep=";", index=False, encoding="utf-8-sig")
        dest = fallback

    action = (
        "mis a jour in-place" if dest == source_csv_path else f"sauvegarde -> {dest}"
    )
    msg = f"{G}OK CSV {action} — {n_changed} acte(s) corrige(s), {n_confirmed} confirme(s){W}"
    if n_cit_skipped:
        msg += f"  {Y}({n_cit_skipped} skip citation dupe cross-run){W}"
    if n_changed == 0 and n_confirmed == 0:
        msg += f"\n{R}   ⚠ AUCUNE modification écrite ! Vérifiez que les row_index correspondent.{W}"
    print(msg)


# ============================================================
# Multi-ref safe chunking + parallel worker
# ============================================================


def split_df_multiref_safe(df: pd.DataFrame, n_chunks: int) -> list[pd.DataFrame]:
    """Split df into n_chunks parts without cutting multi-ref label groups."""
    if n_chunks <= 1:
        return [df]

    labels = df["item_label"].tolist() if "item_label" in df.columns else [""] * len(df)
    seen: dict[str, list[int]] = {}
    for i, lbl in enumerate(labels):
        seen.setdefault(lbl, []).append(i)

    groups = list(seen.values())
    chunks_indices: list[list[int]] = [[] for _ in range(n_chunks)]
    chunk_sizes = [0] * n_chunks

    for group in groups:
        best = min(range(n_chunks), key=lambda i: chunk_sizes[i])
        chunks_indices[best].extend(group)
        chunk_sizes[best] += len(group)

    result = []
    for idx_list in chunks_indices:
        if idx_list:
            result.append(df.iloc[sorted(idx_list)].copy())
    return result


_print_lock = threading.Lock()


def _worker_assess_chunk(
    chunk_df: pd.DataFrame,
    acts: dict[str, dict],
    window: int,
    label_to_acts: dict[str, list[str]],
    label_act_slots: dict[tuple[str, str], int],
    results_out: list,
    global_lock: threading.Lock,
    total_rows: int,
    worker_id: int,
):
    """Worker: assess all rows in chunk_df, append results to shared results_out."""
    rows = chunk_df.to_dict("records")
    row_indices = chunk_df.index.tolist()
    n = len(rows)

    live_label_to_acts: dict[str, list[str]] = {
        k: list(v) for k, v in label_to_acts.items()
    }
    # Real-time counter: how many rows are already assigned to (label, act)
    live_assigned_count: dict[tuple[str, str], int] = {}
    for lbl, act_list in live_label_to_acts.items():
        for act in act_list:
            key = (lbl, act)
            live_assigned_count[key] = live_assigned_count.get(key, 0) + 1

    for i, (row_idx, row) in enumerate(zip(row_indices, rows)):
        lbl = row.get("item_label", "")
        matched = (row.get("matched_act", "") or "").strip()

        # ── Build sibling_acts respecting occurrence_count (label_act_slots) ──
        raw_siblings = list(live_label_to_acts.get(lbl, [])) if lbl else []
        sibling_acts: list[str] = []

        if not matched:
            # UNRESOLVED: don't block sibling_acts — let LLM evaluate freely
            sibling_acts = []
        else:
            direct_candidates = set(row.get("candidates", "").split())
            for act in raw_siblings:
                if act == matched or act in direct_candidates:
                    continue
                assigned = live_assigned_count.get((lbl, act), 0)
                slots = label_act_slots.get((lbl, act), 1)
                if assigned >= slots:
                    sibling_acts.append(act)

        r = assess_one_entry(
            None, row, acts, window, row_idx, n, sibling_acts=sibling_acts
        )

        # Enrich with secondary evidence (mot repair + alt citations)
        enrich_result_with_secondary_evidence(r, acts)

        eff_act = None
        if r.get("unresolved_mode"):
            ba = (r.get("best_act") or "").strip()
            if ba and ba != "NONE":
                eff_act = ba
        elif r.get("current_is_best") is False and r.get("best_act") not in (
            None,
            "",
            "NONE",
        ):
            eff_act = r["best_act"].strip()
        else:
            eff_act = matched
        if lbl and eff_act:
            live_label_to_acts.setdefault(lbl, [])
            if eff_act not in live_label_to_acts[lbl]:
                live_label_to_acts[lbl].append(eff_act)
            # Update assignment counter
            key = (lbl, eff_act)
            live_assigned_count[key] = live_assigned_count.get(key, 0) + 1

        with global_lock:
            results_out.append(r)
            done = len(results_out)
            pct = 100 * done / total_rows
            print(
                f"\r  {B}Progress: {done}/{total_rows} ({pct:.1f}%) — worker {worker_id}{W}   ",
                end="",
                flush=True,
            )


# ============================================================
# Main
# ============================================================


def build_cli() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="LLM-based quality assessment of CSV match results"
    )
    p.add_argument("--xml", required=True, help="TEI XML file with acts")
    p.add_argument(
        "--xml-extra",
        nargs="*",
        default=[],
        help="Additional XML files containing acts (no index)",
    )
    p.add_argument("--csv", required=True, help="Resolution CSV to assess")
    p.add_argument(
        "--n",
        type=int,
        default=30,
        help="Number of rows to sample (default: 30, 0 = all rows)",
    )
    p.add_argument(
        "--window",
        type=int,
        default=2,
        help="Window ±N acts around matched_act or candidates (default: 2)",
    )
    p.add_argument(
        "--out",
        default=None,
        help="Output report file (default: <csv_stem>_assessment.txt)",
    )
    p.add_argument(
        "--out-csv",
        default=None,
        help="Si fourni, écrit aussi un CSV d'assessment séparé (legacy).",
    )
    p.add_argument(
        "--seed", type=int, default=None, help="Random seed for reproducibility"
    )
    p.add_argument(
        "--backend",
        choices=["gemini", "ilaas", "vllm"],
        default="gemini",
        help="LLM backend (default: gemini)",
    )
    p.add_argument("--model", default=None, help="Override LLM model name")
    p.add_argument(
        "--ilaas-key", default=None, help="ILaaS API key (sinon: var env ILAAS_API_KEY)"
    )
    p.add_argument(
        "--ilaas-url", default="https://llm.ilaas.fr/v1", help="ILaaS base URL"
    )
    p.add_argument(
        "--vllm-url",
        default=None,
        help="vLLM base URL (default: http://localhost:8000)",
    )
    p.add_argument(
        "--confidence",
        default="",
        help="Filter by confidence values (comma-separated), e.g. LOW,UNRESOLVED.",
    )
    modes = p.add_mutually_exclusive_group()
    modes.add_argument(
        "--report-only",
        action="store_true",
        help="Evaluate and write the report without changing the source CSV.",
    )
    modes.add_argument(
        "--review-pages",
        nargs="?",
        const="",
        metavar="PREVIOUS_REPORT",
        help="Find local leads without an LLM, for blank assignments or 1/5 NONE rows in a previous report.",
    )
    modes.add_argument(
        "--preflag-only",
        action="store_true",
        default=False,
        help=(
            "Run only CSV cleanup + multi-occurrence pre-scan, write markers in the CSV, "
            "then exit before any LLM call."
        ),
    )
    p.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_GEMINI_WORKERS,
        help="Nombre de clients Vertex parallèles (default: 4).",
    )
    p.add_argument(
        "--vertex-project", default="cartulaire", help="GCP project ID pour Vertex AI"
    )
    p.add_argument(
        "--vertex-location",
        default="global",
        help="Vertex AI location (default: global)",
    )
    p.add_argument(
        "--min-score",
        type=int,
        default=0,
        help="Only write back matches with best_quality >= this value (default: 0 = all).",
    )
    p.add_argument(
        "--global-search",
        action="store_true",
        default=False,
        help="Search the full XML for unresolved rows and require page evidence for writes.",
    )
    p.add_argument(
        "--global-search-min-quality",
        type=int,
        default=GLOBAL_SEARCH_MIN_QUALITY,
        help=f"Minimum quality to keep a global-search suggestion (default: {GLOBAL_SEARCH_MIN_QUALITY}).",
    )
    return p.parse_args()


def _censier_page_texts(xml_path: str, section_id: str) -> dict[str, str]:
    """Split a censier <text> section into per-page texts keyed by <pb n>."""
    if USING_LXML:
        parser = ET.XMLParser(recover=True, huge_tree=True)
        tree = ET.parse(xml_path, parser)
    else:
        tree = ET.parse(xml_path)
    root = tree.getroot()
    matches = root.xpath(
        ".//*[@xml:id=$sid]",
        namespaces={"xml": "http://www.w3.org/XML/1998/namespace"},
        sid=section_id,
    )
    if not matches:
        return {}
    section = matches[0]

    pages: dict[str, list[str]] = {}
    current: list[str | None] = [None]

    def _add(text: str | None):
        if text and current[0] is not None:
            pages.setdefault(current[0], []).append(text)

    def _visit(el):
        if not isinstance(el.tag, str):
            return  # comment / PI: skip content, keep tail handling in caller
        if el.tag == f"{{{'http://www.tei-c.org/ns/1.0'}}}pb":
            current[0] = (el.get("n") or "").strip()
        _add(el.text)
        for child in el:
            _visit(child)
            _add(child.tail)

    _visit(section)
    return {n: re.sub(r"\s+", " ", " ".join(parts)) for n, parts in pages.items()}


_CENSIER_STOP = {
    "uxor", "filius", "filia", "frater", "soror", "dominus", "domina",
    "magister", "magistri", "presbiter", "clericus", "clerici", "canonicus",
    "miles", "armiger", "famula", "famulus", "quondam", "sancti", "sancto",
    "sancta", "domus", "abbatia", "vicus", "parisius", "parisiensis",
}


def _censier_keywords(item_label: str) -> list[str]:
    """Accent-folded label tokens (≥4 chars, generic Latin titles removed)."""
    kws: list[str] = []
    for tok in re.findall(r"[A-Za-zÀ-ÿ]+", item_label):
        tf = _strip_accents_fold(tok)
        if len(tf) >= 4 and tf not in _CENSIER_STOP and tf not in kws:
            kws.append(tf)
    return kws


def _word_and_snippet(text: str, pos: int, length: int) -> tuple[str, str]:
    """Full word containing text[pos:pos+length] and its surrounding context."""
    s = pos
    while s > 0 and text[s - 1].isalpha():
        s -= 1
    e = pos + length
    while e < len(text) and text[e].isalpha():
        e += 1
    snippet = re.sub(r"\s+", " ", text[max(0, s - 45): e + 45]).strip()
    return text[s:e], f"...{snippet}..."


def _censier_variant_match(
    item_label: str, page_fold: str, docfreq: dict[str, int]
) -> tuple[str, str, str] | None:
    """Look for a declined (Latin case endings) or OCR-variant form of the
    label's most distinctive keyword in the folded page text.

    Anchoring on the rarest token (surname rather than first name) avoids
    upgrading a row just because a common 'Guillelmus' sits on the page.
    Returns (matched_form, snippet, kind) with kind in {stem, fuzzy}.
    """
    kws = _censier_keywords(item_label)
    if not kws:
        return None
    kws.sort(key=lambda k: (docfreq.get(k, 0), -len(k)))
    dk = kws[0]

    # Declensions: -us/-i/-o/-um, -a/-e/-am... share a stem ≥5 chars.
    for cut in (1, 2, 3):
        st = dk[: len(dk) - cut]
        if len(st) < 5:
            break
        i = page_fold.find(st)
        if i >= 0:
            form, snip = _word_and_snippet(page_fold, i, len(st))
            return form, snip, "stem"

    # OCR variants (meullento/meulento, bovin/boivin, corzon/cozzon...)
    page_tokens = set(re.findall(r"[a-z]{4,}", page_fold))
    close = difflib.get_close_matches(dk, page_tokens, n=1, cutoff=0.78)
    if close:
        i = page_fold.find(close[0])
        form, snip = _word_and_snippet(page_fold, i, len(close[0]))
        return form, snip, "fuzzy"
    return None


CENSIER_PAGE_PROMPT = """Tu vérifies des entrées d'index contre le texte d'une page d'un censier médiéval (latin, transcription OCR imparfaite).

TEXTE DE LA PAGE {page} DU CENSIER :
\"\"\"{page_text}\"\"\"

Pour chaque entrée d'index ci-dessous, dis si la personne (ou le lieu) est mentionnée sur cette page.
- Tiens compte des déclinaisons latines (Agatha → Agathe, Radulphus → Radulphi, -us → -i/-o/-um).
- Tiens compte des erreurs d'OCR et graphies variables (Meullento → Meulento, Corzon → Cozzon, Bovin → Boivin).
- Ne confirme PAS sur la seule base d'un prénom courant (Johannes, Guillelmus, Petrus...) : l'élément distinctif de l'entrée (surnom, nom de famille, métier, toponyme) doit correspondre.

ENTRÉES :
{entries}

Réponds UNIQUEMENT en JSON :
{{"results": [{{"id": 1, "present": true, "forme": "forme exacte trouvée dans le texte", "citation": "extrait court (~15 mots) contenant cette forme"}}, {{"id": 2, "present": false}}]}}
"""


CENSIER_LLM_BATCH_SIZE = 25  # entries per call — keeps JSON replies < max_tokens


def _censier_llm_page_verdicts(
    llm_client, page: str, page_text: str, labels: list[str]
) -> dict[int, dict] | None:
    """LLM verdicts for one censier page, batched to keep replies small.
    Judges every index label against the page text. Returns
    {label_index: {present, forme, citation}} (possibly partial) or None if
    every batch failed."""
    verdicts: dict[int, dict] = {}
    any_success = False
    for start in range(0, len(labels), CENSIER_LLM_BATCH_SIZE):
        batch = labels[start : start + CENSIER_LLM_BATCH_SIZE]
        entries = "\n".join(f"{i + 1}. {lbl}" for i, lbl in enumerate(batch))
        prompt = CENSIER_PAGE_PROMPT.format(
            page=page, page_text=page_text[:15000], entries=entries
        )
        data = call_llm_json(llm_client, prompt)
        if not data or not isinstance(data.get("results"), list):
            continue
        any_success = True
        for res in data["results"]:
            try:
                rid = int(res.get("id"))
            except (TypeError, ValueError):
                continue
            if 1 <= rid <= len(batch):
                verdicts[start + rid - 1] = {
                    "present": _safe_bool(res.get("present"), default=False),
                    "forme": str(res.get("forme") or "").strip(),
                    "citation": str(res.get("citation") or "").strip(),
                }
    return verdicts if any_success else None


def assess_censier_pages(
    xml_path: str, csv_path: str, out_path: str, llm_client=None
) -> None:
    """LLM assessment of DIRECT_CENSIER_PAGE rows: verify that each item_label
    is actually mentioned on the censier page it points to.

    One LLM call per censier page (page text + every label pointing to it).
    A deterministic pass (exact keyword / declension stem / fuzzy OCR match)
    runs first and serves as tie-breaker and fallback when the LLM call fails.
    Updates the CSV in place (censier_mentions, link_status, confidence,
    gemini_mot, citation_preuve, gemini_reason_match) and writes a report.
    """
    df = pd.read_csv(
        csv_path, sep=";", encoding="utf-8-sig", dtype=str, engine="python"
    ).fillna("")

    section_ids = {
        re.sub(r"_p\d+$", "", t)
        for t in df["direct_target"].str.lstrip("#")
        if t.strip()
    }
    if len(section_ids) != 1:
        print(f"{R}Expected one censier section id, got: {sorted(section_ids)}{W}")
        sys.exit(1)
    section_id = section_ids.pop()

    print(f"{B}Loading censier pages from {xml_path} (section {section_id})...{W}")
    pages = _censier_page_texts(xml_path, section_id)
    if not pages:
        print(f"{R}Censier section '{section_id}' not found or empty in XML{W}")
        sys.exit(1)
    print(f"   {len(pages)} pages of censier text loaded")

    pages_fold = {p: _strip_accents_fold(t) for p, t in pages.items()}
    docfreq: dict[str, int] = {}
    for t in pages_fold.values():
        for tok in set(re.findall(r"[a-z]{4,}", t)):
            docfreq[tok] = docfreq.get(tok, 0) + 1

    # ── Group unique (page, label) pairs, one LLM call per page ──
    page_labels: dict[str, list[str]] = {}
    for _, row in df.iterrows():
        page = str(row.get("ref_n") or row.get("page_code") or "").strip()
        label = row.get("item_label", "")
        if page in pages and label not in page_labels.setdefault(page, []):
            page_labels[page].append(label)

    llm_verdicts: dict[tuple[str, str], dict] = {}
    llm_failed_pages: list[str] = []
    print(f"{B}LLM assessment: {len(page_labels)} page call(s) ({LLM_BACKEND})...{W}")
    for pi, (page, labels) in enumerate(sorted(page_labels.items(), key=lambda x: int(x[0]))):
        verdicts = _censier_llm_page_verdicts(llm_client, page, pages[page], labels)
        if verdicts is None:
            llm_failed_pages.append(page)
            print(f"   p{page}: {R}LLM call failed{W} ({len(labels)} entries → deterministic fallback)")
            continue
        for i, lbl in enumerate(labels):
            if i in verdicts:
                llm_verdicts[(page, lbl)] = verdicts[i]
        n_pres = sum(1 for v in verdicts.values() if v["present"])
        print(f"   [{pi + 1}/{len(page_labels)}] p{page}: {len(labels)} entries, {n_pres} present")

    # ── Merge LLM verdicts with deterministic pass ──
    n_ok = n_variant = n_missing = n_nopage = n_conflict = n_det_fallback = 0
    variant_lines: list[str] = []
    notfound_lines: list[str] = []
    conflict_lines: list[str] = []
    mentions_col: list[str] = []
    status_col: list[str] = []
    conf_col: list[str] = []
    mot_col: list[str] = []
    cite_col: list[str] = []
    reason_col: list[str] = []

    for _, row in df.iterrows():
        page = str(row.get("ref_n") or row.get("page_code") or "").strip()
        label = row.get("item_label", "")
        page_text = pages.get(page, "")
        if not page_text:
            n_nopage += 1
            mentions_col.append("0")
            status_col.append("PAGE_MISSING")
            conf_col.append("LOW")
            mot_col.append("")
            cite_col.append("")
            reason_col.append("CENSIER_PAGE_MISSING")
            notfound_lines.append(f"PAGE_MISSING p{page}: {label}")
            continue

        exact = _count_label_mentions_in_act(label, page_text)
        det_variant = None
        if exact < 1:
            det_variant = _censier_variant_match(
                label, pages_fold.get(page, ""), docfreq
            )
        verdict = llm_verdicts.get((page, label))

        if verdict is None:
            # LLM unavailable for this row → deterministic verdict
            n_det_fallback += 1
            if exact >= 1:
                n_ok += 1
                mentions_col.append(str(exact))
                status_col.append("OK")
                conf_col.append("HIGH")
                mot_col.append("")
                cite_col.append("")
                reason_col.append("CENSIER_DETERMINISTIC")
            elif det_variant:
                form, snip, kind = det_variant
                n_variant += 1
                mentions_col.append("1")
                status_col.append("OK_VARIANT")
                conf_col.append("HIGH" if kind == "stem" else "MEDIUM")
                mot_col.append(form)
                cite_col.append(snip)
                reason_col.append("CENSIER_DETERMINISTIC")
                variant_lines.append(
                    f"VARIANT(det-{kind}) p{page}: {label} -> \"{form}\""
                )
            else:
                n_missing += 1
                mentions_col.append("0")
                status_col.append("NOT_FOUND_ON_PAGE")
                conf_col.append("LOW")
                mot_col.append("")
                cite_col.append("")
                reason_col.append("CENSIER_DETERMINISTIC")
                notfound_lines.append(f"NOT_FOUND(det) p{page}: {label}")
        elif verdict["present"]:
            mentions_col.append(str(max(exact, 1)))
            mot_col.append(verdict["forme"])
            cite_col.append(verdict["citation"])
            reason_col.append("CENSIER_LLM_CONFIRMED")
            if exact >= 1:
                n_ok += 1
                status_col.append("OK")
            else:
                n_variant += 1
                status_col.append("OK_VARIANT")
                variant_lines.append(
                    f"VARIANT(llm) p{page}: {label} -> \"{verdict['forme']}\""
                )
            conf_col.append("HIGH")
        else:
            # LLM says absent
            if exact >= 1:
                # Exact substring evidence contradicts the LLM → keep OK,
                # flag for human review.
                n_conflict += 1
                n_ok += 1
                mentions_col.append(str(exact))
                status_col.append("OK")
                conf_col.append("MEDIUM")
                mot_col.append("")
                cite_col.append("")
                reason_col.append("CENSIER_LLM_CONFLICT")
                conflict_lines.append(
                    f"CONFLICT p{page}: {label} (exact match on page, LLM says absent)"
                )
            else:
                n_missing += 1
                mentions_col.append("0")
                status_col.append("NOT_FOUND_ON_PAGE")
                conf_col.append("LOW")
                mot_col.append("")
                cite_col.append("")
                reason_col.append("CENSIER_LLM_ABSENT")
                notfound_lines.append(f"NOT_FOUND p{page}: {label}")

    df["censier_mentions"] = mentions_col
    df["link_status"] = status_col
    df["confidence"] = conf_col
    df["gemini_mot"] = mot_col
    df["citation_preuve"] = cite_col
    df["gemini_reason_match"] = reason_col
    df.to_csv(csv_path, sep=";", index=False, encoding="utf-8-sig")

    total = len(df)
    n_linked = n_ok + n_variant
    summary = (
        f"Censier page-link assessment (LLM: {LLM_BACKEND}) — {csv_path}\n"
        f"  section: {section_id} | pages in XML: {len(pages)}\n"
        f"  rows: {total}\n"
        f"  OK (exact form): {n_ok}\n"
        f"  OK_VARIANT (declined/OCR form): {n_variant}\n"
        f"  total linked: {n_linked} ({100 * n_linked / total:.1f}%)\n"
        f"  NOT_FOUND_ON_PAGE: {n_missing}\n"
        f"  PAGE_MISSING: {n_nopage}\n"
        f"  conflicts (exact match vs LLM absent): {n_conflict}\n"
        f"  deterministic fallback rows (LLM failed): {n_det_fallback}"
        f"{' — pages: ' + ', '.join(llm_failed_pages) if llm_failed_pages else ''}\n"
    )
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(summary + "\n")
        if conflict_lines:
            f.write("== CONFLICTS ==\n")
            f.write("\n".join(conflict_lines))
            f.write("\n\n")
        if notfound_lines:
            f.write("== NOT FOUND ==\n")
            f.write("\n".join(notfound_lines))
            f.write("\n\n")
        if variant_lines:
            f.write("== VARIANT MATCHES ==\n")
            f.write("\n".join(variant_lines))
            f.write("\n")

    print(f"\n{summary}")
    print(f"{G}Assessment written: {out_path}{W}")
    print(f"{G}CSV updated in place: {csv_path}{W}")


def review_unresolved_pages(args) -> None:
    acts = {}
    for path in [args.xml, *(args.xml_extra or [])]:
        loaded = load_acts(path)
        if not loaded:
            raise SystemExit(f"Aucun acte chargé depuis {path}.")
        acts.update(loaded)

    source = pd.read_csv(args.csv, sep=";", encoding="utf-8-sig", dtype=str).fillna("")
    if args.review_pages:
        with open(args.review_pages, encoding="utf-8-sig") as file:
            report = file.read()
        blocks = re.split(r"(?m)^  ▸ ", report)[1:]
        indices = []
        changed = 0
        for block in blocks:
            header = re.match(r'\[(\d+)\] "(.*?)"\s+\[confidence=', block)
            if not header or not re.search(r"(?m)^    Quality:\s+1/5", block):
                continue
            if "NO MATCH FOUND in any candidate act" not in block:
                continue
            index = int(header[1]) - 1
            if index < len(source) and source.at[index, "item_label"] == header[2]:
                indices.append(index)
            else:
                changed += 1
        rows = source.loc[indices]
        print(f"{len(rows)} renvois à 1/5 sans proposition retrouvés dans le CSV")
        print(f"  Entrées révisées ou déplacées depuis le rapport : {changed}")
    else:
        rows = source[source["matched_act"].str.strip() == ""]
        print(f"{len(rows)} renvois avec matched_act vide")
    counts = {"libellé": 0, "contexte": 0, "aucun indice": 0}
    leads = []
    for index, row in rows.iterrows():
        matches = page_review_candidates(row, acts)
        literal = [match for match in matches if not match["evidence"].startswith("contexte seul")]
        counts["libellé" if literal else "contexte" if matches else "aucun indice"] += 1
        for match in literal or matches:
            leads.append({
                "ligne": index + 1,
                "item_xml_id": row.get("item_xml_id", ""),
                "ref_index": row.get("ref_index", ""),
                "page": _page_for_row(row),
                "item_label": row["item_label"],
                "matched_act": row["matched_act"],
                **match,
            })
    for result, count in counts.items():
        print(f"  {result}: {count}")
    if args.out_csv:
        pd.DataFrame(
            leads,
            columns=["ligne", "item_xml_id", "ref_index", "page", "item_label",
                     "matched_act", "candidate_act", "evidence", "citation"],
        ).to_csv(args.out_csv, sep=";", index=False, encoding="utf-8-sig")
        print(f"Indices à vérifier : {args.out_csv}")


def main():
    global LLM_BACKEND, GEMINI_MODEL, _gemini_clients
    global ILAAS_MODEL, ILAAS_API_KEY, ILAAS_BASE_URL
    global VLLM_MODEL, VLLM_BASE_URL

    args = build_cli()
    input_paths = {
        os.path.normcase(os.path.realpath(path))
        for path in [args.csv, args.xml, *(args.xml_extra or []), args.review_pages]
        if path
    }
    for option, path in (("--out", args.out), ("--out-csv", args.out_csv)):
        if path and os.path.normcase(os.path.realpath(path)) in input_paths:
            raise SystemExit(f"{option} doit désigner un fichier distinct des sources.")
    if args.review_pages is not None:
        review_unresolved_pages(args)
        return

    # ── Configure LLM ──
    LLM_BACKEND = args.backend
    if args.model:
        if LLM_BACKEND == "gemini":
            GEMINI_MODEL = args.model
        elif LLM_BACKEND == "ilaas":
            ILAAS_MODEL = args.model
        elif LLM_BACKEND == "vllm":
            VLLM_MODEL = args.model
    if getattr(args, "vllm_url", None):
        VLLM_BASE_URL = args.vllm_url
    if getattr(args, "ilaas_key", None):
        ILAAS_API_KEY = args.ilaas_key
    if getattr(args, "ilaas_url", None):
        ILAAS_BASE_URL = args.ilaas_url

    args.out = args.out or os.path.join(
        os.path.dirname(args.csv) or ".",
        f"{os.path.splitext(os.path.basename(args.csv))[0]}_assessment.txt",
    )

    if args.seed is not None:
        random.seed(args.seed)

    if args.preflag_only:
        acts = load_acts(args.xml)
        if not acts:
            print(f"{R}No acts loaded from {args.xml}{W}")
            sys.exit(1)
        for xp in args.xml_extra or []:
            if not os.path.exists(xp):
                print(f"{R}Extra XML not found: {xp}{W}")
                sys.exit(1)
            extra = load_acts(xp)
            print(f"   Merged {len(extra)} acts from {xp}")
            acts.update(extra)

        print(f"{B}Loading CSV: {args.csv}{W}")
        df = pd.read_csv(
            args.csv, sep=";", encoding="utf-8-sig", dtype=str, engine="python"
        ).fillna("")
        print(f"   {len(df)} rows total")

        print(f"\n{B}Cleaning duplicate residue in source CSV...{W}")
        cleanup_csv_dupes(args.csv)

        print(f"\n{B}Pre-scanning multi-occurrences on the whole CSV...{W}")
        changed = preflag_multi_occ_citations_in_csv(args.csv, acts)
        print(
            f"{G}preflag-only complete: {changed} row(s) marked/fixed. "
            f"No LLM assessment was run.{W}"
        )
        return

    # ── Vertex AI config ──
    global VERTEX_PROJECT, VERTEX_LOCATION
    VERTEX_PROJECT = (args.vertex_project or VERTEX_PROJECT).strip()
    VERTEX_LOCATION = (args.vertex_location or "global").strip()

    if LLM_BACKEND == "gemini":
        n_workers = max(1, args.workers)
        _gemini_clients.clear()
        _gemini_clients.extend([_make_gemini_client() for _ in range(n_workers)])
        print(
            f"{G}✅ Vertex AI — {len(_gemini_clients)} client(s) | project={VERTEX_PROJECT} | location={VERTEX_LOCATION} | model={GEMINI_MODEL}{W}"
        )
    else:
        client = get_client()
        if LLM_BACKEND in ("ilaas", "vllm"):
            global API_SEM
            n_workers_parallel = max(1, args.workers)
            API_SEM = threading.BoundedSemaphore(n_workers_parallel)
            print(f"{G}✅ {LLM_BACKEND} workers: {n_workers_parallel}{W}")

    # ── Direct censier-page CSV: page-level assessment, LLM-verified ──
    _df_probe = pd.read_csv(
        args.csv, sep=";", encoding="utf-8-sig", dtype=str, engine="python"
    ).fillna("")
    if (
        len(_df_probe) > 0
        and "match_method" in _df_probe.columns
        and (_df_probe["match_method"].str.strip() == "DIRECT_CENSIER_PAGE").all()
    ):
        print(f"{B}Censier page-link CSV detected — page-level LLM assessment.{W}")
        _censier_client = client if LLM_BACKEND in ("ilaas", "vllm") else None
        if args.report_only:
            raise SystemExit("--report-only ne s’applique pas au mode censier.")
        assess_censier_pages(args.xml, args.csv, args.out, llm_client=_censier_client)
        return
    del _df_probe

    # ── Load XML acts ──
    acts = load_acts(args.xml)
    if not acts:
        print(f"{R}❌ No acts loaded from {args.xml}{W}")
        sys.exit(1)

    for xp in args.xml_extra or []:
        if not os.path.exists(xp):
            print(f"{R}❌ Extra XML not found: {xp}{W}")
            sys.exit(1)
        extra = load_acts(xp)
        print(f"   Merged {len(extra)} acts from {xp}")
        acts.update(extra)

    if args.xml_extra:
        print(f"{G}✅ Total acts after merge: {len(acts)}{W}")

    # ── Load CSV ──
    print(f"{B}📄 Loading CSV: {args.csv}{W}")
    df = pd.read_csv(
        args.csv, sep=";", encoding="utf-8-sig", dtype=str, engine="python"
    ).fillna("")
    print(f"   {len(df)} rows total")

    if not args.report_only:
        print(f"\n{B}🧹 Nettoyage des doublons dans le CSV source...{W}")
        cleanup_csv_dupes(args.csv)
        print(f"\n{B}🔎 Pré-scan multi-occurrences sur le CSV entier...{W}")
        preflag_multi_occ_citations_in_csv(args.csv, acts)
        df = pd.read_csv(
            args.csv, sep=";", encoding="utf-8-sig", dtype=str, engine="python"
        ).fillna("")

    if len(df) == 0:
        print(f"{R}❌ CSV is empty{W}")
        sys.exit(1)

    # ── Optional confidence filter ──
    conf_filter = [
        c.strip().upper() for c in (args.confidence or "").split(",") if c.strip()
    ]
    if conf_filter:
        if "confidence" not in df.columns:
            print(f"{Y}⚠️  --confidence ignored: CSV has no 'confidence' column{W}")
        else:
            before = len(df)
            df = df[df["confidence"].str.upper().isin(conf_filter)].copy()
            print(f"   Filter confidence={conf_filter}: {len(df)} / {before} rows")

    has_matched = (
        df["matched_act"].str.strip() != ""
        if "matched_act" in df.columns
        else pd.Series([False] * len(df))
    )
    has_candidates = (
        df["candidates"].str.strip() != ""
        if "candidates" in df.columns
        else pd.Series([False] * len(df))
    )
    df_target = df[has_matched | has_candidates].copy()

    print(f"   {len(df_target)} rows assessable (matched_act OR candidates present)")
    if len(df_target) == 0:
        print(f"{R}❌ No rows to assess (need matched_act or candidates){W}")
        sys.exit(1)

    # ── Select n rows ──
    if args.n == 0:
        n = len(df_target)
    else:
        n = min(args.n, len(df_target))
    if n == 0:
        print(f"{R}❌ No rows to assess{W}")
        sys.exit(1)

    if n == len(df_target):
        sampled = df_target
        print(f"\n{B}📋 Assessing ALL {n} rows{W}")
    else:
        sampled = df_target.sample(n=n, random_state=args.seed)
        print(f"\n{B}🎲 Sampled {n} rows for assessment{W}")

    # ── Pré-traitement : doublons resolve (même label+acte, candidats différents) ──
    print(f"\n{B}🔍 Détection des doublons resolve...{W}")
    sampled = preprocess_resolve_dupes(sampled)

    # ── Pré-analyse multi-ref : vérifier légitimité des multi-refs ──
    print(f"\n{B}🔍 Analyse multi-ref (vérification occurrences dans le texte)...{W}")
    sampled, verified_slots = preprocess_multiref_analysis(sampled, acts)

    # ── Multi-reference sibling lookup ──
    # Build label_to_acts AND label_act_slots: for each (label, act),
    # how many occurrence slots can it accommodate?
    label_to_acts: dict[str, list[str]] = {}
    label_act_slots: dict[tuple[str, str], int] = {}
    if "item_label" in df.columns and "matched_act" in df.columns:
        df_with_act = df[df["matched_act"].str.strip() != ""]
        for _, full_row in df_with_act.iterrows():
            lbl = full_row.get("item_label", "")
            act = full_row.get("matched_act", "")
            occ = int(full_row.get("occurrence_count") or 0)
            if lbl and act:
                label_to_acts.setdefault(lbl, []).append(act)
                key = (lbl, act)
                if occ > label_act_slots.get(key, 0):
                    label_act_slots[key] = occ

    # ── Enrich label_act_slots with verified_slots (text analysis) ──
    for key, text_count in verified_slots.items():
        csv_count = label_act_slots.get(key, 1)
        if text_count > csv_count:
            label_act_slots[key] = text_count

    # ── Full scan: verify text mentions for ALL multi-ref labels ──
    print(f"\n{B}🔍 Scan complet des mentions texte pour labels multi-refs...{W}")
    n_slots_raised = 0
    for lbl, act_list in label_to_acts.items():
        if len(act_list) <= 1:
            continue
        for act_id in set(act_list):
            key = (lbl, act_id)
            current_slot = label_act_slots.get(key, 1)
            n_claiming = act_list.count(act_id)
            if n_claiming <= current_slot:
                continue
            act_data = acts.get(act_id)
            if not act_data:
                continue
            text_count = _count_label_mentions_in_act(lbl, act_data.get("text", ""))
            if text_count > current_slot:
                label_act_slots[key] = text_count
                n_slots_raised += 1
    if n_slots_raised:
        print(f"   {Y}Relevé {n_slots_raised} slot(s) grâce au comptage texte{W}")
    else:
        print(f"   {G}Aucun slot à relever.{W}")

    multi_ref_count = sum(1 for v in label_to_acts.values() if len(v) > 1)
    print(f"   {multi_ref_count} labels have multiple references in CSV")

    # ── Split into chunks (one per API key / worker) ──
    n_workers = (
        len(_gemini_clients)
        if _gemini_clients
        else (max(1, args.workers) if LLM_BACKEND in ("ilaas", "vllm") else 1)
    )
    chunks = split_df_multiref_safe(sampled, n_workers)
    print(
        f"\n{B}🚀 Launching {n_workers} parallel worker(s) across {len(chunks)} chunk(s){W}"
    )
    for ci, ch in enumerate(chunks):
        print(f"   Chunk {ci + 1}: {len(ch)} rows")

    # ── Launch threads ──
    results: list[dict] = []
    global_lock = threading.Lock()
    threads = []

    for worker_id, chunk_df in enumerate(chunks):
        t = threading.Thread(
            target=_worker_assess_chunk,
            args=(
                chunk_df,
                acts,
                args.window,
                label_to_acts,
                label_act_slots,
                results,
                global_lock,
                len(sampled),
                worker_id + 1,
            ),
            daemon=True,
        )
        threads.append(t)
        t.start()

    for t in threads:
        t.join()

    print(f"\n{G}✅ All workers done — {len(results)} rows assessed{W}")

    # ── Sort results by row_index to restore original order ──
    results.sort(key=lambda r: r.get("row_index", 0))

    # ── Post-assessment dedup ──
    results = dedup_best_act_collisions(results, acts)

    # ── Dedup citation+mot : même citation+acte+mot → labels différents → conflit ──
    results = dedup_same_citation_same_mot(results, acts)

    # ── FALSE_MULTIREF : flaguer les refs excédentaires (refs > mentions texte) ──
    print(f"\n{B}🏷️  Détection FALSE_MULTIREF (refs > mentions dans le texte)...{W}")
    results = flag_false_multirefs(results, acts, args.csv)

    # ── Global search seulement si demandé ──
    if args.global_search:
        run_global_search(
            results,
            acts,
            args.csv,
            min_quality=args.global_search_min_quality,
            xml_path=args.xml,
        )

    # ── Distribute distinct citations across sibling rows before reporting ──
    results = redistribute_group_citations(results, acts)

    for result in results:
        proposal = result.get("best_act")
        act = acts.get(proposal)
        if not act or (not result.get("unresolved_mode") and result.get("current_is_best")):
            continue
        if _proof_on_page(result, act, result.get("best_citation") or "") is False:
            result["page_review_required"] = True
            result["after_quality"] = (
                1 if result.get("unresolved_mode") else int(result.get("quality") or 1)
            )

    # ── Generate report ──
    report = generate_report(
        results, args.csv, args.xml, n, len(df_target), xml_extra=args.xml_extra or None
    )

    # ── Output ──
    csv_stem = os.path.splitext(os.path.basename(args.csv))[0]
    out_dir = os.path.dirname(args.csv) or "."

    report_path = args.out or os.path.join(out_dir, f"{csv_stem}_assessment.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\n{G}✅ Report: {report_path}{W}")

    if not args.report_only:
        merge_results_into_source_csv(results, args.csv, acts, min_score=args.min_score)

    if args.out_csv:
        write_results_csv(results, args.out_csv)

    print()
    print(report)


if __name__ == "__main__":
    main()
