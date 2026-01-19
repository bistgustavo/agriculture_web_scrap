# app/rag/web_search.py
from ddgs import DDGS
import httpx
from bs4 import BeautifulSoup
from langdetect import detect
import re

# Agriculture keywords
AGRI_KEYWORDS_NE = [
    "कृषि", "खेती", "बाली", "रोग", "किरा",
    "मल", "सिँचाइ", "पशुपालन", "गाई", "भैंसी",
    "कुखुरा", "माछा", "उत्पादन", "रोकथाम"
]

AGRI_KEYWORDS_EN = [
    "crop", "disease", "pest", "fertilizer",
    "irrigation", "livestock", "cattle",
    "poultry", "goat", "buffalo", "yield",
    "prevention", "management"
]


def is_agriculture_text(text: str, lang: str) -> bool:
    """Check if paragraph contains at least one agriculture keyword."""
    keywords = AGRI_KEYWORDS_NE if lang == "ne" else AGRI_KEYWORDS_EN
    return any(k.lower() in text.lower() for k in keywords)


def is_nepali_text(text: str) -> bool:
    """Detect if text is mostly Nepali."""
    nepali_chars = re.findall(r'[\u0900-\u097F]', text)
    return len(nepali_chars) / max(len(text), 1) > 0.2


async def fetch_page_text(url: str) -> str:
    """Fetch text from a URL (HTML pages only, blog-style)."""
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.get(url)
            soup = BeautifulSoup(r.text, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
                tag.decompose()
            return soup.get_text(separator=" ", strip=True)
    except Exception as e:
        print(f"[fetch_page_text error] {url} -> {e}")
        return ""


def duckduckgo_search(query: str, lang: str, max_results: int = 5):
    """Search DuckDuckGo with agriculture context keywords."""
    context = "कृषि पशुपालन नेपाल" if lang == "ne" else "agriculture animal husbandry Nepal"
    final_query = f"{query} {context}"

    results = []
    with DDGS() as ddgs:
        for r in ddgs.text(final_query, max_results=max_results):
            results.append({
                "title": r.get("title"),
                "href": r.get("href"),
                "body": r.get("body"),
            })
    return results


async def get_web_documents(query: str, lang: str = "ne", max_results: int = 5):
    """Fetch documents, split into paragraphs, filter by language & agri keywords."""
    search_results = duckduckgo_search(query, lang, max_results)
    docs = []

    for r in search_results:
        text = await fetch_page_text(r["href"])
        if not text:
            continue

        paragraphs = [p.strip() for p in text.split("\n") if len(p.strip()) > 50]

        for para in paragraphs:
            # Filter by language
            if lang == "ne" and not is_nepali_text(para):
                continue
            # Filter by agriculture keywords
            if not is_agriculture_text(para, lang):
                continue

            docs.append({
                "text": para[:1000],
                "metadata": {
                    "title": r.get("title"),
                    "url": r.get("href"),
                }
            })

    return docs
