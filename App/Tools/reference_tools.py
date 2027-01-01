"""Resolution of the key references, without any LLM.

The LLM only points at citation markers. The bibliography entry comes from the PDF, and its
metadata from OpenAlex or Crossref. A candidate returned by an API is
accepted only if its title is really printed in the entry.
"""

import logging
import re
from pathlib import Path

from App.Schemas.paper_extraction import KeyReference, ReferenceDraft
from App.Tools.io_tools import PipelineError, RateLimiter, cached_json
from App.Tools.pdf_tools import BibEntry
from App.Tools.verbatim_tools import normalize_text

log = logging.getLogger("exploratory.references")

MIN_TITLE_CHARS = 15  # once normalized; shorter titles match by accident
_ARXIV = re.compile(
    r"(?:arxiv[:\s./]*(?:abs/|pdf/)?|abs/)(\d{4}\.\d{4,5})", re.IGNORECASE
)
_DOI = re.compile(r"\b10\.\d{4,9}/[^\s\"<>]+")


def _norm(text: str) -> str:
    return "".join(c for c in normalize_text(text).text if c.isalnum())


def find_entry(marker: str, entries: list[BibEntry]) -> BibEntry | None:
    """Finds the bibliography entry designated by an in-text citation marker."""
    inner = marker.strip("[]() ")
    if inner.isdigit():
        return next((e for e in entries if e.label == inner), None)
    year = re.search(r"\b(?:19|20)\d{2}[a-z]?\b", marker)
    author = re.search(r"[^\W\d_][^\W\d_'\u2019\-]+", marker)
    if not year or not author:
        return None
    surname = _norm(author[0])
    matches = []
    for entry in entries:
        position = _norm(entry.raw[:200]).find(surname)
        if position != -1 and year[0][:4] in entry.raw:
            # "2023a" first, then the entry whose first author is the closest to the start
            matches.append((year[0] not in entry.raw, position, entry))
    return min(matches, key=lambda m: m[:2])[2] if matches else None


def _title_guesses(raw: str) -> list[str]:
    """Longest sentences of an entry: one of them is usually the title."""
    quoted = re.findall(r"[\u201c\"]([^\u201d\"]{15,300})[\u201d\"]", raw)
    sentences = re.split(r"(?<=[^\sA-Z][.?!:])\s+|\(\d{4}[a-z]?\)[.,]?\s*", raw)
    plausible = [
        s.strip(" .,") for s in sentences if s.count(",") <= 3 and len(s.split()) >= 3
    ]
    return [
        *(q.strip(" .,") for q in quoted),
        *sorted(plausible, key=len, reverse=True),
    ][:2]


class ReferenceResolver:
    def __init__(
        self,
        cache_dir: Path,
        openalex_key: str | None = None,
    ):
        self.cache_dir = cache_dir / "api"
        self.openalex_params = {"api_key": openalex_key} if openalex_key else None
        self.openalex_limiter = RateLimiter(0.2)
        self.crossref_limiter = RateLimiter(0.5)

    # Each source returns candidates: {"title", "doi", "arxiv_id"}

    def _openalex(
        self, params: dict | None = None, doi: str | None = None
    ) -> list[dict]:
        url = "https://api.openalex.org/works" + (f"/doi:{doi}" if doi else "")
        params = {"select": "id,title,doi,locations", **(params or {})}
        data = cached_json(
            self.cache_dir, url, self.openalex_limiter, params, self.openalex_params
        )
        works = [data] if doi and data else (data or {}).get("results", [])
        candidates = []
        for w in works:
            urls = " ".join(
                loc.get("landing_page_url") or "" for loc in w.get("locations") or []
            )
            arxiv = _ARXIV.search(f"{urls} {w.get('doi') or ''}")
            candidates.append(
                {
                    "title": w.get("title"),
                    "doi": (w.get("doi") or "").removeprefix("https://doi.org/")
                    or None,
                    "arxiv_id": arxiv[1] if arxiv else None,
                }
            )
        return candidates

    def _openalex_search(self, raw: str) -> list[dict]:
        candidates = []
        for title in _title_guesses(raw):
            words = " ".join(re.findall(r"\w+", title))
            candidates += self._openalex(
                {"filter": f"title.search:{words}", "per-page": 5}
            )
        return candidates

    def _crossref_search(self, raw: str) -> list[dict]:
        data = cached_json(
            self.cache_dir,
            "https://api.crossref.org/works",
            self.crossref_limiter,
            {"query.bibliographic": raw[:400], "rows": 5, "select": "DOI,title"},
        )
        return [
            {
                "title": (i.get("title") or [None])[0],
                "doi": i.get("DOI"),
                "arxiv_id": None,
            }
            for i in ((data or {}).get("message") or {}).get("items", [])
        ]

    @staticmethod
    def _best(candidates: list[dict], raw: str) -> dict | None:
        """Longest title printed in the entry; identifiers break ties."""
        source = _norm(raw)
        valid = [
            c
            for c in candidates
            if c["title"]
            and len(_norm(c["title"])) >= MIN_TITLE_CHARS
            and _norm(c["title"]) in source
        ]
        return max(
            valid,
            key=lambda c: (
                len(_norm(c["title"])),
                bool(c["arxiv_id"]) + bool(c["doi"]),
            ),
            default=None,
        )

    def resolve(
        self, draft: ReferenceDraft, entries: list[BibEntry]
    ) -> tuple[KeyReference, list[str]]:
        """Resolves one reference. Never raises: API failures are returned as messages."""
        reference = KeyReference(marker=draft.marker, role_in_paper=draft.role_in_paper)
        entry = find_entry(draft.marker, entries)
        if entry is None:
            return reference, []
        raw = reference.raw = entry.raw
        arxiv, doi = _ARXIV.search(raw), _DOI.search(raw)
        reference.arxiv_id = arxiv[1] if arxiv else None
        reference.doi = doi[0].rstrip(".,;)") if doi else None
        if reference.arxiv_id or reference.doi:
            reference.resolved_by = "raw_identifier"

        lookup = reference.doi or (
            f"10.48550/arXiv.{reference.arxiv_id}" if reference.arxiv_id else None
        )
        searches = [
            ("openalex", lambda: self._openalex(doi=lookup) if lookup else []),
            ("openalex", lambda: self._openalex_search(raw)),
            ("crossref", lambda: self._crossref_search(raw)),
        ]
        problems = []
        for source, search in searches:
            try:
                best = self._best(search(), raw)
            except PipelineError as e:
                problems.append(str(e))
                continue
            if best:
                reference.title = best["title"]
                # Identifiers printed in the PDF take precedence
                reference.doi = reference.doi or best["doi"]
                reference.arxiv_id = reference.arxiv_id or best["arxiv_id"]
                reference.resolved_by = source
                return reference, []
        return reference, problems
