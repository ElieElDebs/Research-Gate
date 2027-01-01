"""PDF download, parsing and section-based chunking."""

import logging
import re
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import pymupdf
from pydantic import BaseModel, ValidationError

from App.Schemas.paper_extraction import ChunksSummary, CorpusPaper, Location
from App.Tools.io_tools import (
    PipelineError,
    RateLimiter,
    cached_json,
    http_get,
    sha256,
    write_atomic,
)

log = logging.getLogger("exploratory.pdf")

PARSER_VERSION = "pymupdf-sections-1.0"  # change it whenever the parsing changes
MAX_PDF_BYTES = 80_000_000

Kind = Literal[
    "front_matter",
    "abstract",
    "introduction",
    "related_work",
    "method",
    "experiments",
    "discussion",
    "conclusion",
    "acknowledgments",
    "references",
    "appendix",
    "other",
]

# ---------------------------------------------------------------- Models


class Section(BaseModel):
    title: str
    kind: Kind
    level: int
    char_start: int
    char_end: int = 0


class PageText(BaseModel):
    number: int  # from 1
    raw_text: str  # untouched extraction, to diagnose parsing problems
    char_start: int  # span in ParsedPaper.text
    char_end: int


class BibEntry(BaseModel):
    label: str | None  # "12" for numbered bibliographies
    raw: str


class Chunk(BaseModel):
    paper_id: str
    chunk_id: str
    section: str
    kind: Kind
    pages: list[int]
    char_start: int
    char_end: int
    text: str


class ParsedPaper(BaseModel):
    parser_version: str
    sha256: str
    text: str  # clean text in reading order: chunks and quotes refer to it
    pages: list[PageText]
    sections: list[Section]
    references: list[BibEntry]
    warnings: list[str]

    def locate(self, position: int, chunks: list[Chunk]) -> Location:
        """Finds the page, section and chunk of a position in the text."""
        page = next((p.number for p in self.pages if position < p.char_end), None)
        section = next((s for s in self.sections if position < s.char_end), None)
        chunk = next((c for c in chunks if c.char_start <= position < c.char_end), None)
        return Location(
            section=section.title if section else None,
            page=page,
            chunk_id=chunk.chunk_id if chunk else None,
            verified=True,
        )


# ---------------------------------------------------------------- Download


class PdfDownloader:
    """Downloads PDFs: local cache, arXiv, arXiv mirror, CSV link, then OpenAlex."""

    def __init__(
        self, cache_dir: Path, arxiv_delay: float = 3.0, api_key: str | None = None
    ):
        self.pdf_dir = cache_dir / "pdf"
        self.api_dir = cache_dir / "api"
        self.api_key = api_key
        self.arxiv_limiter = RateLimiter(arxiv_delay)  # arXiv asks for 3 s
        self.other_limiter = RateLimiter(1.0)

    def _open_access_url(self, paper: CorpusPaper) -> str | None:
        if not paper.row.openalex_id:
            return None
        work_id = paper.row.openalex_id.rsplit("/", 1)[-1]
        work = cached_json(
            self.api_dir,
            f"https://api.openalex.org/works/{work_id}",
            self.other_limiter,
            {"select": "best_oa_location"},
            {"api_key": self.api_key} if self.api_key else None,
        )
        return ((work or {}).get("best_oa_location") or {}).get("pdf_url")

    def fetch(self, paper: CorpusPaper) -> tuple[Path, str, int]:
        """Returns `(path, source, retries)`; source is "cache" or a host name.

        Raises:
            PipelineError: If no source returned a valid PDF.
        """
        path = self.pdf_dir / f"{paper.paper_id}.pdf"
        if path.exists() and path.stat().st_size > 0:
            return path, "cache", 0
        sources = []
        if paper.arxiv_id:
            sources += [
                lambda: f"https://arxiv.org/pdf/{paper.arxiv_id}",
                lambda: f"https://export.arxiv.org/pdf/{paper.arxiv_id}",
            ]
        if paper.pdf_url and not (paper.arxiv_id and "arxiv.org" in paper.pdf_url):
            sources.append(lambda: paper.pdf_url)
        sources.append(lambda: self._open_access_url(paper))

        failures, retries = [], 0
        for get_url in sources:
            try:
                url = get_url()
                if not url or not url.startswith(("https://", "http://")):
                    continue
                host = url.split("/")[2]
                limiter = (
                    self.arxiv_limiter if "arxiv.org" in host else self.other_limiter
                )
                response, n = http_get(url, limiter, timeout=90)
                retries += n
                if not response.ok:
                    failures.append(f"{host} : HTTP {response.status_code}")
                elif b"%PDF-" not in response.content[:1024]:
                    failures.append(f"{host} : la réponse n'est pas un PDF")
                elif len(response.content) > MAX_PDF_BYTES:
                    failures.append(f"{host} : PDF trop volumineux")
                else:
                    write_atomic(path, response.content)
                    return path, host, retries
            except PipelineError as e:
                failures.append(str(e))
        raise PipelineError(
            "PDF indisponible : " + (" | ".join(failures) or "aucun lien")
        )


# ---------------------------------------------------------------- Lines and reading order


@dataclass(frozen=True)
class _Line:
    page: int
    block: int
    column: int
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    size: float
    bold: bool


def _order_blocks(blocks: list[dict], width: float) -> list[tuple[dict, int]]:
    """Orders the blocks for reading: on two-column pages, left column then right one.

    A block spanning both columns (title, wide table) separates what is above and below.
    """
    middle, tolerance = width / 2, width * 0.02

    def side(block: dict) -> int:
        if block["bbox"][2] <= middle + tolerance:
            return 0
        return 1 if block["bbox"][0] >= middle - tolerance else 2

    sizes = [0, 0, 0]
    for b in blocks:
        sizes[side(b)] += sum(len(s["text"]) for ln in b["lines"] for s in ln["spans"])
    total = sum(sizes) or 1
    if min(sizes[0], sizes[1]) / total < 0.15 or sizes[2] / total > 0.5:
        return [(b, 0) for b in blocks]  # one column: the order of the PDF is right
    ordered, columns = [], ([], [])
    for b in sorted(blocks, key=lambda b: b["bbox"][1]):
        if side(b) < 2:
            columns[side(b)].append((b, side(b)))
            continue
        ordered += columns[0] + columns[1] + [(b, 0)]
        columns = ([], [])
    return ordered + columns[0] + columns[1]


def _page_lines(page: pymupdf.Page) -> list[_Line]:
    flags = pymupdf.TEXT_PRESERVE_LIGATURES | pymupdf.TEXT_PRESERVE_WHITESPACE
    blocks = [b for b in page.get_text("dict", flags=flags)["blocks"] if b.get("lines")]
    lines: list[_Line] = []
    for block_number, (block, column) in enumerate(
        _order_blocks(blocks, page.rect.width)
    ):
        for raw in block["lines"]:
            if abs(raw["dir"][0]) < 0.9:  # rotated text, such as the arXiv stamp
                continue
            spans = [s for s in raw["spans"] if s["text"].strip()]
            if not spans:
                continue
            main = max(spans, key=lambda s: len(s["text"]))
            font = main["font"].lower()
            line = _Line(
                page.number + 1,
                block_number,
                column,
                *raw["bbox"],
                " ".join("".join(s["text"] for s in raw["spans"]).split()),
                round(main["size"], 1),
                bool(main["flags"] & 16)
                or any(k in font for k in ("bold", "medi", "cmbx")),
            )
            last = lines[-1] if lines else None
            if (  # "3" and "Method" are often two lines printed side by side
                last
                and last.block == block_number
                and abs(last.y1 - line.y1) < 0.4 * line.size
                and line.x0 >= last.x1 - 1
            ):
                longest = max(last, line, key=lambda ln: len(ln.text))
                lines[-1] = replace(
                    longest, x0=last.x0, x1=line.x1, text=f"{last.text} {line.text}"
                )
            else:
                lines.append(line)
    return lines


def _remove_running_text(
    pages: list[list[_Line]], heights: list[float]
) -> list[list[_Line]]:
    """Removes page numbers, and headers and footers repeated across pages."""

    def key(line: _Line) -> str:
        return "".join(c for c in line.text.casefold() if c.isalpha())

    def in_margin(line: _Line, height: float) -> bool:
        return line.y1 < 0.09 * height or line.y0 > 0.91 * height

    counts = Counter(
        k
        for lines, h in zip(pages, heights)
        for k in {key(ln) for ln in lines if in_margin(ln, h)}
    )
    threshold = max(3, 0.3 * len(pages))
    return [
        [
            ln
            for ln in lines
            if not in_margin(ln, h) or (key(ln) and counts[key(ln)] < threshold)
        ]
        for lines, h in zip(pages, heights)
    ]


# ---------------------------------------------------------------- Headings

_EXACT_TITLES: dict[str, Kind] = {
    "abstract": "abstract",
    "introduction": "introduction",
    "related work": "related_work",
    "related works": "related_work",
    "background": "related_work",
    "method": "method",
    "methods": "method",
    "methodology": "method",
    "approach": "method",
    "experiments": "experiments",
    "evaluation": "experiments",
    "results": "experiments",
    "discussion": "discussion",
    "limitations": "discussion",
    "future work": "discussion",
    "conclusion": "conclusion",
    "conclusions": "conclusion",
    "acknowledgments": "acknowledgments",
    "acknowledgements": "acknowledgments",
    "acknowledgment": "acknowledgments",
    "acknowledgement": "acknowledgments",
    "references": "references",
    "bibliography": "references",
    "appendix": "appendix",
    "appendices": "appendix",
    "supplementary material": "appendix",
}
_KEYWORDS: list[tuple[Kind, tuple[str, ...]]] = [
    ("introduction", ("introduction",)),
    ("related_work", ("related work", "background", "preliminar", "literature")),
    ("conclusion", ("conclu",)),
    ("discussion", ("limitation", "discussion", "future", "threats to", "impact", "ethic")),
    ("experiments", ("experiment", "evaluat", "result", "ablation", "benchmark", "case stud", "empirical")),
    ("method", ("method", "approach", "framework", "architecture", "algorithm", "system", "design", "implementation", "formal", "model")),
]  # fmt: skip
_NUMBERED = re.compile(r"((?:\d{1,2}|[A-Z]|[IVX]{1,5})(?:\.\d{1,2}){0,3})\.?\s+(\S.*)")
_ROMAN = {
    r: i
    for i, r in enumerate(
        "I II III IV V VI VII VIII IX X XI XII XIII XIV XV".split(), 1
    )
}


def _compact(text: str) -> str:
    return "".join(c for c in text.casefold() if c.isalnum())


class _HeadingDetector:
    """Recognizes headings from the PDF outline, their style and their numbering.

    The numbering must follow the previous heading, which excludes list items, table cells
    and equations.
    """

    def __init__(self, body_size: float, outline: list[list]):
        self.body_size = body_size
        self.outline = {
            (_compact(title), page): level for level, title, page, *_ in outline
        }
        # A real outline is more reliable than the numbering heuristic
        self.trust_outline = sum(level == 1 for level, *_ in outline) >= 3
        self.last = 0
        self.roman = False
        self.after_references = False

    def _outline_level(self, *candidates: str, page: int) -> int | None:
        for text in candidates:
            for p in (page, page - 1, page + 1):
                if level := self.outline.get((_compact(text), p)):
                    return level
        # A long title is printed on several lines: compare its beginning
        start = _compact(candidates[-1])
        if len(start) >= 12:
            for (title, p), level in self.outline.items():
                if p == page and title.startswith(start):
                    return level
        return None

    def _numbering_level(self, number: str) -> int | None:
        """Level of a number if it follows the previous heading, otherwise None."""
        head, *rest = number.split(".")
        if head.isdigit():
            if self.roman:
                return None
            value = int(head)
            if rest:
                return 1 + len(rest) if value == self.last else None
            return 1 if value == self.last + 1 else None
        if head in _ROMAN and not rest and _ROMAN[head] == self.last + 1:
            if self.roman or self.last == 0:
                self.roman = True
                return 1
        if len(head) == 1:
            if self.after_references:
                return 1 + len(rest)  # appendix "A", "A.1"
            return 2 if self.roman else None
        return None

    def detect(self, line: _Line) -> tuple[str, Kind | None, int] | None:
        """Returns `(title, kind, level)` for a heading; kind None: inherited or other."""
        text = line.text.strip()
        if not 3 <= len(text) <= 120:
            return None
        m = _NUMBERED.fullmatch(text)
        number, title = (m[1], m[2]) if m else (None, text)
        if not any(c.isalpha() for c in title):
            return None
        name = title.casefold().strip(" .:")
        exact = _EXACT_TITLES.get(name)
        styled = line.bold or line.size >= 1.08 * self.body_size or title.isupper()
        level = (
            self._outline_level(text, title, page=line.page)
            if styled or number
            else None
        )
        if level is None and exact and (styled or number):
            level = 1 if not number else 1 + number.count(".")
        if (
            not self.trust_outline
            and number
            and styled
            and title[0].isupper()
            and not title.endswith((".", ","))
        ):
            level = level or self._numbering_level(number)
        if level is None:
            return None
        if number and number.isdigit() and level == 1:
            self.last = int(number)
        elif number in _ROMAN and self.roman and level == 1:
            self.last = _ROMAN[number]

        kind = exact or next(
            (k for k, words in _KEYWORDS if any(w in name for w in words)), None
        )
        if name.startswith("appendi"):
            kind = "appendix"
        if self.after_references and kind not in ("references", "acknowledgments"):
            kind = "appendix"
        if kind in ("references", "appendix"):
            self.after_references = True
        return text, kind, level


# ---------------------------------------------------------------- Bibliography


def _join_lines(lines: list[str]) -> str:
    joined = ""
    for text in lines:
        if joined.endswith("-") and text[:1].islower():
            joined = joined[:-1] + text
        else:
            joined = f"{joined} {text}".strip()
    return joined


def _split_references(lines: list[_Line]) -> list[BibEntry]:
    """Splits the bibliography: by numbers, then hanging indents, then paragraphs."""
    if not lines:
        return []
    for pattern in (r"\[(\d{1,3})\]\s*(.*)", r"(\d{1,3})\.\s+(.*)"):
        groups: list[tuple[str, list[str]]] = []
        for line in lines:
            m = re.fullmatch(pattern, line.text)
            if m and int(m[1]) == len(groups) + 1:  # numbers must follow each other
                groups.append((m[1], [m[2]]))
            elif groups:
                groups[-1][1].append(line.text)
        if len(groups) >= 3:
            return [BibEntry(label=n, raw=_join_lines(t)) for n, t in groups]

    left: dict[tuple[int, int], float] = {}
    for line in lines:
        k = (line.page, line.column)
        left[k] = min(left.get(k, line.x0), line.x0)
    indented = [4 < ln.x0 - left[ln.page, ln.column] < 40 for ln in lines]
    hanging = sum(indented) >= 0.25 * len(lines)
    entries: list[list[str]] = []
    previous = None
    for line, is_indented in zip(lines, indented):
        block = (line.page, line.block)
        if not entries or (not is_indented if hanging else block != previous):
            entries.append([])
        entries[-1].append(line.text)
        previous = block
    return [BibEntry(label=None, raw=_join_lines(e)) for e in entries]


# ---------------------------------------------------------------- Parsing


def parse_pdf(data: bytes) -> ParsedPaper:
    """Extracts the text in reading order, with its sections and bibliography.

    Raises:
        PipelineError: If the PDF is corrupted, encrypted or has no text layer.
    """
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass:
                raise PipelineError("PDF protégé par mot de passe")
            pages = [_page_lines(page) for page in doc]
            raw_pages = [page.get_text("text") for page in doc]
            heights = [page.rect.height for page in doc]
            outline = doc.get_toc()
    except PipelineError:
        raise
    except Exception as e:  # PyMuPDF raises several unrelated exception types
        raise PipelineError(f"PDF illisible : {type(e).__name__}") from e
    if sum(map(len, raw_pages)) < 200 * max(1, len(raw_pages)):
        raise PipelineError("PDF sans texte exploitable (scan ?)")

    pages = _remove_running_text(pages, heights)
    sizes: Counter[float] = Counter()
    for lines in pages:
        for line in lines:
            sizes[line.size] += len(line.text)
    detector = _HeadingDetector(sizes.most_common(1)[0][0], outline)

    parts: list[str] = []
    length = 0
    page_spans: list[PageText] = []
    sections = [
        Section(title="Front matter", kind="front_matter", level=1, char_start=0)
    ]
    parents: dict[int, Kind] = {}
    reference_lines: list[_Line] = []
    previous_block = None

    def append(text: str) -> None:
        nonlocal length
        parts.append(text)
        length += len(text)

    for page_number, (lines, raw_text) in enumerate(zip(pages, raw_pages), 1):
        page_start = length
        for line in lines:
            block = (line.page, line.block)
            body = line.text
            heading = detector.detect(line)
            # "Abstract—We propose ..." on a single line
            run_in = re.match(
                r"(Abstract|ABSTRACT)\s*[\u2014\u2013:.\-]\s*(?=\S)", body
            )
            if heading is None and run_in and page_number <= 2:
                heading, body = ("Abstract", "abstract", 1), body[run_in.end() :]
                in_heading_only = False
            else:
                in_heading_only = heading is not None
            if length:
                append("\n\n" if block != previous_block or heading else "\n")
            previous_block = block
            if heading:
                title, kind, level = heading
                if kind is None:  # a subsection inherits from its closest parent
                    kind = next(
                        (
                            parents[lv]
                            for lv in range(level - 1, 0, -1)
                            if lv in parents
                        ),
                        "other",
                    )
                parents = {lv: k for lv, k in parents.items() if lv < level} | {
                    level: kind
                }
                sections[-1].char_end = length
                sections.append(
                    Section(title=title, kind=kind, level=level, char_start=length)
                )
                if in_heading_only:
                    previous_block = None  # the body starts a new paragraph
            elif sections[-1].kind == "references":
                reference_lines.append(line)
            append(body)
        page_spans.append(
            PageText(
                number=page_number,
                raw_text=raw_text,
                char_start=page_start,
                char_end=length,
            )
        )
    sections[-1].char_end = length
    sections = [s for s in sections if s.char_end > s.char_start]

    references = _split_references(reference_lines)
    kinds = {s.kind for s in sections}
    warnings = [
        f"section_not_detected:{k}"
        for k in ("abstract", "introduction", "conclusion", "references")
        if k not in kinds
    ]
    return ParsedPaper(
        parser_version=PARSER_VERSION,
        sha256=sha256(data),
        text="".join(parts),
        pages=page_spans,
        sections=sections,
        references=references,
        warnings=warnings,
    )


def load_or_parse(path: Path, cache_dir: Path) -> tuple[ParsedPaper, bool]:
    """Parses a PDF, or reads the cached result for the same file and parser version.

    A corrupted PDF is removed from the cache, so that the next run downloads it again.
    """
    data = path.read_bytes()
    cached = cache_dir / "parsed" / f"{sha256(data)}_{PARSER_VERSION}.json"
    if cached.exists():
        try:
            return ParsedPaper.model_validate_json(cached.read_bytes()), True
        except ValidationError:
            log.warning("Cache de parsing invalide, nouveau parsing : %s", cached.name)
    try:
        parsed = parse_pdf(data)
    except PipelineError:
        path.unlink(missing_ok=True)
        raise
    write_atomic(cached, parsed.model_dump_json())
    return parsed, False


# ---------------------------------------------------------------- Chunking


def chunk_paper(
    paper_id: str, parsed: ParsedPaper, max_chars: int = 5000
) -> list[Chunk]:
    """Groups whole paragraphs into chunks that never cross a section boundary.

    A paragraph is only cut, at the end of a sentence, if it exceeds `max_chars` alone.
    For every chunk, `parsed.text[char_start:char_end] == text`. The bibliography and the
    acknowledgments are left out; appendices are kept, identified by their `kind`.
    """
    chunks = []
    for number, section in enumerate(parsed.sections):
        if section.kind in ("references", "acknowledgments"):
            continue
        spans: list[tuple[int, int]] = []
        start = section.char_start
        while start < section.char_end:
            cut = parsed.text.find("\n\n", start, section.char_end)
            end = section.char_end if cut == -1 else cut
            while end - start > max_chars:
                window = parsed.text[start : start + max_chars]
                best = max(window.rfind(". "), window.rfind(".\n")) + 1
                if best < max_chars // 2:
                    best = max(window.rfind(" "), window.rfind("\n")) + 1 or max_chars
                spans.append((start, start + best))
                start += best
            if end > start:
                spans.append((start, end))
            start = end + 2
        groups: list[list[int]] = []
        for s, e in spans:
            if groups and e - groups[-1][0] <= max_chars:
                groups[-1][1] = e
            else:
                groups.append([s, e])
        for k, (s, e) in enumerate(groups):
            text = parsed.text[s:e]
            if not text.strip():
                continue
            chunks.append(
                Chunk(
                    paper_id=paper_id,
                    chunk_id=f"s{number:02d}c{k:02d}",
                    section=section.title,
                    kind=section.kind,
                    pages=[
                        p.number
                        for p in parsed.pages
                        if p.char_start < e and s < p.char_end
                    ],
                    char_start=s,
                    char_end=e,
                    text=text,
                )
            )
    return chunks


def summarize_chunks(parsed: ParsedPaper, chunks: list[Chunk]) -> ChunksSummary:
    return ChunksSummary(
        n_chunks=len(chunks),
        n_pages=len(parsed.pages),
        n_references=len(parsed.references),
        sections=[s.title for s in parsed.sections],
        section_kinds=list(dict.fromkeys(s.kind for s in parsed.sections)),
        n_chars=len(parsed.text),
    )


def build_context(
    chunks: list[Chunk], kinds: set[str] | None = None, max_chars: int = 100_000
) -> tuple[str, int]:
    """Formats the chunks for a prompt, in reading order, without the appendices.

    Args:
        kinds: Section kinds to keep, or None for the whole body. If fewer than two
            chunks match (undetected structure), the whole body is used.
        max_chars: Budget. Beyond it, the least informative sections are dropped first.

    Returns:
        A tuple `(context, number of dropped chunks)`.
    """
    body = [c for c in chunks if c.kind != "appendix"] or chunks
    selected = [c for c in body if kinds is None or c.kind in kinds]
    if len(selected) < 2:
        selected = body
    last = ("related_work", "front_matter", "other")
    kept, used = set(), 0
    for c in sorted(
        selected, key=lambda c: last.index(c.kind) + 1 if c.kind in last else 0
    ):
        if used + len(c.text) <= max_chars:
            kept.add(c.chunk_id)
            used += len(c.text)
    context = "\n\n".join(
        f'<chunk id="{c.chunk_id}" section="{c.section.replace(chr(34), "")}" '
        f'pages="{"-".join(map(str, dict.fromkeys((c.pages[0], c.pages[-1]))))}">\n{c.text}\n</chunk>'
        for c in selected
        if c.chunk_id in kept
    )
    return context, len(selected) - len(kept)
