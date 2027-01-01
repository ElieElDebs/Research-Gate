"""Deterministic loading, filtering and update of the corpus CSV.

Defaults for the ambiguous cases:
- required columns: `title` and `bucket`; every other column is optional;
- delimiter: `,` or `;`, detected from the header (`all.csv` or `articles_selectionnes.csv`);
- `arxiv_id` missing or damaged (Excel turns 2508.13680 into 2508.1368): recovered from
  `url` or `pdf_url`; otherwise the paper is identified by its OpenAlex ID, then by a hash
  of its title, and its PDF is searched through `pdf_url` or OpenAlex;
- empty `cited_by_count`: unknown (None), not zero;
- duplicated papers: the first row wins.
"""

import csv
import io
import logging
import re
from collections.abc import Collection, Iterable
from pathlib import Path

from App.Schemas.paper_extraction import CorpusPaper, PaperExtraction, SourceCsvRow
from App.Tools.io_tools import PipelineError, sha256, write_atomic

log = logging.getLogger("exploratory.corpus")

REQUIRED_COLUMNS = {"title", "bucket"}
SUMMARY_COLUMN = "summary"  # also known by save_records, in workflow 1
_NEW_ID = re.compile(r"(\d{2})(0[1-9]|1[0-2])\.(\d{4,5})(?:v\d+)?")
_OLD_ID = re.compile(r"([a-z\-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?")


def clean_arxiv_id(value: str | None) -> str | None:
    """Returns the arXiv ID without its version, or None if it is not a valid ID."""
    value = (value or "").strip()
    if m := _NEW_ID.fullmatch(value):
        # IDs have 5 digits since January 2015, 4 before
        expected = 5 if int(m[1]) >= 15 else 4
        return f"{m[1]}{m[2]}.{m[3]}" if len(m[3]) == expected else None
    m = _OLD_ID.fullmatch(value)
    return m[1] if m else None


def _id_from_url(url: str | None) -> str | None:
    m = re.search(r"arxiv\.org/(?:abs|pdf)/([^?#\s]+)", url or "")
    return clean_arxiv_id(m[1].removesuffix(".pdf")) if m else None


def _number(value: str | None) -> float | None:
    try:
        return float(value) if value else None
    except ValueError:
        return None


def _integer(value: str | None) -> int | None:
    number = _number(value)
    return None if number is None else int(number)


def _to_paper(raw: dict[str, str | None]) -> CorpusPaper:
    title = " ".join((raw.get("title") or "").split())
    if not title:
        raise ValueError("titre vide")
    arxiv_id = (
        clean_arxiv_id(raw.get("arxiv_id"))
        or _id_from_url(raw.get("url"))
        or _id_from_url(raw.get("pdf_url"))
    )
    openalex_id = raw.get("openalex_id")
    if arxiv_id:
        paper_id = arxiv_id.replace("/", "_")
    elif openalex_id:
        paper_id = "openalex_" + re.sub(r"\W", "", openalex_id.rsplit("/", 1)[-1])
    else:
        paper_id = "title_" + sha256(title.casefold())[:12]
    sims = {
        k.removeprefix("sim_").upper(): _number(v)
        for k, v in raw.items()
        if k.startswith("sim_")
    }
    return CorpusPaper(
        paper_id=paper_id,
        title=title,
        arxiv_id=arxiv_id,
        pdf_url=raw.get("pdf_url"),
        row=SourceCsvRow(
            bucket=(raw.get("bucket") or "").casefold(),
            query=raw.get("query"),
            iteration=_integer(raw.get("iteration")),
            published=raw.get("published"),
            cited_by_count=_integer(raw.get("cited_by_count")),
            max_sim=_number(raw.get("max_sim")),
            rq_similarities={k: v for k, v in sims.items() if v is not None},
            matched_rqs=re.findall(r"[^;,\s]+", raw.get("matched_rqs") or ""),
            openalex_id=openalex_id,
            url=raw.get("url"),
        ),
    )


def load_corpus(path: Path) -> list[CorpusPaper]:
    """Reads the corpus. Unusable rows are logged and skipped.

    Raises:
        PipelineError: If the file or a required column is missing.
    """
    if not path.exists():
        raise PipelineError(f"Corpus introuvable : {path}")
    csv.field_size_limit(10_000_000)
    papers: dict[str, CorpusPaper] = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        header = f.readline()
        f.seek(0)
        delimiter = ";" if header.count(";") > header.count(",") else ","
        reader = csv.DictReader(f, delimiter=delimiter)
        if missing := REQUIRED_COLUMNS - set(reader.fieldnames or []):
            raise PipelineError(f"{path} : colonnes manquantes {sorted(missing)}")
        for raw in reader:
            row = {k: (v or "").strip() or None for k, v in raw.items() if k}
            try:
                paper = _to_paper(row)
            except ValueError as e:
                log.warning("Ligne %d ignorée : %s", reader.line_num, e)
                continue
            if papers.setdefault(paper.paper_id, paper) is not paper:
                log.warning("Doublon ignoré : %s", paper.paper_id)
    return list(papers.values())


def select_papers(
    papers: list[CorpusPaper],
    bucket: str = "candidat",
    queries: Collection[str] = (),
    arxiv_ids: Collection[str] = (),
) -> list[CorpusPaper]:
    """Filters the corpus, most similar papers first. Filters are combined with AND."""
    wanted_queries = {q.strip().casefold() for q in queries}
    wanted_ids = {clean_arxiv_id(i) or i.strip() for i in arxiv_ids}
    selected = [
        p
        for p in papers
        if p.row.bucket == bucket.casefold()
        and (not wanted_queries or (p.row.query or "").casefold() in wanted_queries)
        and (not wanted_ids or wanted_ids & {p.arxiv_id, p.paper_id})
    ]
    return sorted(selected, key=lambda p: -(p.row.max_sim or 0))


def build_summary(paper: PaperExtraction) -> str:
    """Condenses an extraction into one line of text, without any LLM.

    Statements whose quote was not found in the PDF are left out.
    """

    def verified(items: Iterable) -> list:
        return [x for x in items if x.verification.match_type != "not_found"]

    parts = [("TL;DR", paper.tldr)]
    if t := paper.taxonomy:
        parts += [
            ("Interest", f"{t.interest_score}/5"),
            ("RQs", ", ".join(t.rq_alignment)),
            ("Formalism", t.formalism),
            ("LLM role", ", ".join(t.llm_role)),
            ("Evaluation", t.evaluation_maturity),
        ]
    limits = paper.discussion_limits
    parts += [
        (
            "Claims",
            " ".join(f"[{c.type}] {c.statement}" for c in verified(paper.claims)),
        ),
        (
            "Failure modes",
            " ".join(x.statement for x in verified(limits.failure_modes)),
        ),
        ("Open gaps", " ".join(x.statement for x in verified(limits.open_gaps))),
    ]
    return " | ".join(
        f"{name}: {' '.join(text.split())}" for name, text in parts if text
    )


def write_summaries(path: Path, papers: Iterable[PaperExtraction]) -> int:
    """Fills the `summary` column of the corpus, added at the end if it is missing.

    The other cells, the row order and the delimiter do not change. Rows without a usable
    extraction keep their current summary.

    Returns:
        The number of rows with a summary taken from `papers`.

    Raises:
        PipelineError: If the file cannot be replaced, usually because it is open in Excel.
    """
    summaries = {
        p.paper_id: build_summary(p) for p in papers if p.audit.status != "failed"
    }
    csv.field_size_limit(10_000_000)
    with open(path, newline="", encoding="utf-8-sig") as f:
        first = f.readline()
        f.seek(0)
        delimiter = ";" if first.count(";") > first.count(",") else ","
        header, *rows = csv.reader(f, delimiter=delimiter)
    if SUMMARY_COLUMN not in header:
        header.append(SUMMARY_COLUMN)
    column = header.index(SUMMARY_COLUMN)
    n_filled = 0
    for row in rows:
        row += [""] * (len(header) - len(row))
        cells = {k: v.strip() or None for k, v in zip(header, row)}
        try:
            summary = summaries.get(_to_paper(cells).paper_id)
        except ValueError:  # row without a title, ignored by load_corpus too
            continue
        if summary:
            row[column] = summary
            n_filled += 1
    output = io.StringIO(newline="")
    csv.writer(output, delimiter=delimiter).writerows([header, *rows])
    try:
        write_atomic(path, output.getvalue().encode("utf-8-sig"))
    except OSError as e:
        raise PipelineError(
            f"{path} n'a pas pu être mis à jour ({type(e).__name__}) : "
            "ferme-le s'il est ouvert dans Excel, puis relance"
        ) from e
    return n_filled
