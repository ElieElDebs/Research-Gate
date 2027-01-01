"""Helper functions used by the steps of llamaindex_workflow.ipynb.

The functions originate from workload.ipynb. They cover arXiv search, OpenAlex
enrichment, scoring against research questions (RQs), filter expansion and export.
"""

import csv
import json
import random
import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import requests
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    HashingVectorizer,
    TfidfVectorizer,
)

from Configuration.config import get_config_file

# ---------------------------------------------------------------- Type aliases

Record = dict[str, Any]  # one article and its metadata
Embedder = Callable[
    [Sequence[str]], np.ndarray
]  # texts -> (n_texts, n_features) matrix

# ---------------------------------------------------------------- Configuration

CATEGORIES = (
    get_config_file().get("filters", {}).get("arxiv_categories", ["cs.AI", "cs.CL"])
)

# Anti-drift core: list of groups. OR within a group, AND between groups.
CORE_ANCHORS = (
    get_config_file().get("filters", {}).get("core_anchors", [["agent", "agents"]])
)

# Initial thresholds, NOT calibrated. The two backends use different similarity scales.
DEFAULT_THRESHOLDS = get_config_file().get("filters", {}).get("embeding_thresholds", {})

# Any n-gram containing one of these words is discarded
BLOCKLIST = (
    get_config_file().get("filters", {}).get("blocklist", "papers papers work").split()
)

# ---------------------------------------------------------------- Text utilities


def normalize(text: str) -> str:
    """Normalizes a text for comparison purposes.

    The text is lowercased, punctuation is removed and simple plurals are stripped.

    Args:
        text: Raw text to normalize.

    Returns:
        The normalized tokens joined by single spaces.
    """
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return " ".join(
        t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t
        for t in tokens
    )


def contains_phrase(long: str, short: str) -> bool:
    """Checks whether a phrase appears as whole words in a longer text.

    Args:
        long: Text to search in, already normalized.
        short: Phrase to look for, already normalized.

    Returns:
        True if `short` appears as whole words in `long`, False otherwise.
    """
    return f" {short} " in f" {long} "


BLOCKED = {normalize(w) for w in BLOCKLIST}


def extract_ngrams(text: str, ngram_range: tuple[int, int] = (1, 3)) -> list[str]:
    """Extracts contiguous n-grams without crossing punctuation.

    Stop words are filtered AFTER the n-grams are built: otherwise "chain of thought"
    would become "chain thought", a phrase that cannot be found on arXiv.

    Args:
        text: Text to extract the n-grams from.
        ngram_range: Minimum and maximum n-gram sizes, both inclusive.

    Returns:
        The lowercased n-grams, duplicates included.
    """
    ngrams = []
    for segment in re.split(r"[.,;:!?()\[\]\"]+", text.lower()):
        tokens = re.findall(r"[a-z][a-z0-9\-]*[a-z0-9]", segment)
        for n in range(ngram_range[0], ngram_range[1] + 1):
            for i in range(len(tokens) - n + 1):
                gram = tokens[i : i + n]
                if gram[0] in ENGLISH_STOP_WORDS or gram[-1] in ENGLISH_STOP_WORDS:
                    continue
                if any(t in ENGLISH_STOP_WORDS and t != "of" for t in gram[1:-1]):
                    continue
                if any(normalize(t) in BLOCKED for t in gram) or (
                    n == 1 and len(gram[0]) < 4
                ):
                    continue
                ngrams.append(" ".join(gram))
    return ngrams


# ---------------------------------------------------------------- 1-2. arXiv search + anchoring


def build_query(
    filter_term: str,
    anchors: Sequence[Sequence[str]] = CORE_ANCHORS,
    categories: Sequence[str] = CATEGORIES,
    date_from: str = "202001010000",
) -> str:
    """Builds an arXiv query of the form (core) AND filter AND categories AND date.

    Args:
        filter_term: Phrase that must appear in the abstract.
        anchors: Groups of anchor terms, combined with OR within a group and AND
            between groups.
        categories: arXiv categories to search in, combined with OR.
        date_from: Earliest submission date, in YYYYMMDDHHMM format.

    Returns:
        The query string in arXiv API syntax.
    """
    parts = ["(" + " OR ".join(f'abs:"{a}"' for a in group) + ")" for group in anchors]
    parts.append(f'abs:"{filter_term}"')
    parts.append("(" + " OR ".join(f"cat:{c}" for c in categories) + ")")
    parts.append(f"submittedDate:[{date_from} TO 209912312359]")
    return " AND ".join(parts)


def fetch_arxiv_abstracts(
    filters: Iterable[str],
    anchors: Sequence[Sequence[str]] = CORE_ANCHORS,
    max_per_filter: int = 20,
    page_size: int = 50,
    date_from: str = "202001010000",
    offset: int = 0,
) -> tuple[list[Record], list[str]]:
    """Fetches arXiv articles for each filter term.

    One query is sent per filter, to keep track of which term returned which article.
    A failed query is reported on stdout and does not stop the remaining ones.

    Args:
        filters: Filter terms to query.
        anchors: Groups of anchor terms, see `build_query`.
        max_per_filter: Maximum number of articles fetched per filter.
        page_size: Number of results requested per API page.
        date_from: Earliest submission date, in YYYYMMDDHHMM format.
        offset: Number of leading results to skip for each filter.

    Returns:
        A tuple `(records, failed_filters)`. There is one record per result, with the
        keys `query`, `arxiv_id`, `title`, `abstract`, `published`, `url` and
        `pdf_url`. An article returned by several filters appears several times.
        `failed_filters` lists the filters whose query raised an error.
    """
    import arxiv  # local import: the dry_run works without the library

    client = arxiv.Client(page_size=page_size, delay_seconds=3, num_retries=5)
    records, failed = [], []
    for term in filters:
        search = arxiv.Search(
            query=build_query(term, anchors, date_from=date_from),
            max_results=offset + max_per_filter,  # the library counts the offset in
            sort_by=arxiv.SortCriterion.Relevance,
        )
        n_before = len(records)
        try:
            for r in client.results(search, offset=offset):
                arxiv_id = re.sub(r"v\d+$", "", r.get_short_id())
                records.append(
                    {
                        "query": term,
                        "arxiv_id": arxiv_id,
                        "title": " ".join(r.title.split()),
                        "abstract": " ".join(r.summary.split()),
                        "published": r.published.date().isoformat(),
                        "url": f"https://arxiv.org/abs/{arxiv_id}",
                        "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}",
                    }
                )
        except Exception as e:  # a failed query must not stop the loop
            failed.append(term)
            print(f"  [ERREUR] '{term}' : {e}")
        print(f"  {len(records) - n_before:3d} articles | {term}")
    return records, failed


def deduplicate(
    records: Iterable[Record],
    seen_ids: Iterable[str] = (),
    seen_titles: Iterable[str] = (),
) -> list[Record]:
    """Removes duplicates, including articles that were already seen.

    Two articles are duplicates if they share the same arXiv ID or normalized title.

    Args:
        records: Articles to deduplicate.
        seen_ids: arXiv IDs already seen.
        seen_titles: Titles already seen, normalized with `normalize`.

    Returns:
        The unique records, in their original order.
    """
    ids, titles, unique = set(seen_ids), set(seen_titles), []
    for r in records:
        title = normalize(r["title"])
        if r["arxiv_id"] in ids or title in titles:
            continue
        ids.add(r["arxiv_id"])
        titles.add(title)
        unique.append(r)
    return unique


# ---------------------------------------------------------------- OpenAlex citations and publication info

OPENALEX_URL = "https://api.openalex.org/works"
PUBLICATION_FIELDS = ["type", "source", "publisher", "institutions"]


def search_openalex_titles(
    titles: Iterable[str], api_key: str | None = None
) -> list[dict[str, Any]]:
    """Searches several titles in a single OpenAlex query (OR between exact phrases).

    Server errors (HTTP 5xx) are retried, up to three attempts in total.

    Args:
        titles: Article titles to search for.
        api_key: Optional OpenAlex API key.

    Returns:
        The matching OpenAlex works, as returned by the API (first page only).

    Raises:
        RuntimeError: If OpenAlex responds with an HTTP error status.
        requests.RequestException: If the request itself fails (network, timeout).
    """
    clean = [" ".join(re.findall(r"\w+", t.lower())) for t in titles]
    params = {
        "filter": "title.search:" + "|".join(f'"{t}"' for t in clean),
        "select": "id,title,cited_by_count,publication_date,type,primary_location,authorships",
        "per-page": 100,
    }
    if api_key:
        params["api_key"] = api_key
    for attempt in range(3):
        resp = requests.get(OPENALEX_URL, params=params, timeout=60)
        if resp.status_code < 500:
            break
        time.sleep(2 * (attempt + 1))
    if not resp.ok:  # no raise_for_status: its message would contain the API key
        raise RuntimeError(f"OpenAlex HTTP {resp.status_code} : {resp.text[:200]}")
    return resp.json()["results"]


def get_publication_info(work: Mapping[str, Any]) -> dict[str, str | None]:
    """Extracts the publication details of an OpenAlex work.

    Args:
        work: Work object returned by the OpenAlex API.

    Returns:
        A dictionary with the keys listed in `PUBLICATION_FIELDS`. Missing values are None.
    """
    source = (work.get("primary_location") or {}).get("source") or {}
    names = [
        i["display_name"]
        for a in work.get("authorships") or []
        for i in a.get("institutions") or []
        if i.get("display_name")
    ]
    return {
        "type": work.get("type"),
        "source": source.get("display_name"),
        "publisher": source.get("host_organization_name"),
        # " | " because a name may contain a comma; dict.fromkeys removes duplicates
        "institutions": " | ".join(dict.fromkeys(names)) or None,
    }


def add_citation_counts(
    records: Iterable[Record],
    api_key: str | None = None,
    batch_size: int = 25,
    max_year_gap: int = 3,
) -> list[Record]:
    """Adds OpenAlex citation counts and publication details, matched by title.

    If several works match (preprint and published version), the most cited one is kept.
    If a request fails, the enrichment stops and the remaining articles keep None values.

    Args:
        records: Articles to enrich. They are not modified.
        api_key: Optional OpenAlex API key.
        batch_size: Number of titles searched per request.
        max_year_gap: Maximum gap in years between the arXiv and OpenAlex publication
            dates, used to discard unrelated works with the same title.

    Returns:
        Copies of the records with `cited_by_count`, `openalex_id` and the
        `PUBLICATION_FIELDS` added. `cited_by_count` is None if the article was not
        found, which is not the same as 0 citations.
    """
    empty = dict.fromkeys(["cited_by_count", "openalex_id", *PUBLICATION_FIELDS])
    records = [{**r, **empty} for r in records]
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        try:
            works = search_openalex_titles([r["title"] for r in batch], api_key)
        except (requests.RequestException, RuntimeError) as e:
            # only type(e) for requests: its message may contain the URL, hence the key
            print(
                f"  [ERREUR] {e if isinstance(e, RuntimeError) else type(e).__name__}"
            )
            print(
                f"  Citations interrompues : {len(records) - start} articles non interrogés"
            )
            break
        by_title = {}
        for w in works:
            by_title.setdefault(normalize(w["title"] or ""), []).append(w)
        for r in batch:
            matches = by_title.get(normalize(r["title"]), [])
            if r.get("published"):  # discards same-title works from another period
                year = int(r["published"][:4])
                matches = [
                    w
                    for w in matches
                    if w["publication_date"]
                    and abs(int(w["publication_date"][:4]) - year) <= max_year_gap
                ]
            if matches:
                best = max(matches, key=lambda w: w["cited_by_count"])
                r["cited_by_count"] = best["cited_by_count"]
                r["openalex_id"] = best["id"]
                r.update(get_publication_info(best))
        time.sleep(0.2)
    found = sum(r["cited_by_count"] is not None for r in records)
    print(f"Citations OpenAlex : {found}/{len(records)} articles trouvés")
    return records


def add_published_dates(
    records: Sequence[Record], batch_size: int = 100
) -> list[Record]:
    """Fills in the arXiv publication date of the articles that do not have one yet.

    Args:
        records: Articles to complete. They are not modified.
        batch_size: Number of arXiv IDs requested per query.

    Returns:
        Copies of the records with `published` in ISO format, or None if the date
        was not found.
    """
    import arxiv

    missing = [r["arxiv_id"] for r in records if not r.get("published")]
    client = arxiv.Client(page_size=batch_size, delay_seconds=3, num_retries=5)
    dates = {}
    for start in range(0, len(missing), batch_size):
        ids = missing[start : start + batch_size]
        for a in client.results(arxiv.Search(id_list=ids, max_results=len(ids))):
            dates[re.sub(r"v\d+$", "", a.get_short_id())] = (
                a.published.date().isoformat()
            )
    print(f"Dates arXiv : {len(dates)}/{len(missing)} complétées")
    return [
        {**r, "published": r.get("published") or dates.get(r["arxiv_id"])}
        for r in records
    ]


# ---------------------------------------------------------------- 3. Multi-RQ scoring


def make_embedder(
    model_name: str = "all-MiniLM-L6-v2", use_sbert: bool = True
) -> tuple[Embedder, str]:
    """Creates the embedding function.

    Falls back to a hashing backend, which only captures lexical similarity, if
    sentence-transformers or its model cannot be loaded.

    Args:
        model_name: Name of the sentence-transformers model.
        use_sbert: Whether to try sentence-transformers before the hashing backend.

    Returns:
        A tuple `(embed, backend)`, where `embed` maps texts to L2-normalized vectors
        and `backend` is "sbert" or "hashing" (a key of `DEFAULT_THRESHOLDS`).
    """
    if use_sbert:
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name)
            return (
                lambda texts: np.asarray(
                    model.encode(list(texts), normalize_embeddings=True)
                ),
                "sbert",
            )
        except Exception as e:
            print(f"[FALLBACK] sentence-transformers indisponible ({e})")
    print(
        "[INFO] Backend 'hashing' : similarité lexicale (mots communs), pas sémantique"
    )
    vec = HashingVectorizer(
        n_features=2**14, stop_words="english", alternate_sign=False
    )
    return (lambda texts: vec.transform(texts).toarray()), "hashing"


def assign_bucket(max_sim: float, t_candidat: float, t_potentiel: float) -> str:
    """Assigns a bucket to an article based on its highest similarity.

    Args:
        max_sim: Highest similarity between the article and the RQs.
        t_candidat: Minimum similarity for the "candidat" bucket.
        t_potentiel: Minimum similarity for the "potentiel" bucket.

    Returns:
        "candidat", "potentiel" or "rejete".
    """
    if max_sim >= t_candidat:
        return "candidat"
    return "potentiel" if max_sim >= t_potentiel else "rejete"


def score_abstracts_against_rqs(
    records: Sequence[Record],
    rqs: Mapping[str, str],
    embed: Embedder,
    t_candidat: float,
    t_potentiel: float,
    t_match: float | None = None,
) -> list[Record]:
    """Scores articles against each research question and assigns them a bucket.

    The bucket depends only on the highest similarity across all RQs.

    Args:
        records: Articles to score. They are not modified.
        rqs: Research questions, mapping each name to its text.
        embed: Embedding function returning L2-normalized vectors.
        t_candidat: Minimum similarity for the "candidat" bucket.
        t_potentiel: Minimum similarity for the "potentiel" bucket.
        t_match: Minimum similarity for an RQ to be listed in `matched_rqs`.
            Defaults to `t_potentiel`.

    Returns:
        Copies of the records with one `sim_<rq name>` key per RQ (lowercased name),
        `max_sim`, `matched_rqs` and `bucket` added.
    """
    if not records:
        return []
    t_match = t_potentiel if t_match is None else t_match
    # Normalized vectors: the dot product is the cosine similarity
    sims = (
        embed([f"{r['title']}. {r['abstract']}" for r in records])
        @ embed(list(rqs.values())).T
    )
    scored = []
    for r, row in zip(records, sims):
        max_sim = float(row.max())
        scored.append(
            {
                **r,
                **{
                    f"sim_{name.lower()}": round(float(s), 4)
                    for name, s in zip(rqs, row)
                },
                "max_sim": round(max_sim, 4),
                "matched_rqs": [name for name, s in zip(rqs, row) if s >= t_match],
                "bucket": assign_bucket(max_sim, t_candidat, t_potentiel),
            }
        )
    return scored


def sample_rejected_for_audit(
    records: Iterable[Record], n: int = 5, seed: int = 42
) -> list[Record]:
    """Randomly samples rejected articles for manual review.

    Args:
        records: Scored articles.
        n: Maximum number of articles to sample.
        seed: Random seed, for reproducibility.

    Returns:
        At most `n` records from the "rejete" bucket.
    """
    rejected = [r for r in records if r["bucket"] == "rejete"]
    return random.Random(seed).sample(rejected, min(n, len(rejected)))


# ---------------------------------------------------------------- 4. Filter expansion


def pagerank(adj: np.ndarray, damping: float = 0.85, n_steps: int = 50) -> np.ndarray:
    """Computes PageRank by power iteration on a symmetric adjacency matrix.

    Args:
        adj: Symmetric float adjacency matrix of shape (n, n).
        damping: Damping factor.
        n_steps: Number of iterations.

    Returns:
        The score of each node, as an array of shape (n,).
    """
    n = len(adj)
    out = adj.sum(axis=1, keepdims=True)
    trans = np.divide(adj, out, out=np.full_like(adj, 1.0 / n), where=out > 0)
    rank = np.full(n, 1.0 / n)
    for _ in range(n_steps):
        rank = (1 - damping) / n + damping * (rank @ trans)
    return rank


def extract_candidate_terms(
    records: Iterable[Record],
    rqs: Mapping[str, str],
    embed: Embedder,
    known_filters: Iterable[str],
    anchors: Sequence[Sequence[str]] = CORE_ANCHORS,
    buckets: Sequence[str] = ("candidat",),
    ngram_range: tuple[int, int] = (1, 3),
    top_k: int = 5,
    pool_size: int = 150,
    min_term_sim: float = 0.25,
    w_centrality: float = 0.3,
    unigram_penalty: float = 0.5,
    min_density: float = 0.05,
) -> list[dict[str, Any]]:
    """Extracts new filter terms from the selected articles.

    Terms are ranked by TF-IDF and co-occurrence centrality, weighted by their
    similarity to the RQs. Off-topic and redundant terms are then removed.

    Args:
        records: Scored articles.
        rqs: Research questions, mapping each name to its text.
        embed: Embedding function returning L2-normalized vectors.
        known_filters: Filters already used, which must not be suggested again.
        anchors: Groups of anchor terms. Terms made only of anchor words are discarded.
        buckets: Buckets of the articles to extract terms from.
        ngram_range: Minimum and maximum n-gram sizes, both inclusive.
        top_k: Maximum number of terms to return.
        pool_size: Number of terms preselected by mean TF-IDF.
        min_term_sim: Minimum similarity between a term and its closest RQ.
        w_centrality: Weight of the centrality in the score, between 0 and 1.
        unigram_penalty: Factor applied to the score of single-word terms.
        min_density: Minimum density of the co-occurrence graph for the centrality to
            be used.

    Returns:
        The selected terms by decreasing score, as dictionaries with the keys `term`,
        `score` and `rq_sim`. Empty if no article or term qualifies.
    """
    texts = [
        f"{r['title']}. {r['abstract']}" for r in records if r["bucket"] in buckets
    ]
    if not texts:
        return []
    vectorizer = TfidfVectorizer(
        analyzer=lambda t: extract_ngrams(t, ngram_range),
        min_df=2 if len(texts) >= 10 else 1,
        sublinear_tf=True,
    )
    try:
        X = vectorizer.fit_transform(texts)
    except ValueError:  # empty vocabulary after filtering
        return []

    # Preselection by mean TF-IDF
    tfidf = np.asarray(X.mean(axis=0)).ravel()
    pool = np.argsort(-tfidf)[:pool_size]
    terms = vectorizer.get_feature_names_out()[pool]
    score = tfidf[pool] / tfidf[pool].max()

    # Centrality in the co-occurrence graph, ignored if it is too small or too sparse
    presence = (X[:, pool].toarray() > 0).astype(float)
    adj = presence.T @ presence
    np.fill_diagonal(adj, 0)
    if len(terms) >= 5 and (adj > 0).mean() >= min_density:
        rank = pagerank(adj)
        score = (1 - w_centrality) * score + w_centrality * rank / rank.max()

    rq_sim = (embed(list(terms)) @ embed(list(rqs.values())).T).max(axis=1)
    penalty = np.array([1.0 if " " in t else unigram_penalty for t in terms])
    final = score * rq_sim * penalty

    known = [normalize(f) for f in known_filters]
    anchor_tokens = {
        tok for group in anchors for a in group for tok in normalize(a).split()
    }
    selected, selected_norm = [], []
    for i in np.argsort(-final):
        norm = normalize(terms[i])
        if rq_sim[i] < min_term_sim or set(norm.split()) <= anchor_tokens:
            continue
        # A term more specific than a known filter would only return a subset of its results
        if any(contains_phrase(norm, k) for k in known):
            continue
        if any(
            contains_phrase(norm, s) or contains_phrase(s, norm) for s in selected_norm
        ):
            continue
        selected.append(
            {
                "term": str(terms[i]),
                "score": round(float(final[i]), 4),
                "rq_sim": round(float(rq_sim[i]), 4),
            }
        )
        selected_norm.append(norm)
        if len(selected) == top_k:
            break
    return selected


# ---------------------------------------------------------------- Saving


def save_records(
    records: Sequence[Record], path_stem: str | Path, rq_names: Iterable[str]
) -> None:
    """Writes the records to <path_stem>.json and <path_stem>.csv.

    Parent directories are created if needed.

    Args:
        records: Scored articles to save.
        path_stem: Output path without extension.
        rq_names: Names of the RQs, used to build the similarity columns.
    """
    path_stem = Path(path_stem)
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{path_stem}.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    columns = [
        "iteration",
        "query",
        "arxiv_id",
        "title",
        "published",
        "cited_by_count",
        *PUBLICATION_FIELDS,
        "url",
        "pdf_url",
        "abstract",
        *[f"sim_{n.lower()}" for n in rq_names],
        "max_sim",
        "matched_rqs",
        "bucket",
        "openalex_id",
    ]
    if any(r.get("summary") for r in records):  # written by the exploratory workflow
        columns.append("summary")
    with open(f"{path_stem}.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(
            {**r, "matched_rqs": ";".join(r["matched_rqs"])} for r in records
        )


def load_records(path: str | Path) -> list[Record]:
    """Reads back the articles of a CSV file written by `save_records`.

    Args:
        path: Path of the CSV file.

    Returns:
        The records with their original types (empty cells become None), or an empty
        list if the file does not exist.

    Raises:
        ValueError: If the file exists but lacks required columns, for example after
            being saved with another delimiter.
    """
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"arxiv_id", "title", "abstract", "max_sim", "matched_rqs", "bucket"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} : colonnes manquantes {sorted(missing)}")
        records = [{k: v or None for k, v in row.items()} for row in reader]
    for r in records:
        r["abstract"] = r["abstract"] or ""
        r["matched_rqs"] = r["matched_rqs"].split(";") if r["matched_rqs"] else []
        for key, value in r.items():
            if value is None:
                continue
            if key in ("iteration", "cited_by_count"):
                r[key] = int(value)
            elif key == "max_sim" or key.startswith("sim_"):
                r[key] = float(value)
    return records


def save_selected(
    records: Iterable[Record],
    rqs: Mapping[str, str],
    out_path: str | Path,
    buckets: Sequence[str] = ("candidat",),
    delimiter: str = ";",
) -> list[Record]:
    """Writes the final CSV of selected articles, sorted by decreasing `max_sim`.

    Args:
        records: Scored articles.
        rqs: Research questions, mapping each name to its text.
        out_path: Path of the output CSV file. Its parent directory must exist.
        buckets: Buckets of the articles to keep.
        delimiter: CSV column delimiter.

    Returns:
        The selected records, in the order they were written.
    """
    selected = sorted(
        (r for r in records if r["bucket"] in buckets), key=lambda r: -r["max_sim"]
    )
    columns = [
        "rang",
        "title",
        "published",
        "cited_by_count",
        *PUBLICATION_FIELDS,
        "best_rq",
        "matched_rqs",
        "max_sim",
        *[f"sim_{n.lower()}" for n in rqs],
        "bucket",
        "query",
        "iteration",
        "arxiv_id",
        "url",
        "pdf_url",
        "openalex_id",
        "abstract",
    ]
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=columns, extrasaction="ignore", delimiter=delimiter
        )
        writer.writeheader()
        for i, r in enumerate(selected, 1):
            writer.writerow(
                {
                    **r,
                    "rang": i,
                    "best_rq": max(rqs, key=lambda n: r[f"sim_{n.lower()}"]),
                    "matched_rqs": ", ".join(r["matched_rqs"]),
                }
            )
    print(f"{len(selected)} articles sélectionnés -> {out_path}")
    return selected


# ---------------------------------------------------------------- Fixtures (fake abstracts)

_FAKE = [
    (
        "Metacognitive monitoring for LLM agents",
        "Autonomous agents need metacognitive monitoring of their reasoning. We detect errors and correct the trajectory at runtime with symbolic guardrails.",
    ),
    (
        "Argumentation graphs for agent reasoning",
        "We represent the reasoning of language model agents as argumentation graphs. Symbolic semantics make decision trajectories auditable.",
    ),
    (
        "Crop yield prediction from satellite images",
        "Convolutional networks estimate wheat yield from multispectral imagery across regions.",
    ),
    (
        "SMT solvers verify chain of thought",
        "Logical constraints and SMT solvers verify the consistency of chain of thought reasoning and detect hallucinations in language models.",
    ),
    (
        "Belief states and uncertainty in POMDP agents",
        "Autonomous agents maintain belief states under uncertainty. Calibration of confidence supports decision reasoning.",
    ),
    (
        "Protein folding with diffusion",
        "A diffusion process samples protein backbone structures with accurate geometry.",
    ),
    (
        "Runtime verification of agent trajectories",
        "Runtime verification with temporal logic detects unsafe trajectories. The agent can correct its plan after a logical inconsistency.",
    ),
    (
        "Confidence calibration detects hallucinations",
        "Uncertainty quantification and calibration detect hallucinations of language models and verify logical consistency.",
    ),
    (
        "Speech enhancement in noisy rooms",
        "A recurrent filter removes reverberation from microphone signals.",
    ),
]
FIXTURES = [
    {"query": "fixture", "arxiv_id": f"fake.{i:04d}", "title": t, "abstract": a}
    for i, (t, a) in enumerate(_FAKE)
]
