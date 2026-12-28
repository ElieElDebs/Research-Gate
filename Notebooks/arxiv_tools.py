"""Fonctions utilisées par les steps de llamaindex_workflow.ipynb (reprises de workload.ipynb)."""

import csv
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import requests
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    HashingVectorizer,
    TfidfVectorizer,
)

# ---------------------------------------------------------------- Configuration

CATEGORIES = ["cs.AI", "cs.CL", "cs.LG", "cs.LO", "cs.MA"]

# Noyau anti-dérive : liste de groupes. OU dans un groupe, ET entre les groupes.
CORE_ANCHORS = [
    [
        "agent",
        "agents",
        "agentic",
        "language model",
        "language models",
        "LLM",
        "LLMs",
        "neurosymbolic",
        "neuro-symbolic",
        "neurosymbolics",
        "neuro-symbolic",
        "formal",
    ],
]

# Seuils de départ NON calibrés. Les deux backends n'ont pas la même échelle de similarité.
DEFAULT_THRESHOLDS = {
    "sbert": {"candidat": 0.40, "potentiel": 0.30, "term": 0.25},
    "hashing": {"candidat": 0.15, "potentiel": 0.07, "term": 0.05},
}

# Un n-gramme contenant l'un de ces mots est écarté
BLOCKLIST = """
paper papers work works study studies article survey review approach approaches method methods
methodology technique techniques framework frameworks result results experiment experiments
experimental evaluation evaluate performance baseline baselines benchmark benchmarks dataset datasets
data task tasks problem problems challenge challenges novel new existing recent previous current
state-of-the-art sota propose proposed proposes present presents introduce introduces show shows
demonstrate demonstrates achieve achieves improve improves improved improvement significantly
significant effective effectiveness efficient efficiency various different multiple several general
specific based using use used uses model models approach large high low better best key important
potential future research researchers application applications code available github finally
furthermore moreover extensive comprehensive ability capabilities
""".split()

# ---------------------------------------------------------------- Utilitaires texte


def normalize(text):
    """Minuscules, sans ponctuation, pluriels simples retirés (sert aux comparaisons)."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return " ".join(
        t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t
        for t in tokens
    )


def contains_phrase(long, short):
    """True si `short` apparaît en mots entiers dans `long` (textes déjà normalisés)."""
    return f" {short} " in f" {long} "


BLOCKED = {normalize(w) for w in BLOCKLIST}


def extract_ngrams(text, ngram_range=(1, 3)):
    """N-grammes contigus, sans traverser la ponctuation.

    Les mots vides sont filtrés APRES la construction des n-grammes : sinon "chain of thought"
    deviendrait "chain thought", une expression introuvable sur arXiv.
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


# ---------------------------------------------------------------- 1-2. Recherche arXiv + ancrage


def build_query(
    filter_term, anchors=CORE_ANCHORS, categories=CATEGORIES, date_from="202001010000"
):
    """(noyau) ET filtre ET catégories ET date."""
    parts = ["(" + " OR ".join(f'abs:"{a}"' for a in group) + ")" for group in anchors]
    parts.append(f'abs:"{filter_term}"')
    parts.append("(" + " OR ".join(f"cat:{c}" for c in categories) + ")")
    parts.append(f"submittedDate:[{date_from} TO 209912312359]")
    return " AND ".join(parts)


def fetch_arxiv_abstracts(
    filters,
    anchors=CORE_ANCHORS,
    max_per_filter=20,
    page_size=50,
    date_from="202001010000",
):
    """Une requête par filtre, pour savoir quel terme a ramené quel article."""
    import arxiv  # import local : le dry_run fonctionne sans la librairie

    client = arxiv.Client(page_size=page_size, delay_seconds=3, num_retries=5)
    records = []
    for term in filters:
        search = arxiv.Search(
            query=build_query(term, anchors, date_from=date_from),
            max_results=max_per_filter,
            sort_by=arxiv.SortCriterion.Relevance,
        )
        n_before = len(records)
        try:
            for r in client.results(search):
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
        except Exception as e:  # une requête en échec ne doit pas arrêter la boucle
            print(f"  [ERREUR] '{term}' : {e}")
        print(f"  {len(records) - n_before:3d} articles | {term}")
    return records


def deduplicate(records, seen_ids=(), seen_titles=()):
    """Retire les doublons (arxiv_id ou titre normalisé), y compris ceux déjà vus."""
    ids, titles, unique = set(seen_ids), set(seen_titles), []
    for r in records:
        title = normalize(r["title"])
        if r["arxiv_id"] in ids or title in titles:
            continue
        ids.add(r["arxiv_id"])
        titles.add(title)
        unique.append(r)
    return unique


# ---------------------------------------------------------------- Citations et publication OpenAlex

OPENALEX_URL = "https://api.openalex.org/works"
PUBLICATION_FIELDS = ["type", "source", "publisher", "institutions"]


def search_openalex_titles(titles, api_key=None):
    """Recherche plusieurs titres en une requête (OU entre expressions exactes)."""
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
    if not resp.ok:  # pas de raise_for_status : son message contiendrait la clé API
        raise RuntimeError(f"OpenAlex HTTP {resp.status_code} : {resp.text[:200]}")
    return resp.json()["results"]


def get_publication_info(work):
    """Type, source, publisher et institutions d'une fiche OpenAlex (None si absent)."""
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
        # " | " car un nom peut contenir une virgule ; dict.fromkeys retire les doublons
        "institutions": " | ".join(dict.fromkeys(names)) or None,
    }


def add_citation_counts(records, api_key=None, batch_size=25, max_year_gap=3):
    """Ajoute cited_by_count, openalex_id et PUBLICATION_FIELDS, retrouvés par le titre.

    cited_by_count vaut None si l'article est introuvable (à ne pas confondre avec 0 citation).
    S'il existe plusieurs fiches (preprint et version publiée), on garde la plus citée.
    """
    empty = dict.fromkeys(["cited_by_count", "openalex_id", *PUBLICATION_FIELDS])
    records = [{**r, **empty} for r in records]
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        try:
            works = search_openalex_titles([r["title"] for r in batch], api_key)
        except (requests.RequestException, RuntimeError) as e:
            # type(e) seulement pour requests : son message peut contenir l'URL, donc la clé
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
            if r.get("published"):  # écarte les homonymes d'une autre époque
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


def add_published_dates(records, batch_size=100):
    """Complète la date de publication arXiv des articles qui ne l'ont pas encore."""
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


# ---------------------------------------------------------------- 3. Scoring multi-RQ


def make_embedder(model_name="all-MiniLM-L6-v2", use_sbert=True):
    """Renvoie (fonction d'embedding, nom du backend). Les vecteurs sont normalisés L2."""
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


def assign_bucket(max_sim, t_candidat, t_potentiel):
    if max_sim >= t_candidat:
        return "candidat"
    return "potentiel" if max_sim >= t_potentiel else "rejete"


def score_abstracts_against_rqs(
    records, rqs, embed, t_candidat, t_potentiel, t_match=None
):
    """Ajoute sim_rq*, max_sim, matched_rqs et bucket. Routage par max_sim."""
    if not records:
        return []
    t_match = t_potentiel if t_match is None else t_match
    # Vecteurs normalisés : le produit scalaire est la similarité cosinus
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


def sample_rejected_for_audit(records, n=5, seed=42):
    """Tire N abstracts rejetés au hasard, pour une relecture manuelle."""
    rejected = [r for r in records if r["bucket"] == "rejete"]
    return random.Random(seed).sample(rejected, min(n, len(rejected)))


# ---------------------------------------------------------------- 4. Expansion de filtres


def pagerank(adj, damping=0.85, n_steps=50):
    """PageRank par itération de puissance sur une matrice d'adjacence symétrique."""
    n = len(adj)
    out = adj.sum(axis=1, keepdims=True)
    trans = np.divide(adj, out, out=np.full_like(adj, 1.0 / n), where=out > 0)
    rank = np.full(n, 1.0 / n)
    for _ in range(n_steps):
        rank = (1 - damping) / n + damping * (rank @ trans)
    return rank


def extract_candidate_terms(
    records,
    rqs,
    embed,
    known_filters,
    anchors=CORE_ANCHORS,
    buckets=("candidat",),
    ngram_range=(1, 3),
    top_k=5,
    pool_size=150,
    min_term_sim=0.25,
    w_centrality=0.3,
    unigram_penalty=0.5,
    min_density=0.05,
):
    """TF-IDF + centralité, puis filtre de proximité aux RQs et retrait des termes redondants."""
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
    except ValueError:  # vocabulaire vide après filtrage
        return []

    # Présélection par TF-IDF moyen
    tfidf = np.asarray(X.mean(axis=0)).ravel()
    pool = np.argsort(-tfidf)[:pool_size]
    terms = vectorizer.get_feature_names_out()[pool]
    score = tfidf[pool] / tfidf[pool].max()

    # Centralité dans le graphe de cooccurrence, ignorée s'il est trop petit ou trop creux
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
        # Un terme plus précis qu'un filtre connu ne ramènerait qu'un sous-ensemble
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


# ---------------------------------------------------------------- Sauvegarde


def save_records(records, path_stem, rq_names):
    """Écrit <path_stem>.json et <path_stem>.csv."""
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
    with open(f"{path_stem}.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(
            {**r, "matched_rqs": ";".join(r["matched_rqs"])} for r in records
        )


def save_selected(records, rqs, out_path, buckets=("candidat",), delimiter=";"):
    """CSV final des articles sélectionnés, triés par max_sim décroissant."""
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


# ---------------------------------------------------------------- Fixtures (faux abstracts)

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
