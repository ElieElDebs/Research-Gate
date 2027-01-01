import pytest

from App.Schemas.paper_extraction import ReferenceDraft
from App.Tools import corpus_tools, reference_tools
from App.Tools.io_tools import PipelineError
from App.Tools.pdf_tools import BibEntry
from App.Tools.verbatim_tools import normalize_text, verify_verbatim

SOURCE = (
    "Intro text. We propose a neuro-\nsymbolic frame-\nwork that veri\ufb01es each step "
    "with an SMT solver.\nAccuracy improves by 12.5% on \u201cLogicBench\u201d and the agent does not "
    "recover from inconsistent beliefs [12]. The loss is \u22120.5 for na\u00efve agents when x \u2260 y."
)


@pytest.mark.parametrize(
    "quote",
    [
        "a neuro-symbolic framework that verifies each step with an SMT solver",
        "a neurosymbolic framework that verifies each step",
        'Accuracy improves by 12.5% on "LogicBench" and the agent',
        "The loss is -0.5 for nai\u0308ve agents when x \u2260 y",
        "\u201cWe propose a neuro-symbolic framework\u201d",
    ],
)
def test_exact(quote):
    match = verify_verbatim(quote, SOURCE)
    assert (match.match_type, match.score) == ("exact_normalized", 100.0)


def test_span_points_to_the_source():
    m = verify_verbatim("symbolic framework that verifies each step", SOURCE)
    assert (
        SOURCE[m.start : m.end] == "symbolic frame-\nwork that veri\ufb01es each step"
    )


@pytest.mark.parametrize(
    "quote, note",
    [
        ("Accuracy improves by 21.5% on LogicBench and the agent does not recover", "number_mismatch"),
        ("improves by 12.5% on LogicBench and the agent does recover from inconsistent beliefs", "negation_mismatch"),
        ("The loss is 0.5 for naive agents when x = y", None),
        ("the agent", "verbatim_too_short"),
        ("Transformers are trained on large corpora of web documents", "below_threshold"),
    ],
)  # fmt: skip
def test_rejected(quote, note):
    match = verify_verbatim(quote, SOURCE)
    assert match.match_type != "exact_normalized"
    if note:
        assert (match.match_type, match.note) == ("not_found", note)


def test_fuzzy():
    quote = "We propose a neuro-symbolic framework that verifies every step with an SMT solver"
    assert verify_verbatim(quote, SOURCE, threshold=85).match_type == "partial_fallback"
    assert verify_verbatim(quote, SOURCE, threshold=99).match_type == "not_found"


def test_hint_selects_the_occurrence():
    text = "the same sentence appears twice here. " * 2
    m = verify_verbatim("the same sentence appears twice here", text, hint=(38, 76))
    assert m.start == 38


def test_not_equal_sign_is_kept():
    assert normalize_text("x \u2260 y").text != normalize_text("x = y").text


def test_corpus_defaults(tmp_path):
    path = tmp_path / "c.csv"
    path.write_text(
        "title;bucket;arxiv_id;url;openalex_id;max_sim;cited_by_count;query\n"
        "A;candidat;2508.13678v2;;;0.4;;q1\n"
        "Damaged by Excel;Candidat;2508.1368;https://arxiv.org/abs/2508.13680v1;;0.6;3.0;q2\n"
        "No arXiv;candidat;;;https://openalex.org/W42;0.5;;q1\n"
        "Nothing;candidat;;;;;;q1\n"
        ";candidat;;;;;;\n"
        "A again;candidat;2508.13678;;;;;q1\n"
        "Rejected;rejete;2508.00001;;;;;q1\n",
        encoding="utf-8-sig",
    )
    papers = corpus_tools.select_papers(corpus_tools.load_corpus(path))
    ids = [p.paper_id for p in papers]
    assert ids[:3] == ["2508.13680", "openalex_W42", "2508.13678"]
    assert ids[3].startswith("title_") and len(ids) == 4
    assert [p.row.cited_by_count for p in papers[:2]] == [3, None]
    assert len(corpus_tools.select_papers(papers, queries=["Q2"])) == 1
    assert len(corpus_tools.select_papers(papers, arxiv_ids=["2508.13678v5"])) == 1


def test_corpus_missing_column(tmp_path):
    path = tmp_path / "c.csv"
    path.write_text("title,query\nA,q\n", encoding="utf-8")
    with pytest.raises(PipelineError, match="bucket"):
        corpus_tools.load_corpus(path)


ENTRIES = [
    BibEntry(label="1", raw="J. Doe and S. Yao. An unrelated study of web agents. 2023."),
    BibEntry(label="2", raw="S. Yao, J. Zhao. ReAct: Synergizing Reasoning and Acting in Language Models. arXiv:2210.03629, 2023."),
]  # fmt: skip


@pytest.mark.parametrize("marker", ["[2]", "Yao et al., 2023", "(Yao et al. 2023)"])
def test_find_entry(marker):
    assert reference_tools.find_entry(marker, ENTRIES) is ENTRIES[1]


def test_find_entry_unknown():
    assert reference_tools.find_entry("[9]", ENTRIES) is None
    assert reference_tools.find_entry("Smith, 2023", ENTRIES) is None


def test_reference_needs_its_title_in_the_entry(tmp_path, monkeypatch):
    answers = {
        "openalex": {"results": [{"title": "A completely different paper title", "doi": "10.1/x"}]},
        "crossref": {"message": {"items": [{"title": ["ReAct: Synergizing Reasoning and Acting in Language Models"], "DOI": "10.1/react"}]}},
    }  # fmt: skip
    monkeypatch.setattr(
        reference_tools,
        "cached_json",
        lambda _dir, url, *a, **k: None if "doi:" in url else next(v for n, v in answers.items() if n in url),
    )  # fmt: skip
    ref, problems = reference_tools.ReferenceResolver(tmp_path).resolve(
        ReferenceDraft(marker="[2]", role_in_paper="baseline"), ENTRIES
    )
    assert (ref.resolved_by, ref.arxiv_id, ref.doi) == (
        "crossref",
        "2210.03629",
        "10.1/react",
    )
    assert problems == []
