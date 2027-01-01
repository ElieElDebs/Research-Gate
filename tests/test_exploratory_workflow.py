"""Whole workflow on generated PDFs, with a fake LLM and no network."""

import asyncio
import csv

import pymupdf
import pytest

from App.Schemas import paper_extraction as schemas
from App.Tools.io_tools import PipelineError
from App.Tools.llm_tools import StructuredLLM
from App.Workflows.exploratory_workflow import ExploratoryConfig, ExploratoryWorkflow

GOOD = "Our verifier rejects inconsistent plans with an SMT solver"
LIMIT = "The approach fails when the specification itself is wrong"
SECTIONS = [
    ("Abstract", "We present a verifier for language agents."),
    ("1 Introduction", "Agents make logical mistakes, as shown by earlier work [1]."),
    ("2 Method", GOOD + ". It extends the planner of previous work [2]."),
    ("3 Limitations", LIMIT + "."),
    ("4 Conclusion", "Symbolic checks make agents more reliable in practice."),
    ("References", "[1] A. Doe. A first study of agents. 2020.\n[2] B. Roe. A second study of planners. 2021.\n[3] C. Poe. A third study of solvers. 2022."),
]  # fmt: skip


def make_pdf() -> bytes:
    doc = pymupdf.open()
    for title, body in SECTIONS:
        page = doc.new_page()
        page.insert_text((72, 100), title, fontsize=14, fontname="hebo")
        page.insert_textbox(
            (72, 120, 520, 700), body + "\n" + "Filler sentence. " * 25, fontsize=10
        )
    return doc.tobytes()


class FakeLLM:
    """Stands for a LlamaIndex LLM."""

    def __init__(self, error=None, bad_quote=False, repair=GOOD):
        self.error, self.bad_quote, self.repair = error, bad_quote, repair
        self.calls = []

    async def astructured_predict(self, schema, prompt, system, user):
        self.calls.append(schema.__name__)
        if self.error and (self.error[0] in (None, schema.__name__)):
            raise self.error[1]
        claim = dict(
            type="methodology",
            statement="s",
            verbatim=GOOD,
            chunk_id="s03c00",
            rq="RQ2",
        )
        bad = {
            **claim,
            "verbatim": "This sentence was invented by the language model entirely",
        }
        limit = dict(statement="s", verbatim=LIMIT, chunk_id="wrong")
        return {
            "ProfileDraft": dict(
                tldr="t", formalism="smt_sat", llm_role=["planner"], evaluation_maturity="synthetic_toy",
                rq_alignment=["RQ2"], interest_score=4,
                key_references=[dict(marker="[2]", role_in_paper="extended")],
            ),
            "ClaimsDraft": dict(claims=[claim, bad if self.bad_quote else claim, claim]),
            "DiscussionDraft": dict(failure_modes=[limit], open_gaps=[]),
            "RepairDraft": dict(items=[dict(index=1, verbatim=self.repair, chunk_id="s03c00")]),
        }[schema.__name__]  # fmt: skip


@pytest.fixture
def run(tmp_path, monkeypatch):
    csv = tmp_path / "all.csv"
    ids = ["2501.00001", "2501.00002", "2501.00003"]
    csv.write_text(
        "arxiv_id,title,bucket,max_sim\n"
        + "".join(f"{i},Paper {i},candidat,0.5\n" for i in ids)
        + "2501.00009,No,rejete,0.1\n",
        encoding="utf-8",
    )
    pdf_dir = tmp_path / "cache" / "pdf"
    pdf_dir.mkdir(parents=True)
    for i in ids:
        (pdf_dir / f"{i}.pdf").write_bytes(make_pdf())

    def offline(*args, **kwargs):
        raise PipelineError("offline")

    monkeypatch.setattr("App.Tools.reference_tools.cached_json", offline)
    monkeypatch.setattr("App.Tools.pdf_tools.http_get", offline)

    def _run(llm, **options):
        config = ExploratoryConfig(
            input_csv=csv,
            out_dir=tmp_path / "out",
            cache_dir=tmp_path / "cache",
            **options,
        )

        async def go():
            client = StructuredLLM(
                llm,
                "fake",
                config.cache_dir,
                requests_per_minute=100_000,
                attempts=2,
                backoff=0,
            )
            return await ExploratoryWorkflow(
                config, client, {"RQ1": "a", "RQ2": "b"}
            ).run()

        return asyncio.run(go())

    _run.tmp = tmp_path
    _run.load = lambda i="2501.00001": schemas.PaperExtraction.model_validate_json(
        (tmp_path / "cache" / "results" / f"{i}.json").read_bytes()
    )
    return _run


def test_success_then_resume(run):
    llm = FakeLLM()
    results = run(llm)
    assert (results.last_run.n_success, len(results.papers)) == (3, 3)
    assert [f.name for f in (run.tmp / "out").iterdir()] == ["results.json"]
    x = run.load()
    assert x.audit.verbatim_match_rate == 1
    where = x.claims[0].location
    assert (where.section, where.page, where.verified) == ("2 Method", 3, True)
    limit = x.discussion_limits.failure_modes[0]  # wrong chunk_id: corrected
    assert (limit.location.section, limit.location.page) == ("3 Limitations", 4)
    ref = x.key_foundational_refs[0]
    assert ref.raw.startswith("B. Roe") and ref.resolved_by == "unresolved"
    assert any(w.startswith("reference_api") for w in x.audit.warnings)
    assert x.chunks_summary.n_references == 3

    n_calls = len(llm.calls)
    assert run(llm).last_run.n_skipped_existing == 3
    # Forced: the articles are processed again, but the LLM answers come from the cache
    assert run(llm, skip_existing=False).last_run.n_success == 3
    assert len(llm.calls) == n_calls


def test_repair(run):
    run(FakeLLM(bad_quote=True), limit=1)
    assert run.load().audit.verbatim_match_rate == 1


def test_unrepaired_quote_is_reported(run):
    llm = FakeLLM(bad_quote=True, repair="")
    run(llm, limit=1)
    x = run.load()
    assert x.claims[1].verification.match_type == "not_found"
    assert x.audit.verbatim_match_rate == 0.75
    assert llm.calls.count("RepairDraft") == 1


def test_corrupted_pdf_does_not_stop_the_batch(run):
    path = run.tmp / "cache" / "pdf" / "2501.00002.pdf"
    path.write_bytes(b"%PDF-1.7 broken")
    last = run(FakeLLM()).last_run
    assert (last.n_success, last.n_failed) == (2, 1)
    assert run.load("2501.00002").audit.errors[0].step == "parse"
    assert not path.exists()  # downloaded again next time


def test_one_agent_down_gives_a_partial_result(run):
    last = run(FakeLLM(error=("ClaimsDraft", TimeoutError("x"))), limit=1).last_run
    assert last.n_partial == 1
    x = run.load()
    assert x.tldr and not x.claims and x.audit.errors[0].step == "agent_claims"
    assert run(FakeLLM(), limit=1).last_run.n_success == 1  # retried, not skipped


def test_failure_keeps_the_previous_result(run):
    run(FakeLLM(), limit=1)
    for f in (run.tmp / "cache" / "llm").glob("*.json"):
        f.unlink()
    down = FakeLLM(error=(None, TimeoutError("x")))
    assert run(down, limit=1, skip_existing=False).last_run.n_failed == 1
    assert run.load().audit.status == "success"


def test_invalid_key_aborts_the_batch(run):
    error = RuntimeError("denied")
    error.code = 401
    last = run(FakeLLM(error=(None, error)), paper_concurrency=1).last_run
    assert last.aborted_reason and last.n_not_processed == 2


def test_invalid_json_is_retried(tmp_path):
    answers = [dict(claims=[dict(type="nonsense")]), dict(claims=[])]

    class Llm:
        async def astructured_predict(self, schema, prompt, system, user):
            self.last_user = user
            return answers.pop(0)

    async def go():
        llm = Llm()
        client = StructuredLLM(llm, "fake", tmp_path, requests_per_minute=100_000)
        return await client.extract(schemas.ClaimsDraft, "s", "u {braces}", "v"), llm

    (answer, retries, cached), llm = asyncio.run(go())
    assert (answer.claims, retries, cached) == ([], 1, False)
    assert "rejected" in llm.last_user


def test_dry_run_makes_no_call(run):
    selected = run(None, dry_run=True, limit=2)
    assert len(selected) == 2
    assert not (run.tmp / "out").exists()


def test_results_survive_an_emptied_cache(run):
    before = run(FakeLLM(), limit=2).papers
    for f in (run.tmp / "cache" / "results").glob("*.json"):
        f.unlink()
    after = run(FakeLLM())
    assert (after.last_run.n_skipped_existing, len(after.papers)) == (2, 3)
    assert all(p in after.papers for p in before)


def test_unreadable_results_are_not_overwritten(run):
    path = run.tmp / "out" / "results.json"
    path.parent.mkdir()
    path.write_text("{broken", encoding="utf-8")
    with pytest.raises(PipelineError, match="illisible"):
        run(FakeLLM())
    assert path.read_text(encoding="utf-8") == "{broken"


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def test_summary_column(run):
    path = run.tmp / "all.csv"
    before = read_csv(path)
    run(FakeLLM(bad_quote=True, repair=""), limit=1)
    rows = read_csv(path)
    summary = rows[0].pop("summary")
    assert summary.startswith(
        "TL;DR: t | Interest: 4/5 | RQs: RQ2 | Formalism: smt_sat"
    )
    assert summary.count("[methodology]") == 2  # the unverified claim is left out
    assert [r.pop("summary") for r in rows[1:]] == ["", "", ""]
    assert rows == before

    run(FakeLLM())  # the column is reused, and completed
    rows = read_csv(path)
    assert list(rows[0]).count("summary") == 1
    assert [bool(r["summary"]) for r in rows] == [True, True, True, False]


def test_locked_csv_does_not_lose_the_results(run, monkeypatch):
    def locked(*args):
        raise PermissionError

    monkeypatch.setattr("App.Tools.corpus_tools.write_atomic", locked)
    assert run(FakeLLM(), limit=1).last_run.n_success == 1
    assert (run.tmp / "out" / "results.json").exists()


def test_workflow_1_keeps_the_summary(tmp_path):
    from Configuration.config import _load_config_file

    _load_config_file("./Configuration/configuration-example.json")
    from App.Tools.arxiv_tools import load_records, save_records

    record = dict(
        arxiv_id="1",
        title="t",
        abstract="a",
        max_sim=0.5,
        matched_rqs=["RQ1"],
        bucket="candidat",
    )
    save_records([record, {**record, "summary": "s"}], tmp_path / "all", ["RQ1"])
    records = load_records(tmp_path / "all.csv")
    assert [r["summary"] for r in records] == [None, "s"]
    save_records([record], tmp_path / "iter_1", ["RQ1"])
    assert "summary" not in load_records(tmp_path / "iter_1.csv")[0]
