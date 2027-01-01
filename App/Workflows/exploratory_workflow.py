"""Exploratory workflow (workflow 2): from the corpus CSV to one audited JSON file.

- `PaperWorkflow` processes one article. A failing step leads to `FinalizeEvent`, so a
  result is always produced.
- `ExploratoryWorkflow` selects the articles, runs `PaperWorkflow` on each of them and
  gathers the results in a single file, then summarizes them in the corpus CSV.
"""

import asyncio
import logging
import sys
import time
from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, Field, ValidationError
from workflows import Context, Workflow, step
from workflows.events import Event, StartEvent, StopEvent

import App.Prompts.extraction_prompts as prompts
from App.Schemas.paper_extraction import (
    MAX_CLAIMS,
    MIN_CLAIMS,
    Audit,
    ChunksSummary,
    Claim,
    ClaimsDraft,
    CorpusPaper,
    DiscussionDraft,
    DiscussionLimits,
    ErrorRecord,
    GroundedStatement,
    KeyReference,
    Location,
    PaperExtraction,
    ProfileDraft,
    RepairDraft,
    Results,
    RunSummary,
    StepAudit,
    Taxonomy,
    Verification,
)
from App.Tools.corpus_tools import load_corpus, select_papers, write_summaries
from App.Tools.io_tools import PipelineError, safe_message, write_atomic
from App.Tools.llm_tools import LLMConfigError, LLMError, StructuredLLM
from App.Tools.pdf_tools import (
    PARSER_VERSION,
    Chunk,
    ParsedPaper,
    PdfDownloader,
    build_context,
    chunk_paper,
    load_or_parse,
    summarize_chunks,
)
from App.Tools.reference_tools import ReferenceResolver
from App.Tools.verbatim_tools import normalize_text, verify_verbatim

log = logging.getLogger("exploratory.workflow")
T = TypeVar("T")

AgentName = Literal["profile", "claims", "discussion"]

# Agent -> (system prompt, answer schema, section kinds to read; None: whole body)
AGENTS: dict[str, tuple[str, type[BaseModel], set[str] | None]] = {
    "profile": (prompts.PROFILE, ProfileDraft, None),
    "claims": (prompts.CLAIMS, ClaimsDraft, None),
    "discussion": (
        prompts.DISCUSSION,
        DiscussionDraft,
        {"abstract", "experiments", "discussion", "conclusion"},
    ),
}


class ExploratoryConfig(BaseModel):
    input_csv: Path = Path("./Data/Output/all.csv")
    out_dir: Path = Path("./Data/Output/exploratory")
    cache_dir: Path = Path("./Data/Cache")
    bucket: str = "candidat"
    queries: list[str] = Field(default_factory=list)
    arxiv_ids: list[str] = Field(default_factory=list)
    limit: int = Field(default=10, ge=0, description="Articles to process, 0 for all")
    skip_existing: bool = True
    dry_run: bool = Field(default=False, description="Only list the selected articles")
    paper_concurrency: int = Field(default=2, ge=1)
    max_chunk_chars: int = Field(default=5000, ge=500)
    max_context_chars: int = Field(default=100_000, ge=5000)
    fuzzy_threshold: float = Field(default=90.0, ge=0, le=100)
    max_repairs: int = Field(default=1, ge=0)
    paper_timeout: float = 1800
    max_consecutive_llm_failures: int = 5


def setup_logs(out_dir: Path) -> None:
    """Sends the logs of the workflow to the console and to one file per run."""
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.WARNING,  # libraries
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(
                log_dir / f"{datetime.now():%Y%m%d_%H%M%S}.log", encoding="utf-8"
            ),
        ],
    )
    logging.getLogger("exploratory").setLevel(logging.INFO)


# --------------------------------------------- Workflow for one article


class PaperStartEvent(StartEvent):
    paper: CorpusPaper


class DownloadedEvent(Event):
    path: Path


class ParsedEvent(Event):
    pass


class AgentTaskEvent(Event):
    agent: AgentName


class AgentResultEvent(Event):
    agent: AgentName
    draft: Any = None  # None if the agent failed


class VerifyEvent(Event):
    repairs_done: int = 0


class RepairEvent(Event):
    repairs_done: int


class ResolveReferencesEvent(Event):
    pass


class FinalizeEvent(Event):
    pass


class PaperStopEvent(StopEvent):
    extraction: PaperExtraction
    llm_failed: bool = False
    config_error: str | None = None


class PaperState(BaseModel):
    paper: CorpusPaper | None = None
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    clock: float = Field(default_factory=time.perf_counter)
    pdf_source: str | None = None
    parsed: ParsedPaper | None = None
    chunks: list[Chunk] = Field(default_factory=list)
    chunks_summary: ChunksSummary | None = None
    profile: ProfileDraft | None = None
    claims: list[Claim] = Field(default_factory=list)
    limits: DiscussionLimits = Field(default_factory=DiscussionLimits)
    references: list[KeyReference] = Field(default_factory=list)
    steps: list[StepAudit] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    errors: list[ErrorRecord] = Field(default_factory=list)
    llm_failed: bool = False
    config_error: str | None = None

    def statements(self) -> list[GroundedStatement]:
        return [*self.claims, *self.limits.failure_modes, *self.limits.open_gaps]


class PaperWorkflow(Workflow):
    """Download -> parse -> 3 agents in parallel -> verify <-> repair -> references."""

    def __init__(
        self,
        config: ExploratoryConfig,
        llm: StructuredLLM,
        rqs: Mapping[str, str],
        downloader: PdfDownloader,
        resolver: ReferenceResolver,
        **kwargs,
    ):
        super().__init__(timeout=config.paper_timeout, **kwargs)
        self.config = config
        self.llm = llm
        self.rqs = rqs
        self.downloader = downloader
        self.resolver = resolver

    # ---------------- Audit helpers

    async def _audited(
        self,
        ctx: Context[PaperState],
        name: str,
        action: Callable[[], Awaitable[tuple[T, int, bool]]],
    ) -> T | None:
        """Runs `action`, which returns `(result, retries, cached)`, and records it.

        Returns None after an error, which is stored in the state instead of being raised.
        """
        start, retries, cached, result = time.perf_counter(), 0, False, None
        error: Exception | None = None
        try:
            result, retries, cached = await action()
        except Exception as e:  # one article must never stop the batch
            error = e
            if not isinstance(e, PipelineError):
                log.exception("Erreur inattendue à l'étape %s", name)
        duration = round(time.perf_counter() - start, 3)
        async with ctx.store.edit_state() as state:
            state.steps.append(
                StepAudit(
                    step=name, duration_s=duration, retries=retries, cached=cached
                )
            )
            if error:
                message = (
                    str(error)
                    if isinstance(error, PipelineError)
                    else safe_message(error)
                )
                state.errors.append(ErrorRecord(step=name, message=message))
                state.llm_failed |= isinstance(error, LLMError)
                if isinstance(error, LLMConfigError):
                    state.config_error = message
            paper_id = state.paper.paper_id
        if error:
            log.error("[%s] %s : %s", paper_id, name, message)
        else:
            log.info(
                "[%s] %s : %.1f s%s",
                paper_id,
                name,
                duration,
                " (cache)" if cached else "",
            )
        return result

    async def _ask(
        self, ctx, name: str, schema: type[T], system: str, user: str
    ) -> T | None:
        return await self._audited(
            ctx,
            name,
            lambda: self.llm.extract(
                schema,
                prompts.render_system(system, self.rqs),
                user,
                prompts.PROMPT_VERSION,
            ),
        )

    # ---------------- Deterministic: PDF

    @step
    async def download(
        self, ctx: Context[PaperState], ev: PaperStartEvent
    ) -> DownloadedEvent | FinalizeEvent:
        async with ctx.store.edit_state() as state:
            state.paper = ev.paper

        async def action():
            path, source, retries = await asyncio.to_thread(
                self.downloader.fetch, ev.paper
            )
            return (path, source), retries, source == "cache"

        result = await self._audited(ctx, "download", action)
        if result is None:
            return FinalizeEvent()
        async with ctx.store.edit_state() as state:
            state.pdf_source = result[1]
        return DownloadedEvent(path=result[0])

    @step
    async def parse(
        self, ctx: Context[PaperState], ev: DownloadedEvent
    ) -> ParsedEvent | FinalizeEvent:
        async def action():
            parsed, cached = await asyncio.to_thread(
                load_or_parse, ev.path, self.config.cache_dir
            )
            return parsed, 0, cached

        parsed = await self._audited(ctx, "parse", action)
        if parsed is None:
            return FinalizeEvent()
        async with ctx.store.edit_state() as state:
            state.parsed = parsed
            state.chunks = chunk_paper(
                state.paper.paper_id, parsed, self.config.max_chunk_chars
            )
            state.chunks_summary = summarize_chunks(parsed, state.chunks)
            state.warnings += parsed.warnings
        return ParsedEvent()

    # ---------------- Stochastic: specialized agents

    @step
    async def dispatch_agents(
        self, ctx: Context[PaperState], ev: ParsedEvent
    ) -> AgentTaskEvent | None:
        for agent in AGENTS:
            ctx.send_event(AgentTaskEvent(agent=agent))
        return None

    @step(num_workers=len(AGENTS))
    async def run_agent(
        self, ctx: Context[PaperState], ev: AgentTaskEvent
    ) -> AgentResultEvent:
        system, schema, kinds = AGENTS[ev.agent]
        state = await ctx.store.get_state()
        context, dropped = build_context(
            state.chunks, kinds, self.config.max_context_chars
        )
        if dropped:
            async with ctx.store.edit_state() as editable:
                editable.warnings.append(
                    f"context_truncated:{ev.agent}:{dropped}_chunks"
                )
        draft = await self._ask(
            ctx,
            f"agent_{ev.agent}",
            schema,
            system,
            prompts.render_paper(state.paper.title, context),
        )
        return AgentResultEvent(agent=ev.agent, draft=draft)

    @step
    async def gather_agents(
        self, ctx: Context[PaperState], ev: AgentResultEvent
    ) -> VerifyEvent | FinalizeEvent | None:
        results = ctx.collect_events(ev, [AgentResultEvent] * len(AGENTS))
        if results is None:
            return None
        drafts = {r.agent: r.draft for r in results if r.draft is not None}
        if not drafts:
            return FinalizeEvent()

        def grounded(item) -> dict:
            return {
                "statement": item.statement,
                "verbatim": item.verbatim,
                "location": Location(chunk_id=item.chunk_id),
            }

        async with ctx.store.edit_state() as state:
            state.profile = drafts.get("profile")
            if "claims" in drafts:
                items = drafts["claims"].claims
                state.claims = [
                    Claim(
                        **grounded(c), type=c.type, rq=None if c.rq == "none" else c.rq
                    )
                    for c in items[:MAX_CLAIMS]
                ]
                if not MIN_CLAIMS <= len(items) <= MAX_CLAIMS:
                    state.warnings.append(f"claims_returned:{len(items)}")
            if "discussion" in drafts:
                state.limits = DiscussionLimits(
                    failure_modes=[
                        GroundedStatement(**grounded(x))
                        for x in drafts["discussion"].failure_modes
                    ],
                    open_gaps=[
                        GroundedStatement(**grounded(x))
                        for x in drafts["discussion"].open_gaps
                    ],
                )
        return VerifyEvent()

    # ---------------- Deterministic: verification (with one bounded LLM repair)

    def _verify(self, state: PaperState) -> None:
        source = state.parsed.text
        # A quote copied from the bibliography proves nothing about the article
        end = next(
            (s.char_start for s in state.parsed.sections if s.kind == "references"),
            len(source),
        )
        appendices = [c for c in state.chunks if c.char_start >= end]
        zones = [source[:end]] + [c.text for c in appendices]
        offsets = [0] + [c.char_start for c in appendices]
        normalized = [normalize_text(z) for z in zones]
        spans = {c.chunk_id: (c.char_start, c.char_end) for c in state.chunks}

        for item in state.statements():
            if item.verification.match_type != "not_found":
                continue
            best, best_offset = None, 0
            for zone, norm, offset in zip(zones, normalized, offsets):
                match = verify_verbatim(
                    item.verbatim,
                    zone,
                    norm,
                    hint=spans.get(item.location.chunk_id),
                    threshold=self.config.fuzzy_threshold,
                )
                rank = (match.match_type != "not_found", match.score)
                if best is None or rank > (best.match_type != "not_found", best.score):
                    best, best_offset = match, offset
                if match.match_type == "exact_normalized":
                    break
            found = best.match_type != "not_found"
            has_span = best.start is not None
            passage = (
                source[best.start + best_offset : best.end + best_offset]
                if has_span
                else None
            )
            item.verification = Verification(
                match_type=best.match_type,
                similarity_score=best.score,
                matched_text=None if best.match_type == "exact_normalized" else passage,
                note=best.note,
            )
            if found:
                item.location = state.parsed.locate(
                    best.start + best_offset, state.chunks
                )
            else:  # unverified: only what the LLM said, if that chunk exists
                chunk = next(
                    (c for c in state.chunks if c.chunk_id == item.location.chunk_id),
                    None,
                )
                item.location = Location(
                    section=chunk.section if chunk else None,
                    page=chunk.pages[0] if chunk and chunk.pages else None,
                    chunk_id=item.location.chunk_id,
                )

    @step
    async def verify(
        self, ctx: Context[PaperState], ev: VerifyEvent
    ) -> RepairEvent | ResolveReferencesEvent:
        async def action():
            async with ctx.store.edit_state() as state:
                await asyncio.to_thread(self._verify, state)
                missing = sum(
                    s.verification.match_type == "not_found" for s in state.statements()
                )
            return missing, 0, False

        missing = await self._audited(ctx, "verify", action)
        if missing and ev.repairs_done < self.config.max_repairs:
            return RepairEvent(repairs_done=ev.repairs_done)
        return ResolveReferencesEvent()

    @step
    async def repair(self, ctx: Context[PaperState], ev: RepairEvent) -> VerifyEvent:
        """Asks once for exact quotes. The answer is verified like the first one."""
        state = await ctx.store.get_state()
        failed = {
            i: s
            for i, s in enumerate(state.statements())
            if s.verification.match_type == "not_found"
        }
        ids = [c.chunk_id for c in state.chunks]
        nearby = set()
        for item in failed.values():
            if item.location.chunk_id in ids:
                k = ids.index(item.location.chunk_id)
                nearby.update(ids[max(0, k - 1) : k + 2])
        chunks = [c for c in state.chunks if c.chunk_id in nearby] or state.chunks
        context, _ = build_context(chunks, None, self.config.max_context_chars)
        listing = "\n".join(
            f"[{i}] statement: {s.statement}\n    rejected verbatim: {s.verbatim}"
            for i, s in failed.items()
        )
        draft = await self._ask(
            ctx,
            "agent_repair",
            RepairDraft,
            prompts.REPAIR,
            prompts.render_paper(state.paper.title, context) + f"\n\nITEMS\n{listing}",
        )
        async with ctx.store.edit_state() as editable:
            statements = editable.statements()
            for fix in draft.items if draft else []:
                if fix.index in failed and fix.verbatim.strip():
                    statements[fix.index].verbatim = fix.verbatim
                    statements[fix.index].location = Location(chunk_id=fix.chunk_id)
        return VerifyEvent(repairs_done=ev.repairs_done + 1)

    # ---------------- Deterministic: references

    @step
    async def resolve_references(
        self, ctx: Context[PaperState], ev: ResolveReferencesEvent
    ) -> FinalizeEvent:
        state = await ctx.store.get_state()
        drafts = state.profile.key_references if state.profile else []

        async def action():
            resolved = [
                await asyncio.to_thread(
                    self.resolver.resolve, d, state.parsed.references
                )
                for d in {d.marker: d for d in drafts}.values()
            ]
            return resolved, 0, False

        if drafts:
            resolved = await self._audited(ctx, "resolve_references", action) or []
            async with ctx.store.edit_state() as editable:
                editable.references = [reference for reference, _ in resolved]
                editable.warnings += sorted(
                    {f"reference_api:{p}" for _, problems in resolved for p in problems}
                )
        return FinalizeEvent()

    # ---------------- Output

    @step
    async def finalize(
        self, ctx: Context[PaperState], ev: FinalizeEvent
    ) -> PaperStopEvent:
        state = await ctx.store.get_state()
        statements = state.statements()
        verified = sum(s.verification.match_type != "not_found" for s in statements)
        if state.profile is None and not statements:
            status = "failed"
        else:
            status = "partial" if state.errors else "success"
        profile = state.profile
        extraction = PaperExtraction(
            paper_id=state.paper.paper_id,
            title=state.paper.title,
            source_csv_row=state.paper.row,
            audit=Audit(
                model=self.llm.model_name,
                prompt_version=prompts.PROMPT_VERSION,
                parser_version=PARSER_VERSION,
                status=status,
                verbatim_match_rate=(
                    round(verified / len(statements), 4) if statements else None
                ),
                pdf_sha256=state.parsed.sha256 if state.parsed else None,
                pdf_source=state.pdf_source,
                started_at=state.started_at,
                duration_s=round(time.perf_counter() - state.clock, 3),
                steps=state.steps,
                warnings=state.warnings,
                errors=state.errors,
            ),
            tldr=profile.tldr if profile else None,
            taxonomy=(
                Taxonomy(**profile.model_dump(include=set(Taxonomy.model_fields)))
                if profile
                else None
            ),
            claims=state.claims,
            discussion_limits=state.limits,
            key_foundational_refs=state.references,
            chunks_summary=state.chunks_summary,
        )
        return PaperStopEvent(
            extraction=extraction,
            llm_failed=state.llm_failed,
            config_error=state.config_error,
        )


# --------------------------------------------- Workflow for the corpus


def sort_papers(papers: list[PaperExtraction]) -> list[PaperExtraction]:
    """Most interesting articles first, then most similar to the RQs."""
    return sorted(
        papers,
        key=lambda p: (
            -(p.taxonomy.interest_score if p.taxonomy else 0),
            -(p.source_csv_row.max_sim or 0),
            p.paper_id,
        ),
    )


class SelectedEvent(Event):
    todo: list[CorpusPaper]
    summary: dict[str, Any]


class ProcessedEvent(Event):
    summary: dict[str, Any]


class ResultsSavedEvent(Event):
    results: Results


class ExploratoryWorkflow(Workflow):
    """Select the articles -> process them concurrently -> write results.json
    -> summarize them in the corpus CSV."""

    def __init__(
        self,
        config: ExploratoryConfig,
        llm: StructuredLLM | None,  # None for a dry run
        rqs: Mapping[str, str],
        openalex_key: str | None = None,
        **kwargs,
    ):
        super().__init__(timeout=None, **kwargs)
        self.config = config
        self.llm = llm
        if llm is None and not config.dry_run:
            raise ValueError("llm is required unless dry_run is set")
        self.results_path = config.out_dir / "results.json"
        # One working file per article: an interrupted run loses nothing
        self.papers_dir = config.cache_dir / "results"
        self.paper_workflow = PaperWorkflow(
            config,
            llm,
            rqs,
            PdfDownloader(config.cache_dir, api_key=openalex_key),
            ReferenceResolver(config.cache_dir, openalex_key),
        )

    def _restore_working_files(self) -> None:
        """Recreates the working files from results.json, if the cache was emptied.

        Raises:
            PipelineError: If results.json is unreadable, rather than overwriting it.
        """
        if not self.results_path.exists():
            return
        try:
            results = Results.model_validate_json(self.results_path.read_bytes())
        except ValidationError as e:
            raise PipelineError(
                f"{self.results_path} est illisible : corrige-le ou déplace-le"
            ) from e
        for paper in results.papers:
            path = self.papers_dir / f"{paper.paper_id}.json"
            if not path.exists():
                write_atomic(path, paper.model_dump_json(indent=2))

    def _existing(self, paper_id: str) -> PaperExtraction | None:
        path = self.papers_dir / f"{paper_id}.json"
        try:
            return PaperExtraction.model_validate_json(path.read_bytes())
        except FileNotFoundError:
            return None
        except ValidationError:
            log.warning("Résultat existant invalide : %s", path)
            return None

    def _is_done(self, paper_id: str) -> bool:
        """An article is done if it succeeded with the current model, prompts and parser."""
        existing = self._existing(paper_id)
        if existing is None or existing.audit.status != "success":
            return False
        audit = existing.audit
        return (
            (self.llm is None or audit.model == self.llm.model_name)
            and audit.prompt_version == prompts.PROMPT_VERSION
            and audit.parser_version == PARSER_VERSION
        )

    @step
    async def select(self, ev: StartEvent) -> SelectedEvent | StopEvent:
        c = self.config
        self._restore_working_files()
        corpus = load_corpus(c.input_csv)
        matching = select_papers(corpus, c.bucket, c.queries, c.arxiv_ids)
        todo = [
            p for p in matching if not (c.skip_existing and self._is_done(p.paper_id))
        ]
        skipped = len(matching) - len(todo)
        selected = todo[: c.limit] if c.limit else todo
        log.info(
            "%d lignes | %d correspondent aux filtres | %d déjà faits | %d à traiter%s",
            len(corpus),
            len(matching),
            skipped,
            len(selected),
            (
                f" (limite {c.limit}, {len(todo) - len(selected)} reportés)"
                if len(selected) < len(todo)
                else ""
            ),
        )
        if c.dry_run:
            for p in selected:
                log.info("%-16s %.3f  %s", p.paper_id, p.row.max_sim or 0, p.title[:90])
            log.info("Dry run : aucun téléchargement ni appel LLM")
            return StopEvent(result=selected)
        return SelectedEvent(
            todo=selected,
            summary={
                "run_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
                "n_rows": len(corpus),
                "n_matching": len(matching),
                "n_selected": len(selected),
                "n_skipped_existing": skipped,
            },
        )

    def _save(self, extraction: PaperExtraction) -> None:
        """Writes the result, unless it would replace a usable one with a failure."""
        if extraction.audit.status == "failed":
            existing = self._existing(extraction.paper_id)
            if existing and existing.audit.status != "failed":
                log.warning(
                    "[%s] échec : ancien résultat conservé", extraction.paper_id
                )
                return
        write_atomic(
            self.papers_dir / f"{extraction.paper_id}.json",
            extraction.model_dump_json(indent=2),
        )

    @step
    async def process(self, ev: SelectedEvent) -> ProcessedEvent:
        start = time.perf_counter()
        slots = asyncio.Semaphore(self.config.paper_concurrency)
        counts = {"success": 0, "partial": 0, "failed": 0}
        failures: dict[str, list[ErrorRecord]] = {}
        aborted: str | None = None
        consecutive = 0

        async def process_one(paper: CorpusPaper) -> None:
            nonlocal aborted, consecutive
            async with slots:
                if aborted:
                    return
                try:
                    result = await self.paper_workflow.run(
                        start_event=PaperStartEvent(paper=paper)
                    )
                    await asyncio.to_thread(self._save, result.extraction)
                except Exception as e:  # timeout of the article, disk error...
                    counts["failed"] += 1
                    failures[paper.paper_id] = [
                        ErrorRecord(step="run", message=safe_message(e))
                    ]
                    log.error("[%s] %s", paper.paper_id, safe_message(e))
                    return
                audit = result.extraction.audit
                counts[audit.status] += 1
                if audit.errors:
                    failures[paper.paper_id] = audit.errors
                log.info(
                    "[%s] %s | citations vérifiées : %s | %.0f s",
                    paper.paper_id,
                    audit.status,
                    (
                        "-"
                        if audit.verbatim_match_rate is None
                        else f"{audit.verbatim_match_rate:.0%}"
                    ),
                    audit.duration_s,
                )
                if result.config_error:
                    aborted = result.config_error
                elif result.llm_failed:
                    consecutive += 1
                    if consecutive >= self.config.max_consecutive_llm_failures:
                        aborted = (
                            f"{consecutive} articles de suite en échec LLM (quota ?)"
                        )
                elif audit.status == "success":
                    consecutive = 0
                if aborted:
                    log.error("Arrêt du lot : %s", aborted)

        await asyncio.gather(*(process_one(p) for p in ev.todo))
        return ProcessedEvent(
            summary=ev.summary
            | {f"n_{k}": v for k, v in counts.items()}
            | {
                "n_not_processed": len(ev.todo) - sum(counts.values()),
                "aborted_reason": aborted,
                "failures": failures,
                "duration_s": round(time.perf_counter() - start, 3),
            }
        )

    @step
    async def write_results(self, ev: ProcessedEvent) -> ResultsSavedEvent:
        papers = [self._existing(p.stem) for p in self.papers_dir.glob("*.json")]
        results = Results(
            last_run=RunSummary(
                **ev.summary,
                input_csv=str(self.config.input_csv),
                model=self.llm.model_name,
                prompt_version=prompts.PROMPT_VERSION,
                parser_version=PARSER_VERSION,
            ),
            papers=sort_papers([p for p in papers if p is not None]),
        )
        path = self.results_path
        write_atomic(path, results.model_dump_json(indent=2))
        run = results.last_run
        log.info(
            "%d réussis, %d partiels, %d en échec, %d non traités -> %s",
            run.n_success,
            run.n_partial,
            run.n_failed,
            run.n_not_processed,
            path,
        )
        return ResultsSavedEvent(results=results)

    @step
    async def update_corpus(self, ev: ResultsSavedEvent) -> StopEvent:
        """Adds the summary of every article to the corpus CSV."""
        path = self.config.input_csv
        try:
            n = await asyncio.to_thread(write_summaries, path, ev.results.papers)
            log.info("Colonne summary : %d articles résumés -> %s", n, path)
        except PipelineError as e:  # the results are safe, the next run will retry
            log.error("%s", e)
        return StopEvent(result=ev.results)
