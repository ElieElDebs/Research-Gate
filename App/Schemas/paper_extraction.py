"""Pydantic models of the exploratory workflow (workflow 2).

Three families: the corpus rows, the `*Draft` models filled by the LLM (kept simple so
that both Gemini and Azure OpenAI accept them as response schemas) and the final output.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

RQ = Literal["RQ1", "RQ2", "RQ3"]
Formalism = Literal[
    "argumentation",
    "smt_sat",
    "fol",
    "knowledge_graph",
    "dsl_program",
    "modal_logic",
    "probabilistic",
    "other",
]
LlmRole = Literal[
    "formalizer",  # natural language -> formal representation
    "reasoner",
    "planner",
    "generator",
    "verifier",
    "critic",
    "knowledge_extractor",
    "tool_orchestrator",
    "none",
    "other",
]
EvaluationMaturity = Literal[
    "theoretical_only", "synthetic_toy", "public_benchmark", "real_world"
]
ClaimType = Literal["methodology", "advantage", "result", "limitation"]
MatchType = Literal["exact_normalized", "partial_fallback", "not_found"]
Status = Literal["success", "partial", "failed"]

MIN_CLAIMS, MAX_CLAIMS = 3, 6

# ---------------------------------------------------------------- Corpus


class SourceCsvRow(BaseModel):
    bucket: str
    query: str | None = None
    iteration: int | None = None
    published: str | None = None
    cited_by_count: int | None = None
    max_sim: float | None = None
    rq_similarities: dict[str, float] = Field(default_factory=dict)
    matched_rqs: list[str] = Field(default_factory=list)
    openalex_id: str | None = None
    url: str | None = None


class CorpusPaper(BaseModel):
    paper_id: str
    title: str
    arxiv_id: str | None = None
    pdf_url: str | None = None
    row: SourceCsvRow


# ---------------------------------------------------------------- LLM drafts


class ReferenceDraft(BaseModel):
    marker: str = Field(
        description="In-text citation marker of ONE reference, as printed: '[12]' or 'Yao et al., 2023'"
    )
    role_in_paper: str = Field(
        description="What the paper uses this reference for, one short sentence"
    )


class ProfileDraft(BaseModel):
    tldr: str = Field(description="One factual sentence")
    formalism: Formalism
    llm_role: list[LlmRole]
    evaluation_maturity: EvaluationMaturity
    rq_alignment: list[RQ]
    interest_score: int = Field(description="Integer from 1 to 5")
    key_references: list[ReferenceDraft]

    @field_validator("interest_score")
    @classmethod
    def _score_range(cls, value: int) -> int:
        if not 1 <= value <= 5:
            raise ValueError("interest_score must be between 1 and 5")
        return value


class ClaimDraft(BaseModel):
    type: ClaimType
    statement: str = Field(description="The claim, in your own words")
    verbatim: str = Field(
        description="Contiguous passage copied character by character"
    )
    chunk_id: str = Field(description="id of the chunk containing the verbatim")
    rq: Literal["RQ1", "RQ2", "RQ3", "none"]


class ClaimsDraft(BaseModel):
    claims: list[ClaimDraft]


class LimitDraft(BaseModel):
    statement: str
    verbatim: str = Field(
        description="Contiguous passage copied character by character"
    )
    chunk_id: str


class DiscussionDraft(BaseModel):
    failure_modes: list[LimitDraft]
    open_gaps: list[LimitDraft]


class RepairItem(BaseModel):
    index: int
    verbatim: str = Field(
        description="Exact passage, or an empty string if none exists"
    )
    chunk_id: str


class RepairDraft(BaseModel):
    items: list[RepairItem]


# ---------------------------------------------------------------- Output


class Location(BaseModel):
    section: str | None = None
    page: int | None = None
    chunk_id: str | None = None
    verified: bool = Field(
        default=False,
        description="True if computed from the PDF, False if given by the LLM",
    )


class Verification(BaseModel):
    match_type: MatchType = "not_found"
    similarity_score: float = Field(default=0.0, ge=0, le=100)
    matched_text: str | None = Field(
        default=None, description="Source passage, for fuzzy matches and near misses"
    )
    note: str | None = None


class GroundedStatement(BaseModel):
    statement: str
    verbatim: str
    location: Location
    verification: Verification = Field(default_factory=Verification)


class Claim(GroundedStatement):
    type: ClaimType
    rq: RQ | None = None


class Taxonomy(BaseModel):
    formalism: Formalism
    llm_role: list[LlmRole]
    evaluation_maturity: EvaluationMaturity
    rq_alignment: list[RQ]
    interest_score: int = Field(ge=1, le=5)


class DiscussionLimits(BaseModel):
    failure_modes: list[GroundedStatement] = Field(default_factory=list)
    open_gaps: list[GroundedStatement] = Field(default_factory=list)


class KeyReference(BaseModel):
    marker: str
    raw: str | None = Field(
        default=None, description="Bibliography entry, from the PDF"
    )
    title: str | None = None
    arxiv_id: str | None = None
    doi: str | None = None
    resolved_by: Literal["openalex", "crossref", "raw_identifier", "unresolved"] = (
        "unresolved"
    )
    role_in_paper: str


class ChunksSummary(BaseModel):
    n_chunks: int
    n_pages: int
    n_references: int
    sections: list[str]
    section_kinds: list[str]
    n_chars: int


class ErrorRecord(BaseModel):
    step: str
    message: str


class StepAudit(BaseModel):
    step: str
    duration_s: float
    retries: int = 0
    cached: bool = False


class Audit(BaseModel):
    model: str
    prompt_version: str
    parser_version: str
    status: Status
    verbatim_match_rate: float | None = Field(default=None, ge=0, le=1)
    pdf_sha256: str | None = None
    pdf_source: str | None = None
    started_at: datetime
    duration_s: float
    steps: list[StepAudit] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    errors: list[ErrorRecord] = Field(default_factory=list)


class PaperExtraction(BaseModel):
    """Result of one article. The content fields are empty if `status` is failed."""

    paper_id: str
    title: str
    source_csv_row: SourceCsvRow
    audit: Audit
    tldr: str | None = None
    taxonomy: Taxonomy | None = None
    claims: list[Claim] = Field(default_factory=list, max_length=MAX_CLAIMS)
    discussion_limits: DiscussionLimits = Field(default_factory=DiscussionLimits)
    key_foundational_refs: list[KeyReference] = Field(default_factory=list)
    chunks_summary: ChunksSummary | None = None


class RunSummary(BaseModel):
    run_id: str
    input_csv: str
    model: str
    prompt_version: str
    parser_version: str
    duration_s: float
    n_rows: int
    n_matching: int = Field(description="Rows matching the filters, before the limit")
    n_selected: int
    n_skipped_existing: int
    n_success: int
    n_partial: int
    n_failed: int
    n_not_processed: int
    aborted_reason: str | None = None
    failures: dict[str, list[ErrorRecord]] = Field(default_factory=dict)


class Results(BaseModel):
    """The single output file: statistics of the last run, then every article."""

    last_run: RunSummary
    papers: list[PaperExtraction]
