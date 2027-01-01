import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv

print("Loading env ...")

# The .env file is optional: in Docker, variables come from `--env-file` or `-e`.
# Variables that are already set take precedence over the file.
if not load_dotenv("./.env"):
    print("No .env file loaded, using environment variables and default values")

from Configuration.config import RQS, SEED_FILTERS, _load_config_file

_load_config_file("./Configuration/configuration.json")


def _env_int(name: str, default: int) -> int:
    """Read an integer variable, or return the default if it is missing or invalid."""
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        print(f"[WARNING] {name}={value!r} is not an integer, using {default}")
        return default


def _env_list(name: str) -> list[str]:
    """Read a list of values separated by semicolons."""
    return [v.strip() for v in os.getenv(name, "").split(";") if v.strip()]


N_ITERS: int = _env_int("NUMBER_OF_ITERATION", 2)
MAX_PER_FILTER: int = _env_int("MAX_ARTICLE_PER_FILTER", 30)
WITH_CITATION: bool = bool(_env_int("WITH_CITATION_STEPS", 1))
DRY_RUN: bool = bool(_env_int("DRY_RUN_ACTIVATED", 0))
TOP_FILTER_TERM: int = _env_int("TOP_FILTER_TERMS", 5)
# Total number of searches (first one included) while no new article is found
MAX_RETRIES: int = max(1, _env_int("MAX_RETRIES", 3))
OUT_DIR: str = os.getenv("OUT_DIR") or "./Data/Output"

# Workflows to run. If both are activated, the second one reads the results of the first.
RUN_ARXIV: bool = bool(_env_int("ARXIV_WORKFLOW_ACTIVATED", 1))
RUN_EXPLORATORY: bool = bool(_env_int("EXPLORATORY_WORKFLOW_ACTIVATED", 0))


async def run_arxiv():
    """Workflow 1: search arXiv and build all.csv."""
    from App.Workflows.arxiv_workflow import ArxivWorkflow

    workflow = ArxivWorkflow(
        n_iters=N_ITERS if N_ITERS else 2,
        max_per_filter=MAX_PER_FILTER if MAX_PER_FILTER else 30,
        with_citations=WITH_CITATION,
        dry_run=DRY_RUN,
        timeout=None,
        top_k_terms=TOP_FILTER_TERM if TOP_FILTER_TERM else 5,
        out_dir=OUT_DIR,
        max_retries=MAX_RETRIES,
    )
    return await workflow.run(seed_filters=SEED_FILTERS, rqs=RQS)


async def run_exploratory():
    """Workflow 2: read the PDFs of all.csv and write results.json."""
    from App.Tools.llm_tools import StructuredLLM, make_llm
    from App.Workflows.exploratory_workflow import (
        ExploratoryConfig,
        ExploratoryWorkflow,
        setup_logs,
    )

    config = ExploratoryConfig(
        input_csv=Path(OUT_DIR) / "all.csv",
        out_dir=Path(OUT_DIR) / "exploratory",
        cache_dir=Path(os.getenv("CACHE_DIR") or "./Data/Cache"),
        bucket=os.getenv("BUCKET_FILTER") or "candidat",
        queries=_env_list("QUERY_FILTER"),
        arxiv_ids=_env_list("ARXIV_ID_FILTER"),
        limit=max(0, _env_int("MAX_PAPERS", 10)),
        skip_existing=bool(_env_int("SKIP_EXISTING", 1)),
        paper_concurrency=max(1, _env_int("PAPER_CONCURRENCY", 2)),
        fuzzy_threshold=_env_int("FUZZY_THRESHOLD", 90),
        dry_run=DRY_RUN,
    )
    setup_logs(config.out_dir)
    llm = None
    if not DRY_RUN:  # a dry run only lists the selected articles
        client, model_name = make_llm(os.getenv("LLM_PROVIDER") or "gemini")
        llm = StructuredLLM(
            client,
            model_name,
            config.cache_dir,
            requests_per_minute=max(1, _env_int("LLM_REQUESTS_PER_MINUTE", 10)),
        )
    workflow = ExploratoryWorkflow(
        config,
        llm,
        RQS,
        openalex_key=os.getenv("OPENALEX_API_KEY"),
    )
    return await workflow.run()


async def main():
    if not RUN_ARXIV and not RUN_EXPLORATORY:
        print("Aucun workflow activé, voir ARXIV_WORKFLOW_ACTIVATED dans .env")
    if RUN_ARXIV:
        await run_arxiv()
    if RUN_EXPLORATORY:
        await run_exploratory()


if __name__ == "__main__":
    asyncio.run(main())
