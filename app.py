import asyncio
import os

from dotenv import load_dotenv

print("Loading env ...")

# The .env file is optional: in Docker, variables come from `--env-file` or `-e`.
# Variables that are already set take precedence over the file.
if not load_dotenv("./.env"):
    print("No .env file loaded, using environment variables and default values")

from Configuration.config import RQS, SEED_FILTERS, _load_config_file

_load_config_file("./Configuration/configuration.json")

from App.Workflows.arxiv_workflow import ArxivWorkflow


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


N_ITERS: int = _env_int("NUMBER_OF_ITERATION", 2)
MAX_PER_FILTER: int = _env_int("MAX_ARTICLE_PER_FILTER", 30)
WITH_CITATION: bool = bool(_env_int("WITH_CITATION_STEPS", 1))
DRY_RUN: bool = bool(_env_int("DRY_RUN_ACTIVATED", 0))
TOP_FILTER_TERM: int = _env_int("TOP_FILTER_TERMS", 5)
# Total number of searches (first one included) while no new article is found
MAX_RETRIES: int = max(1, _env_int("MAX_RETRIES", 3))
OUT_DIR: str = os.getenv("OUT_DIR") or "./Data/Output"


workflow: ArxivWorkflow = ArxivWorkflow(
    n_iters=N_ITERS if N_ITERS else 2,
    max_per_filter=MAX_PER_FILTER if MAX_PER_FILTER else 30,
    with_citations=WITH_CITATION,
    dry_run=DRY_RUN,
    timeout=None,
    top_k_terms=TOP_FILTER_TERM if TOP_FILTER_TERM else 5,
    out_dir=OUT_DIR,
    max_retries=MAX_RETRIES,
)


async def main():
    return await workflow.run(seed_filters=SEED_FILTERS, rqs=RQS)


if __name__ == "__main__":
    result = asyncio.run(main())
