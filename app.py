import asyncio
import os

from dotenv import load_dotenv

print("Loading env ...")

if not load_dotenv("./.env"):
    print("FATAL ERROR ... COULDN'T LOAD ENV FILE")
    print("EXITING ...")
    exit(-1)

from Configuration.config import RQS, SEED_FILTERS, _load_config_file

_load_config_file("./Configuration/configuration.json")

from App.Workflows.arxiv_workflow import ArxivWorkflow

N_ITERS: int = int(os.getenv("NUMBER_OF_ITERATION"))
MAX_PER_FILTER: int = int(os.getenv("MAX_ARTICLE_PER_FILTER"))
WITH_CITATION: bool = bool(int(os.getenv("WITH_CITATION_STEPS")))
DRY_RUN: bool = bool(int(os.getenv("DRY_RUN_ACTIVATED")))
TOP_FILTER_TERM: int = int(os.getenv("TOP_FILTER_TERMS"))
OUT_DIR: str = os.getenv("OUT_DIR")


print(f"type of N_ITER : {type(N_ITERS)}")

workflow: ArxivWorkflow = ArxivWorkflow(
    n_iters=N_ITERS if N_ITERS else 2,
    max_per_filter=MAX_PER_FILTER if MAX_PER_FILTER else 30,
    with_citations=WITH_CITATION,
    dry_run=DRY_RUN,
    timeout=None,
    top_k_terms=TOP_FILTER_TERM if TOP_FILTER_TERM else 5,
    out_dir=OUT_DIR,
)


async def main():
    return await workflow.run(seed_filters=SEED_FILTERS, rqs=RQS)


if __name__ == "__main__":
    result = asyncio.run(main())
