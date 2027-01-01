# Research Gate

Automated literature monitoring on arXiv. Starting from research questions (RQs) and seed keywords, the workflow collects articles, ranks them by similarity to the RQs, then extracts new keywords from the best matches to search again.

The bundled RQs cover neuro-symbolic autonomous agents: reasoning representation, verification and self-correction. You can [replace them with your own](#adapting-the-search-to-your-topic).

> This project is not affiliated with the ResearchGate website.

## Table of contents

- [How it works](#how-it-works)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Output](#output)
- [Workflow 2: structured extraction](#workflow-2-structured-extraction)
- [Project structure](#project-structure)
- [Known limitations](#known-limitations)
- [Development](#development)

## How it works

```mermaid
flowchart TD
    A[RQs + seed keywords] --> B[arXiv search]
    B --> C[Deduplication]
    C -- nothing new, attempts left --> B
    C -- nothing new, last attempt --> S[Stop, files unchanged]
    C --> D[Similarity scoring against the RQs]
    D --> E[New keyword extraction]
    E --> F[OpenAlex citations, optional]
    F --> G{Last iteration or<br/>no new keyword?}
    G -- no --> B
    G -- yes --> H[CSV and JSON export]
```

Each article is compared to the RQs using cosine similarity between embeddings (`all-MiniLM-L6-v2`). Its highest score determines its bucket:

| Bucket                  | Score with the default thresholds |
| ----------------------- | --------------------------------- |
| `candidat` (candidate)  | ≥ 0.40                            |
| `potentiel` (potential) | from 0.30 to 0.40                 |
| `rejete` (rejected)     | < 0.30                            |

If `all.csv` exists in the output folder, its articles are skipped: they are neither scored nor sent to OpenAlex again. When a search returns nothing new, the next results of each keyword are searched, up to `MAX_RETRIES` searches in total. As soon as at least one new article is found, the run continues normally and the new articles are added to `all.csv`.

Only `candidat` articles are used to extract new keywords and included in the final selection.

The steps are orchestrated with [LlamaIndex Workflows](https://github.com/run-llama/workflows-py).

## Installation

Requirements: Python 3.12 (the version used for development) and an Internet connection. The embedding model is downloaded on first launch.

```bash
git clone <repository-url>
cd <repository-folder>
python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Configuration

Create your two local configuration files from the examples. Both are ignored by Git.

```bash
cp .env-example .env
cp Configuration/configuration-example.json Configuration/configuration.json
```

### Environment variables (`.env`)

All variables are optional. If one is missing or invalid, its default is used: `2` iterations, `30` articles per keyword, citations enabled, dry run disabled, `5` new keywords, `3` search attempts and `./Data/Output` as `OUT_DIR`.

Do not put spaces around `=`: `docker run --env-file` rejects them.

| Variable                 | Description                                          | Example |
| ------------------------ | ---------------------------------------------------- | ------- |
| `NUMBER_OF_ITERATION`    | Maximum number of iterations                         | `2`     |
| `MAX_ARTICLE_PER_FILTER` | Maximum number of articles fetched per keyword       | `20`    |
| `WITH_CITATION_STEPS`    | `1` to add OpenAlex data, `0` otherwise              | `1`     |
| `DRY_RUN_ACTIVATED`      | `1` to test offline with fake articles, `0` otherwise | `0`     |
| `TOP_FILTER_TERMS`       | Maximum number of new keywords per iteration         | `5`     |
| `MAX_RETRIES`            | Maximum number of searches, first one included, while nothing new is found | `3` |
| `OPENALEX_API_KEY`       | OpenAlex API key, optional                           |         |

### Search settings (`Configuration/configuration.json`)

All keys are nested under `filters`:

| Key                   | Purpose                                                                                       |
| --------------------- | --------------------------------------------------------------------------------------------- |
| `arxiv_categories`    | arXiv categories to search                                                                    |
| `core_anchors`        | Terms required in the abstract: OR within a group, AND between groups                         |
| `embeding_thresholds` | Thresholds for buckets (`candidat`, `potentiel`) and keyword selection (`term`), per backend   |
| `blocklist`           | Space-separated words that must not appear in new keywords                                    |

The example file is deliberately minimal: extend `arxiv_categories` and `blocklist` in particular to get relevant results.

### Adapting the search to your topic

Edit the research questions (`RQS`) and seed keywords (`SEED_FILTERS`) in [`Configuration/config.py`](Configuration/config.py).

## Usage

To check your installation without calling arXiv or OpenAlex, set `DRY_RUN_ACTIVATED=1`, then run this command from the project root:

```bash
python app.py
```

When the run succeeds, the last line printed shows the number of selected articles and the path to `articles_selectionnes.csv`. Console messages are currently in French.

Then set `DRY_RUN_ACTIVATED` back to `0` and run the same command to perform a real search.

> [!WARNING]
> `all.csv`, `all.json` and `articles_selectionnes.csv` accumulate articles across runs. The `iter_<n>` files and `history.json` only describe the last run that found new articles: copy them if you want to keep them. To start from scratch, move or delete `all.csv`.

## Output

Files are written to `OUT_DIR` (`./Data/Output` by default), or to its `dry_run` subfolder for dry runs:

| File                          | Content                                                              |
| ----------------------------- | -------------------------------------------------------------------- |
| `articles_selectionnes.csv`   | **Main result**: `candidat` articles, from most to least similar     |
| `all.csv`, `all.json`         | All articles, including rejected ones                                |
| `iter_<n>.csv`, `.json`       | Articles found during iteration `n`                                  |
| `iter_<n>_audit.csv`, `.json` | Sample of rejected articles for manual review                        |
| `history.json`                | Thresholds, keywords and statistics for each iteration               |

`articles_selectionnes.csv` uses `;` as its delimiter; the other CSV files use `,`.

## Workflow 2: structured extraction

This workflow reads `all.csv`, downloads the PDF of each `candidat` article and writes all the results to a single validated JSON file.

```mermaid
flowchart TD
    A[all.csv] --> B[Filters, skip articles already done]
    B --> C[PDF download]
    C --> D[Parsing, sections, chunks]
    D --> P[Profile agent] & Q[Claims agent] & R[Discussion agent]
    P & Q & R --> V[Quote verification]
    V -- quotes not found, once --> X[Repair agent] --> V
    V --> F[Reference resolution: OpenAlex, Crossref]
    F --> J[results.json]
    J --> K[summary column of all.csv]
```

Only the four agents use an LLM. It is launched by `python app.py`, like workflow 1. Set these variables in `.env`:

```bash
ARXIV_WORKFLOW_ACTIVATED=0
EXPLORATORY_WORKFLOW_ACTIVATED=1
GEMINI_API_KEY=your-key
MAX_PAPERS=3
```

If both workflows are activated, they run one after the other: the second one then reads the updated `all.csv`.

| Variable | Description | Default |
| -------- | ----------- | ------- |
| `ARXIV_WORKFLOW_ACTIVATED` | `1` to run workflow 1 | `1` |
| `EXPLORATORY_WORKFLOW_ACTIVATED` | `1` to run workflow 2 | `0` |
| `DRY_RUN_ACTIVATED` | `1` to only list the articles workflow 2 would process, without any call | `0` |
| `MAX_PAPERS` | Articles processed per run, most similar to the RQs first; `0` for all | `10` |
| `SKIP_EXISTING` | `0` to redo the articles already done | `1` |
| `BUCKET_FILTER` | Bucket to process | `candidat` |
| `QUERY_FILTER`, `ARXIV_ID_FILTER` | Only these keywords or IDs, separated by `;` | all |
| `LLM_PROVIDER` | `gemini`, `azure` or `ollama` | `gemini` |
| `LLM_REQUESTS_PER_MINUTE`, `PAPER_CONCURRENCY` | LLM calls per minute, articles processed at the same time | `10`, `2` |

To switch to Azure OpenAI, set `LLM_PROVIDER=azure` and the five `AZURE_OPENAI_*` variables. `AZURE_OPENAI_MODEL` is the name of the underlying model, `AZURE_OPENAI_DEPLOYMENT` the name you gave to the deployment.

### Running locally with Ollama

With `LLM_PROVIDER=ollama`, no API key and no Internet connection are needed for the LLM calls. The model runs on your GPU.

1. Install [Ollama](https://ollama.com/download) and download a model: `ollama pull qwen2.5:7b-instruct`.
2. Set these variables in `.env`:

```bash
LLM_PROVIDER=ollama
LLM_REQUESTS_PER_MINUTE=60
PAPER_CONCURRENCY=1
# Optional, these are the defaults
OLLAMA_MODEL=qwen2.5:7b-instruct
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_CONTEXT_WINDOW=32768
```

| Variable | Why |
| -------- | --- |
| `PAPER_CONCURRENCY=1` | One GPU serves one model: parallel articles only queue up, and can exhaust the 10 GB of an RTX 3080 |
| `LLM_REQUESTS_PER_MINUTE=60` | `10` is a quota for cloud APIs; locally it only slows the run down |
| `OLLAMA_CONTEXT_WINDOW` | Size of the context of each call. Ollama truncates a longer prompt and silently drops its start, the system prompt included. `32768` is enough for a context of 100 000 characters (about 18 000 tokens with `qwen2.5:7b-instruct`, measured) |

The run stops at once if the server is not running or the model is not downloaded. While a run is active, check `ollama ps`: a `CPU` share in the `PROCESSOR` column means the model does not fully fit in VRAM, and the run will be very slow. With `qwen2.5:7b-instruct` and a 32768 context, the model uses about 9 GB of the RTX 3080's 10 GB and runs 100 % on the GPU. Models of 14 billion parameters or more will not fit alongside this context on 10 GB.

If the server runs in Docker, `localhost` is the container itself: set `OLLAMA_BASE_URL=http://host.docker.internal:11434` and make Ollama listen on all interfaces (`OLLAMA_HOST=0.0.0.0`).

| File in `OUT_DIR/exploratory/` | Content |
| ------------------------------ | ------- |
| `results.json`                 | Statistics of the last run (`last_run`), then the extraction and audit of every article (`papers`), see [the example of one article](docs/exploratory_example.json) |
| `logs/`                        | One log file per run |

- **Summary**: the last step fills the `summary` column of `all.csv` with a short text built from the JSON, without any LLM: TL;DR, interest score, RQs, taxonomy, claims, failure modes and open gaps. Statements whose quote was not found are left out. Workflow 1 keeps this column. Close `all.csv` in Excel during a run: otherwise the column is only updated by the next one.
- **Status**: `success`, `partial` (one step failed, the rest is usable) or `failed`. The last two are processed again by the next run.
- **Resuming**: run the same command again. PDFs, parsed texts, LLM answers, API responses and the result of each article are cached in `CACHE_DIR`. `results.json` is written at the end of the run and keeps the articles of previous runs. An article is redone if the model, the prompts or the parser changed.
- **Quotes**: each `verbatim` is searched in the PDF text. `exact_normalized` ignores case, white space, quotation marks, accents, ligatures and hyphenation. `partial_fallback` is a fuzzy match above `FUZZY_THRESHOLD`, refused if a number or a negation differs. `not_found` quotes are kept and must not be trusted.
- **References**: a title returned by an API is accepted only if it is printed in the bibliography entry.

After editing a prompt, change `PROMPT_VERSION`; after changing the parsing, change `PARSER_VERSION`.

## Project structure

```text
.
├── app.py                          # Entry point of both workflows
├── App/
│   ├── Tools/arxiv_tools.py        # Search, scoring, extraction, export
│   ├── Tools/                      # Workflow 2: corpus, PDF, quotes, references, LLM
│   ├── Prompts/, Schemas/          # Workflow 2: prompts and Pydantic models
│   └── Workflows/                  # arxiv_workflow.py, exploratory_workflow.py
├── Configuration/
│   ├── config.py                   # RQs, seed keywords, configuration loading
│   └── configuration-example.json  # Configuration template
├── docs/                           # Example of a workflow 2 output
├── tests/                          # Tests of workflow 2, offline
├── Notebooks/                      # Prototypes and experiments
├── .env-example                    # Environment variable template
├── requirements.txt                # Dependencies
└── requirements-dev.txt            # Development tools
```

## Known limitations

- **Uncalibrated thresholds**: the default values are a starting point. Use the `iter_<n>_audit` files to adjust them.
- **Fallback backend**: if the embedding model cannot be loaded, the program falls back to lexical similarity (`hashing`), which is less precise and has its own thresholds. The active backend is printed at startup.
- **Missing citations**: articles are matched to OpenAlex by title. An empty `cited_by_count` means that the article was not found or not queried, not that it has zero citations.
- **Frozen citations**: articles already in `all.csv` keep the citation counts of the run that found them.
- **Time range**: only articles submitted to arXiv since January 2020 are searched.

## Development

Run the tests with `python -m pytest`. The code is formatted with `black` and `isort`:

```bash
pip install -r requirements-dev.txt
isort --profile black app.py App Configuration
black app.py App Configuration
```
