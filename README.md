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
- [Project structure](#project-structure)
- [Known limitations](#known-limitations)
- [Development](#development)

## How it works

```mermaid
flowchart TD
    A[RQs + seed keywords] --> B[arXiv search]
    B --> C[Deduplication]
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

All variables are optional. If one is missing or invalid, its default is used: `2` iterations, `30` articles per keyword, citations enabled, dry run disabled, `5` new keywords and `./Data/Output` as `OUT_DIR`.

Do not put spaces around `=`: `docker run --env-file` rejects them.

| Variable                 | Description                                          | Example |
| ------------------------ | ---------------------------------------------------- | ------- |
| `NUMBER_OF_ITERATION`    | Maximum number of iterations                         | `2`     |
| `MAX_ARTICLE_PER_FILTER` | Maximum number of articles fetched per keyword       | `20`    |
| `WITH_CITATION_STEPS`    | `1` to add OpenAlex data, `0` otherwise              | `1`     |
| `DRY_RUN_ACTIVATED`      | `1` to test offline with fake articles, `0` otherwise | `0`     |
| `TOP_FILTER_TERMS`       | Maximum number of new keywords per iteration         | `5`     |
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
> Every run, including dry runs, overwrites files of the same name from the previous one. Copy any results you want to keep.

## Output

Files are written to `outputs/llamaindex_workflow/`:

| File                          | Content                                                              |
| ----------------------------- | -------------------------------------------------------------------- |
| `articles_selectionnes.csv`   | **Main result**: `candidat` articles, from most to least similar     |
| `all.csv`, `all.json`         | All articles, including rejected ones                                |
| `iter_<n>.csv`, `.json`       | Articles found during iteration `n`                                  |
| `iter_<n>_audit.csv`, `.json` | Sample of rejected articles for manual review                        |
| `history.json`                | Thresholds, keywords and statistics for each iteration               |

`articles_selectionnes.csv` uses `;` as its delimiter; the other CSV files use `,`.

## Project structure

```text
.
├── app.py                          # Entry point
├── App/
│   ├── Tools/arxiv_tools.py        # Search, scoring, extraction, export
│   └── Workflows/arxiv_workflow.py # Workflow steps
├── Configuration/
│   ├── config.py                   # RQs, seed keywords, configuration loading
│   └── configuration-example.json  # Configuration template
├── Notebooks/                      # Prototypes and experiments
├── .env-example                    # Environment variable template
├── requirements.txt                # Dependencies
└── requirements-dev.txt            # Development tools
```

## Known limitations

- **Uncalibrated thresholds**: the default values are a starting point. Use the `iter_<n>_audit` files to adjust them.
- **Fallback backend**: if the embedding model cannot be loaded, the program falls back to lexical similarity (`hashing`), which is less precise and has its own thresholds. The active backend is printed at startup.
- **Missing citations**: articles are matched to OpenAlex by title. An empty `cited_by_count` means that the article was not found or not queried, not that it has zero citations.
- **Time range**: only articles submitted to arXiv since January 2020 are searched.

## Development

The code is formatted with `black` and `isort`:

```bash
pip install -r requirements-dev.txt
isort --profile black app.py App Configuration
black app.py App Configuration
```
