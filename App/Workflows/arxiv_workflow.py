"""
This files contains all the needed Event and step for the
arxiv workflow.
"""

import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

from workflows import Workflow, step
from workflows.events import Event, StartEvent, StopEvent

import App.Tools.arxiv_tools as tools

# --------------------------------------------- Events


class IterationEvent(Event):
    current_iteration: int
    state: dict[str, Any]


class SearchArxivEvent(IterationEvent):
    pass


class DeduplicateArticlesEvent(IterationEvent):
    pass


class ScoreArticlesEvent(IterationEvent):
    pass


class ExtractCandidateTermEvent(IterationEvent):
    pass


class ScoringCitationEvent(IterationEvent):
    pass


class EndIterationEvent(IterationEvent):
    pass


class SaveEvent(IterationEvent):
    pass


class ArxivWorkflow(Workflow):

    def __init__(
        self,
        n_iters=2,
        max_per_filter=20,
        thresholds=None,
        anchors=tools.CORE_ANCHORS,
        expansion_buckets=("candidat",),
        top_k_terms=5,
        n_audit=5,
        with_citations=True,
        out_dir="outputs/llamaindex_workflow",
        dry_run=False,
        max_retries=3,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.n_iters = n_iters
        self.max_per_filter = max_per_filter
        self.anchors = anchors
        self.expansion_buckets = expansion_buckets
        self.top_k_terms = top_k_terms
        self.n_audit = n_audit
        self.with_citations = with_citations
        # Fake articles must never be merged into the real all.csv
        self.out_dir = Path(out_dir) / "dry_run" if dry_run else Path(out_dir)
        self.dry_run = dry_run
        self.max_retries = max_retries  # total number of searches, first one included

        self.embed, self.backend = tools.make_embedder(use_sbert=not dry_run)
        self.thresholds = {
            **tools.DEFAULT_THRESHOLDS[self.backend],
            **(thresholds or {}),
        }

    # 1. Initialize the state
    @step
    def start(self, ev: StartEvent) -> SearchArxivEvent:
        print(f"Backend : {self.backend} | seuils : {self.thresholds}")
        known = [] if self.dry_run else tools.load_records(self.out_dir / "all.csv")
        if known:
            print(f"{len(known)} articles déjà connus dans {self.out_dir / 'all.csv'}")
            if any(f"sim_{name.lower()}" not in known[0] for name in ev.rqs):
                print("Les RQs ont changé : nouveau scoring des articles connus")
                known = tools.score_abstracts_against_rqs(
                    known,
                    ev.rqs,
                    self.embed,
                    self.thresholds["candidat"],
                    self.thresholds["potentiel"],
                )
        state = {
            "rqs": ev.rqs,
            "filters": list(ev.seed_filters),
            "known_filters": list(ev.seed_filters),
            "known_articles": known,  # previous runs
            "all_articles": [],  # current run
            "attempt": 1,
            "offset": 0,
            "history": [],
        }
        return SearchArxivEvent(current_iteration=1, state=state)

    # 2. Search arXiv
    @step
    def search_arxiv(self, ev: SearchArxivEvent) -> DeduplicateArticlesEvent:
        it, filters = ev.current_iteration, ev.state["filters"]
        print(f"\n=== Itération {it}/{self.n_iters} | {len(filters)} filtres ===")
        failed = []
        if self.dry_run:
            raw = tools.FIXTURES[it - 1 :: self.n_iters]
        else:
            raw, failed = tools.fetch_arxiv_abstracts(
                filters,
                self.anchors,
                self.max_per_filter,
                offset=ev.state["offset"],
            )
        return DeduplicateArticlesEvent(
            current_iteration=it,
            state=ev.state | {"raw": raw, "failed_filters": failed},
        )

    # 3. Remove the duplicates, including the articles of the previous iterations and
    #    runs. If nothing is new, search deeper, up to `max_retries` searches in total.
    @step
    def deduplicate_articles(
        self, ev: DeduplicateArticlesEvent
    ) -> ScoreArticlesEvent | SearchArxivEvent | StopEvent:
        seen = ev.state["known_articles"] + ev.state["all_articles"]
        articles = tools.deduplicate(
            ev.state["raw"],
            {r["arxiv_id"] for r in seen},
            {tools.normalize(r["title"]) for r in seen},
        )
        if ev.state["known_articles"] and not ev.state["all_articles"] and not articles:
            return self._retry_or_stop(ev)
        return ScoreArticlesEvent(
            current_iteration=ev.current_iteration,
            state=ev.state | {"articles": articles},
        )

    def _retry_or_stop(
        self, ev: DeduplicateArticlesEvent
    ) -> SearchArxivEvent | StopEvent:
        """Searches the next arXiv results, or stops once the attempts are used up."""
        attempt, failed = ev.state["attempt"], ev.state["failed_filters"]
        print(f"Essai {attempt}/{self.max_retries} : aucun nouvel article")
        if failed:
            print(f"  [ATTENTION] {len(failed)} filtres en erreur sur arXiv")
        if attempt >= self.max_retries:
            print("Arrêt : nombre maximal d'essais atteint, fichiers inchangés")
            return StopEvent(
                result={"articles": ev.state["known_articles"], "history": []}
            )
        # If every query failed, these results were never read: do not skip them
        all_failed = len(failed) == len(ev.state["filters"])
        step_size = 0 if all_failed else self.max_per_filter
        return SearchArxivEvent(
            current_iteration=ev.current_iteration,
            state=ev.state
            | {"attempt": attempt + 1, "offset": ev.state["offset"] + step_size},
        )

    # 4. Score the abstracts against the RQs
    @step
    def score_articles(self, ev: ScoreArticlesEvent) -> ExtractCandidateTermEvent:
        scored = tools.score_abstracts_against_rqs(
            ev.state["articles"],
            ev.state["rqs"],
            self.embed,
            self.thresholds["candidat"],
            self.thresholds["potentiel"],
        )
        articles = [{"iteration": ev.current_iteration, **r} for r in scored]
        return ExtractCandidateTermEvent(
            current_iteration=ev.current_iteration,
            state=ev.state | {"articles": articles},
        )

    # 5. Extract the new filters from all the articles found so far
    @step
    def extract_candidate_terms(
        self, ev: ExtractCandidateTermEvent
    ) -> ScoringCitationEvent:
        new_terms = tools.extract_candidate_terms(
            ev.state["known_articles"]
            + ev.state["all_articles"]
            + ev.state["articles"],
            ev.state["rqs"],
            self.embed,
            ev.state["known_filters"],
            self.anchors,
            buckets=self.expansion_buckets,
            top_k=self.top_k_terms,
            min_term_sim=self.thresholds["term"],
        )
        return ScoringCitationEvent(
            current_iteration=ev.current_iteration,
            state=ev.state | {"new_terms": new_terms},
        )

    # 6. [Optional] Add the citations, type, source, publisher and institutions (OpenAlex)
    @step
    def scoring_citation(self, ev: ScoringCitationEvent) -> EndIterationEvent:
        articles = ev.state["articles"]
        if self.with_citations and not self.dry_run:
            articles = tools.add_citation_counts(
                articles, os.environ.get("OPENALEX_API_KEY")
            )
        return EndIterationEvent(
            current_iteration=ev.current_iteration,
            state=ev.state | {"articles": articles},
        )

    # 7. Save the iteration, then loop or finish
    @step
    def end_iteration(self, ev: EndIterationEvent) -> SearchArxivEvent | SaveEvent:
        it, state = ev.current_iteration, ev.state
        articles, new_terms = state["articles"], state["new_terms"]

        buckets = dict(Counter(r["bucket"] for r in articles))
        new_filters = [t["term"] for t in new_terms]
        print(
            f"Récupérés : {len(state['raw'])} | nouveaux : {len(articles)} | buckets : {buckets}"
        )
        print(f"Nouveaux filtres : {new_filters}")

        tools.save_records(articles, self.out_dir / f"iter_{it}", state["rqs"])
        tools.save_records(
            tools.sample_rejected_for_audit(articles, self.n_audit),
            self.out_dir / f"iter_{it}_audit",
            state["rqs"],
        )

        summary = {
            "iteration": it,
            "filters": state["filters"],
            "n_raw": len(state["raw"]),
            "n_new": len(articles),
            "buckets": buckets,
            "new_terms": new_terms,
        }
        state = state | {
            "all_articles": state["all_articles"] + articles,
            "history": state["history"] + [summary],
        }

        if it >= self.n_iters or not new_filters:
            return SaveEvent(current_iteration=it, state=state)

        state = state | {
            "filters": new_filters,
            "offset": 0,  # new filters: start from their first results
            "known_filters": state["known_filters"] + new_filters,
        }
        return SearchArxivEvent(current_iteration=it + 1, state=state)

    # 8. Save everything, after the articles of the previous runs
    @step
    def save(self, ev: SaveEvent) -> StopEvent:
        articles, history, rqs = (
            ev.state["known_articles"] + ev.state["all_articles"],
            ev.state["history"],
            ev.state["rqs"],
        )
        tools.save_records(articles, self.out_dir / "all", rqs)
        tools.save_selected(articles, rqs, self.out_dir / "articles_selectionnes.csv")
        (self.out_dir / "history.json").write_text(
            json.dumps(
                {
                    "backend": self.backend,
                    "thresholds": self.thresholds,
                    "iterations": history,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return StopEvent(result={"articles": articles, "history": history})
