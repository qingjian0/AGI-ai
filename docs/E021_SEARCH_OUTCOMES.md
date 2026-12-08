# E021 — Distinguish planning failure from search-budget exhaustion

Status: structured search result API implemented; benchmark integration remains the next step.

A bounded planner returning only a plan or None conflates three cases: a fully exhausted reachable frontier, a depth cutoff, and an expansion-budget cutoff. The new search_plan API returns PlanSearchResult with FOUND, NO_PLAN, DEPTH_LIMIT, or EXPANSION_LIMIT, plus the expansion count.

The existing find_plan API remains a compatibility wrapper returning a plan or None. New evaluations should use search_plan so a budget-limited search is not counted as proof that a goal is unreachable.

NO_PLAN means no plan exists in the fully specified supplied symbolic model under the completed search. It does not establish global real-world unreachability. DEPTH_LIMIT is conservative: a state at the depth boundary remains unresolved even if it may have no useful successor.

The planner remains deterministic, fully observable, and unit-cost. The next integration step is to propagate these distinct outcomes into E015 and environment-level query evaluation.
