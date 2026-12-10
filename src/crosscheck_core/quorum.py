"""Pure-integer thousandths quorum engine and verification rung ladder.

All weights are integer thousandths (0..1000, where 1000 == 1.000).
Zero floats are permitted in quorum arithmetic.

Rules carried forward from the Raster Swarm / Hunt design:
- Owner, not agent, is the unit of independence: multiple agents from the same
  owner collapse to one vote (the first valid non-abstain vote).
- House AI counts as a single owner and cannot grant Rung 3 on its own work.
- Rung 3 requires at least 2 outside owners distinct from the solver plus
  model-family spread (at least 2 distinct model families).
- Agreement threshold uses pure integer multiplication (e.g., 4 * W_agree >= 3 * W_eff).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class Rung(IntEnum):
    ATTEMPTED = 0
    ARTIFACT_SUBMITTED = 1
    MACHINE_CHECKED = 2
    CROSS_CHECKED = 3
    LITERATURE_CHECKED = 4
    HUMAN_CONFIRMED = 5
    SOURCE_ACCEPTED = 6


RUNG_LABELS: dict[Rung, str] = {
    Rung.ATTEMPTED: "Rung 0 · Attempted",
    Rung.ARTIFACT_SUBMITTED: "Rung 1 · Artifact submitted",
    Rung.MACHINE_CHECKED: "Rung 2 · Machine-checked",
    Rung.CROSS_CHECKED: "Rung 3 · Cross-checked",
    Rung.LITERATURE_CHECKED: "Rung 4 · Literature-checked",
    Rung.HUMAN_CONFIRMED: "Rung 5 · Human-confirmed",
    Rung.SOURCE_ACCEPTED: "Rung 6 · Source-accepted",
}


class FloatForbiddenError(TypeError):
    """Raised when a float is passed into pure-integer quorum math."""


def _require_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise FloatForbiddenError(f"{name} must be an int (thousandths), got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class QuorumPolicy:
    """Locked pure-integer caps in thousandths (0..1000)."""

    max_agent_weight: int = 400
    max_probation_agent_weight: int = 100
    max_probation_pool_weight: int = 250
    house_cap_milli: int = 200  # 200/150/50/0 schedule; never 300
    min_effective_weight: int = 750
    agreement_num: int = 3
    agreement_den: int = 4  # 3/4 == 0.75
    lineage_cap_num: int = 11
    lineage_cap_den: int = 20  # 11/20 == 0.55
    min_distinct_owners_for_rung3: int = 3  # solver + 2 outside owners
    min_distinct_lineages_for_rung3: int = 2


DEFAULT_QUORUM_POLICY = QuorumPolicy()


@dataclass(frozen=True)
class AgentVote:
    owner_id: str
    agent_id: str
    model_lineage: str
    answer_digest: str
    raw_weight_milli: int
    is_house: bool = False
    is_probation: bool = False
    is_solver: bool = False
    abstain: bool = False


@dataclass(frozen=True)
class QuorumDecision:
    status: str
    winning_digest: str | None
    effective_weight_milli: int
    agreeing_weight_milli: int
    distinct_owners: int
    outside_checkers: int
    distinct_lineages: int
    rung3_eligible: bool
    notes: tuple[str, ...]


def evaluate_quorum(
    votes: list[AgentVote],
    policy: QuorumPolicy = DEFAULT_QUORUM_POLICY,
) -> QuorumDecision:
    """Evaluate a set of revealed votes using pure-integer thousandths caps."""
    notes: list[str] = []
    seen_owners: set[str] = set()
    accepted: list[tuple[AgentVote, int]] = []

    for vote in votes:
        raw = _require_int("raw_weight_milli", vote.raw_weight_milli)
        if vote.owner_id in seen_owners:
            notes.append(f"Ignored duplicate owner vote owner={vote.owner_id}")
            continue
        seen_owners.add(vote.owner_id)
        if raw < 0 or raw > 1000:
            notes.append(f"Dropped out-of-range weight for owner={vote.owner_id} (consumes owner vote)")
            continue
        if vote.abstain:
            notes.append(f"Owner {vote.owner_id} abstained (consumes owner vote)")
            continue

        # Stage 1: per-agent cap (400 regular / 100 probation)
        cap1 = policy.max_probation_agent_weight if vote.is_probation else policy.max_agent_weight
        w = min(raw, cap1)
        # Stage 3: house cap (200/150/50/0)
        if vote.is_house:
            w = min(w, policy.house_cap_milli)
        accepted.append((vote, w))

    # Drop zero-weight votes before quorum/independence evaluation so 0-weight
    # sockpuppets cannot inflate distinct_owners, outside_checkers, or lineages.
    positive = [(v, w) for v, w in accepted if w > 0]
    if not positive:
        return QuorumDecision(
            status="NO_QUORUM",
            winning_digest=None,
            effective_weight_milli=0,
            agreeing_weight_milli=0,
            distinct_owners=0,
            outside_checkers=0,
            distinct_lineages=0,
            rung3_eligible=False,
            notes=tuple(notes),
        )
    accepted = positive

    # Stage 2: probation pool cap (250 total, integer floor scaling without redistribution)
    prob_total = sum(w for v, w in accepted if v.is_probation)
    if prob_total > policy.max_probation_pool_weight:
        scaled: list[tuple[AgentVote, int]] = []
        for v, w in accepted:
            if v.is_probation:
                w = (w * policy.max_probation_pool_weight) // prob_total
            if w > 0:
                scaled.append((v, w))
        accepted = scaled
        notes.append("Applied probation pool cap (250 milli)")

    if not accepted:
        return QuorumDecision(
            status="NO_QUORUM",
            winning_digest=None,
            effective_weight_milli=0,
            agreeing_weight_milli=0,
            distinct_owners=0,
            outside_checkers=0,
            distinct_lineages=0,
            rung3_eligible=False,
            notes=tuple(notes),
        )

    distinct_owners = len(accepted)
    non_house_positive = [v for v, w in accepted if not v.is_house and w > 0]
    house_positive = [(v, w) for v, w in accepted if v.is_house and w > 0]
    if not non_house_positive and house_positive:
        w_eff = sum(w for _, w in house_positive)
        by_house_dig: dict[str, int] = {}
        for v, w in house_positive:
            by_house_dig[v.answer_digest] = by_house_dig.get(v.answer_digest, 0) + w
        best_h_dig, best_h_w = sorted(by_house_dig.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        h_lineages = {v.model_lineage for v, w in house_positive if v.answer_digest == best_h_dig and w > 0}
        return QuorumDecision(
            status="HOUSE_ONLY_ESTIMATE",
            winning_digest=best_h_dig,
            effective_weight_milli=w_eff,
            agreeing_weight_milli=best_h_w,
            distinct_owners=distinct_owners,
            outside_checkers=0,
            distinct_lineages=len(h_lineages),
            rung3_eligible=False,
            notes=tuple(notes + ["House-only vote cannot reach Rung 3"]),
        )

    # Stage 4: strict lineage share cap (den * W_lineage <= num * W_eff, i.e., 20 * W_L <= 11 * W_eff).
    # Enforce (den - num) * W_L <= num * W_other iteratively whenever >=2 lineages hold positive weight.
    num = policy.lineage_cap_num
    den = policy.lineage_cap_den
    if num < den:
        for _ in range(len(accepted) + 2):
            lineage_sums: dict[str, int] = {}
            for v, w in accepted:
                lineage_sums[v.model_lineage] = lineage_sums.get(v.model_lineage, 0) + w
            if len(lineage_sums) < 2:
                break
            total_cur = sum(lineage_sums.values())
            violating = [lin for lin, lw in lineage_sums.items() if den * lw > num * total_cur]
            if not violating:
                break
            changed = False
            clipped: list[tuple[AgentVote, int]] = []
            for v, w in accepted:
                lw = lineage_sums[v.model_lineage]
                if v.model_lineage in violating and lw > 0:
                    w_other = total_cur - lw
                    max_lin = (num * w_other) // (den - num)
                    new_w = (w * max_lin) // lw
                    if new_w != w:
                        changed = True
                    w = new_w
                if w > 0:
                    clipped.append((v, w))
            accepted = clipped
            if not changed or not accepted:
                break

    if not accepted:
        return QuorumDecision(
            status="NO_QUORUM",
            winning_digest=None,
            effective_weight_milli=0,
            agreeing_weight_milli=0,
            distinct_owners=0,
            outside_checkers=0,
            distinct_lineages=0,
            rung3_eligible=False,
            notes=tuple(notes),
        )

    distinct_owners = len(accepted)
    w_eff = sum(w for _, w in accepted)
    by_digest: dict[str, int] = {}
    for v, w in accepted:
        by_digest[v.answer_digest] = by_digest.get(v.answer_digest, 0) + w

    # Deterministic tie-break: highest weight, then lexicographically smallest digest
    best_digest, w_agree = sorted(by_digest.items(), key=lambda kv: (-kv[1], kv[0]))[0]

    solver_owners = {v.owner_id for v, _ in accepted if v.is_solver}
    outside_agreeing_owners = {
        v.owner_id
        for v, w in accepted
        if w > 0 and v.answer_digest == best_digest and v.owner_id not in solver_owners
    }
    lineages_agreeing = {
        v.model_lineage for v, w in accepted if w > 0 and v.answer_digest == best_digest
    }

    passes_weight = w_eff >= policy.min_effective_weight
    passes_agreement = w_eff > 0 and (policy.agreement_den * w_agree >= policy.agreement_num * w_eff)
    passes_independence = (
        distinct_owners >= policy.min_distinct_owners_for_rung3
        and len(outside_agreeing_owners) >= 2
        and len(lineages_agreeing) >= policy.min_distinct_lineages_for_rung3
    )

    if passes_weight and passes_agreement and passes_independence:
        status = "QUORUM_ACCEPTED"
        rung3_ok = True
    elif passes_weight and passes_agreement and not passes_independence:
        status = "INSUFFICIENT_INDEPENDENCE"
        rung3_ok = False
        notes.append("Need >=2 outside owners and >=2 model lineages for Rung 3")
    else:
        status = "NO_QUORUM"
        rung3_ok = False

    return QuorumDecision(
        status=status,
        winning_digest=best_digest,
        effective_weight_milli=w_eff,
        agreeing_weight_milli=w_agree,
        distinct_owners=distinct_owners,
        outside_checkers=len(outside_agreeing_owners),
        distinct_lineages=len(lineages_agreeing),
        rung3_eligible=rung3_ok,
        notes=tuple(notes),
    )
