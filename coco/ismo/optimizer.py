"""Conflict-aware greedy coordinate search over executable MIDI states."""

from dataclasses import asdict, dataclass, field
import math

from coco.music.midi import canonical
from coco.ismo.operators import candidates
from coco.ismo.scoring import Evaluator
from coco.ismo.targets import ATTRIBUTES
from coco.rules.templates import template


@dataclass
class Config:
    iterations: int = 20
    max_candidates: int = 5
    weights: dict = field(default_factory=lambda: {k: 1. for k in ATTRIBUTES})
    w_local: float = 1.
    w_global: float = 1.
    gamma: tuple = (1/3, 1/3, 1/3)
    tolerances: dict = field(default_factory=lambda: {
        "key": 0., "tempo": .001, "chord_progression": 0.,
        "rhythmic_intensity": .04, "instrumentation": 0., "mood": .3, "genre": .3})
    chord_cost: str = "binary"
    freeze_satisfied: bool = False
    max_regression: float | None = None
    repair_bundle: bool = False
    try_other_attributes: bool = False

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        defaults = cls()
        for name in ("weights", "tolerances"):
            if name in data:
                if not isinstance(data[name], dict) or set(data[name]) - set(ATTRIBUTES):
                    raise ValueError(f"Invalid {name}")
                data[name] = {**getattr(defaults, name), **data[name]}
        if "gamma" in data:
            data["gamma"] = tuple(data["gamma"])
        unknown = set(data) - set(defaults.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown optimization settings: {sorted(unknown)}")
        result = cls(**data)
        result.validate()
        return result

    def validate(self):
        for key, low, high in (("iterations", 1, 1000), ("max_candidates", 1, 5)):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
                raise ValueError(f"{key} must be an integer in [{low}, {high}]")
        for mapping in (self.weights, self.tolerances):
            if set(mapping) != set(ATTRIBUTES):
                raise ValueError("Configure exactly seven attribute weights/tolerances")
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
                   for v in mapping.values()):
                raise ValueError("Weights/tolerances must be finite and nonnegative")
        for v in (self.w_local, self.w_global, *self.gamma):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                raise ValueError("Distance weights must be finite and nonnegative")
        if len(self.gamma) != 3 or abs(sum(self.gamma) - 1) > 1e-8:
            raise ValueError("gamma must contain three nonnegative weights summing to 1")
        if any(v > 1 for v in self.tolerances.values()):
            raise ValueError("Tolerances must be in [0, 1]")
        if self.chord_cost not in {"binary", "fraction"}:
            raise ValueError("chord_cost must be binary (paper) or fraction (extension)")
        for name in ("freeze_satisfied", "repair_bundle", "try_other_attributes"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be boolean")
        if self.max_regression is not None and (isinstance(self.max_regression, bool) or
                not isinstance(self.max_regression, (int, float)) or
                not math.isfinite(self.max_regression) or self.max_regression < 0):
            raise ValueError("max_regression must be nonnegative or null")


def optimize(initial, targets, config=None, soft_scorer=None, project=None):
    config = config or Config()
    config.validate()
    original = canonical(initial)
    current = project(original) if project else original
    evaluate = Evaluator(original, targets, config, soft_scorer)
    before = evaluate(current)
    trace, reason = [], "iteration_budget"
    initial_costs = dict(before.costs)
    for iteration in range(config.iterations):
        base = evaluate(current)
        unmet = [a for a in ATTRIBUTES if base.costs[a] > config.tolerances[a] + 1e-12]
        if not unmet:
            reason = "all_configured_targets_satisfied"
            break
        ranked = sorted(unmet, key=lambda a: -config.weights[a] * base.costs[a])
        if not config.try_other_attributes:
            ranked = ranked[:1]
        accepted = False
        for selected in ranked:
            trials = []
            best, best_eval, best_name = current, base, None
            editable = project.editable(current) if project else current
            for name, proposal in candidates(editable, targets, selected, config.max_candidates, config.repair_bundle):
                if project:
                    proposal = project(proposal)
                measurement = evaluate(proposal)
                rejected = []
                if measurement.objective >= base.objective - 1e-10:
                    rejected.append("no_global_improvement")
                if config.freeze_satisfied:
                    rejected += ["frozen:" + a for a in ATTRIBUTES
                        if base.costs[a] <= config.tolerances[a] + 1e-12
                        and measurement.costs[a] > config.tolerances[a] + 1e-12]
                if config.max_regression is not None:
                    rejected += ["regression:" + a for a in ATTRIBUTES
                        if measurement.costs[a] > initial_costs[a] + config.max_regression + 1e-12]
                trials.append({"operator": name, **asdict(measurement), "rejected": rejected})
                if not rejected and measurement.objective < best_eval.objective:
                    best, best_eval, best_name = proposal, measurement, name
            accepted = best_name is not None
            trace.append({"iteration": iteration + 1, "selected_attribute": selected,
                "before": asdict(base), "trials": trials, "accepted_operator": best_name,
                "after": asdict(best_eval)})
            if accepted:
                current = best
                break
        if not accepted:
            reason = "no_admissible_global_improvement"
            break
    final = evaluate(current)
    unmet = {a: {"cost": c, "tolerance": config.tolerances[a]} for a, c in final.costs.items()
             if c > config.tolerances[a] + 1e-12}
    # Last-iteration success must not be mislabeled as budget exhaustion.
    if not unmet:
        reason = "all_configured_targets_satisfied"
    report = {
        "implementation": "New ISMO implementation; not recovered original experimental code",
        "soft_backend": evaluate.soft.name,
        "audio_classifier_used": evaluate.soft.perceptual,
        "perceptual_alignment_guaranteed": False,
        "active_attributes": [a for a in ATTRIBUTES if a in targets.active],
        "inactive_costs_are_not_evaluated_targets": True,
        "soft_rules": {a: template(getattr(targets, a), a) for a in ("mood", "genre") if a in targets.active},
        "all_configured_targets_satisfied": not unmet,
        "stop_reason": reason, "unmet": unmet, "config": asdict(config),
        "initial": asdict(before), "final": asdict(final),
        "unique_candidates_evaluated": len(evaluate.cache), "trace": trace,
    }
    return current, report
