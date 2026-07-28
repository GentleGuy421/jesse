from math import isfinite, sqrt
from typing import Optional


DEFAULT_CONSISTENCY_LIMIT = 1.75
DEFAULT_USABILITY_CANDIDATES_COUNT = 30

OBJECTIVE_SPECS = {
    'sharpe': ('sharpe_ratio', 0.0, 5.0),
    'calmar': ('calmar_ratio', 0.0, 30.0),
    'sortino': ('sortino_ratio', 0.0, 15.0),
    'omega': ('omega_ratio', 1.0, 5.0),
    'serenity': ('serenity_index', 0.0, 15.0),
    'smart sharpe': ('smart_sharpe', 0.0, 5.0),
    'smart sortino': ('smart_sortino', 0.0, 15.0),
}


def objective_metric_key(objective_function: str) -> str:
    objective = objective_function.lower()
    if objective not in OBJECTIVE_SPECS:
        raise ValueError(f'Unsupported optimization objective: {objective_function}')
    return OBJECTIVE_SPECS[objective][0]


def calculate_usability(
    training_metrics: dict,
    testing_metrics: dict,
    objective_function: str,
    consistency_limit: float = DEFAULT_CONSISTENCY_LIMIT,
) -> dict:
    """
    Score how well an optimization trial retained its objective edge.

    This score is intentionally separate from fitness. It must never be passed
    back to the optimizer because testing metrics are validation evidence, not
    part of the training objective.
    """
    if consistency_limit < 1:
        raise ValueError('consistency_limit must be greater than or equal to 1')

    objective = objective_function.lower()
    if objective not in OBJECTIVE_SPECS:
        raise ValueError(f'Unsupported optimization objective: {objective_function}')

    metric_key, neutral_value, target_value = OBJECTIVE_SPECS[objective]
    training_value = _finite_metric(training_metrics.get(metric_key))
    testing_value = _finite_metric(testing_metrics.get(metric_key))

    result = {
        'objective': objective,
        'metric_key': metric_key,
        'training_value': training_value,
        'testing_value': testing_value,
        'retention': 0.0,
        'consistency_ratio': None,
        'score': 0.0,
        'eligible': False,
    }
    if training_value is None or testing_value is None:
        return result

    training_quality = _normalize_quality(training_value, neutral_value, target_value)
    testing_quality = _normalize_quality(testing_value, neutral_value, target_value)
    if training_quality <= 0 or testing_quality <= 0:
        return result

    retention = min(testing_quality / training_quality, 1.0)
    consistency_ratio = training_quality / testing_quality
    robust_quality = min(training_quality, testing_quality)

    result.update({
        'retention': retention,
        'consistency_ratio': consistency_ratio,
        'score': robust_quality * sqrt(retention),
        'eligible': consistency_ratio <= consistency_limit,
    })
    return result


def add_ranked_candidate(
    candidates: list,
    candidate: dict,
    score_key: str,
    limit: int,
) -> list:
    """Return an independently ranked, bounded candidate list."""
    if limit < 1:
        return []

    ranked = [item for item in candidates if item.get('trial') != candidate.get('trial')]
    ranked.append(candidate)
    ranked.sort(
        key=lambda item: (
            item.get(score_key, float('-inf')),
            -item.get('trial', 0),
        ),
        reverse=True,
    )
    return ranked[:limit]


def _finite_metric(value) -> Optional[float]:
    if not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if isfinite(value) else None


def _normalize_quality(value: float, neutral_value: float, target_value: float) -> float:
    quality = (value - neutral_value) / (target_value - neutral_value)
    return max(0.0, min(quality, 1.0))
