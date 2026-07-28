import math
import json
from types import SimpleNamespace

import pytest

from jesse.services.optimization_usability import (
    add_ranked_candidate,
    calculate_usability,
)
from jesse.services.transformers import get_optimization_session_for_load_more


@pytest.mark.parametrize(
    ('objective', 'metric_key', 'training_value', 'testing_value'),
    [
        ('sharpe', 'sharpe_ratio', 2.5, 1.6),
        ('calmar', 'calmar_ratio', 3.8, 3.0),
        ('sortino', 'sortino_ratio', 4.0, 2.5),
        ('omega', 'omega_ratio', 1.7, 1.5),
    ],
)
def test_stable_trials_are_eligible_for_every_supported_ratio(
    objective,
    metric_key,
    training_value,
    testing_value,
):
    result = calculate_usability(
        {metric_key: training_value},
        {metric_key: testing_value},
        objective,
    )

    assert result['eligible'] is True
    assert result['score'] > 0
    assert result['retention'] > 0
    assert result['consistency_ratio'] <= 1.75


@pytest.mark.parametrize(
    ('objective', 'metric_key', 'training_value', 'testing_value'),
    [
        ('sharpe', 'sharpe_ratio', 6.0, 0.5),
        ('calmar', 'calmar_ratio', 6.68, 0.07),
        ('sortino', 'sortino_ratio', 8.0, 2.0),
        # Omega must compare edge above its neutral value of 1.
        ('omega', 'omega_ratio', 1.8, 1.2),
    ],
)
def test_degraded_trials_are_excluded_for_every_supported_ratio(
    objective,
    metric_key,
    training_value,
    testing_value,
):
    result = calculate_usability(
        {metric_key: training_value},
        {metric_key: testing_value},
        objective,
    )

    assert result['eligible'] is False
    assert result['consistency_ratio'] > 1.75


def test_omega_consistency_uses_edge_above_one():
    result = calculate_usability(
        {'omega_ratio': 1.8},
        {'omega_ratio': 1.2},
        'omega',
    )

    assert result['consistency_ratio'] == pytest.approx(4.0)
    assert result['retention'] == pytest.approx(0.25)


def test_testing_improvement_is_capped_by_training_quality():
    result = calculate_usability(
        {'sharpe_ratio': 1.0},
        {'sharpe_ratio': 2.0},
        'sharpe',
    )

    assert result['retention'] == 1
    assert result['score'] == pytest.approx(0.2)


def test_consistency_limit_is_configurable():
    metrics = ({'calmar_ratio': 1.9}, {'calmar_ratio': 1.0})

    strict = calculate_usability(*metrics, 'calmar', consistency_limit=1.75)
    lenient = calculate_usability(*metrics, 'calmar', consistency_limit=2.0)

    assert strict['eligible'] is False
    assert lenient['eligible'] is True


@pytest.mark.parametrize('value', [0, -1, math.nan, math.inf, None])
def test_non_positive_or_invalid_testing_edge_is_not_eligible(value):
    result = calculate_usability(
        {'sharpe_ratio': 2.0},
        {'sharpe_ratio': value},
        'sharpe',
    )

    assert result['eligible'] is False
    assert result['score'] == 0


def test_usability_ranking_is_independent_and_bounded():
    candidates = []
    for trial, score in [(1, 0.2), (2, 0.8), (3, 0.5), (4, 0.9)]:
        candidates = add_ranked_candidate(
            candidates,
            {'trial': trial, 'usability_value': score},
            'usability_value',
            limit=3,
        )

    assert [candidate['trial'] for candidate in candidates] == [4, 2, 3]


def test_session_transformer_exposes_both_independent_rankings(monkeypatch):
    monkeypatch.setattr(
        'jesse.services.transformers.jh.get_config',
        lambda path, default=None: 'sharpe',
    )
    fitness_trial = {
        'trial': 1,
        'params': {'period': 10},
        'fitness': 0.8,
        'dna': 'fitness-dna',
        'training_metrics': {'sharpe_ratio': 4.0},
        'testing_metrics': {'sharpe_ratio': 0.5},
    }
    usable_trial = {
        'trial': 2,
        'params': {'period': 20},
        'fitness': 0.5,
        'usability': 0.3,
        'retention': 0.8,
        'consistency_ratio': 1.25,
        'objective': 'sharpe',
        'dna': 'usable-dna',
        'training_metrics': {'sharpe_ratio': 2.0},
        'testing_metrics': {'sharpe_ratio': 1.6},
    }
    session = SimpleNamespace(
        id='session-id',
        status='finished',
        completed_trials=100,
        total_trials=100,
        created_at=1,
        updated_at=2,
        best_score=0.8,
        best_usability_score=0.3,
        best_trials=json.dumps([fitness_trial]),
        best_usable_trials=json.dumps([usable_trial]),
        objective_curve=None,
        state_json={},
        exception=None,
        traceback=None,
        title=None,
        description=None,
        strategy_codes=None,
    )

    transformed = get_optimization_session_for_load_more(session)

    assert transformed['best_candidates'][0]['trial'] == 'Trial 1'
    assert transformed['best_usable_candidates'][0]['trial'] == 'Trial 2'
    assert transformed['best_usable_candidates'][0]['usability'] == 0.3
    assert transformed['best_usable_candidates'][0]['consistency_ratio'] == 1.25
