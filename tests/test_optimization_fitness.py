import math

import pytest

from jesse.modes.optimize_mode.fitness import (
    calculate_fitness_score,
    normalize_objective_value,
)


def test_objective_quality_starts_at_the_metric_neutral_value():
    assert normalize_objective_value(0, 0, 5) == 0
    assert normalize_objective_value(1, 1, 5) == 0
    assert normalize_objective_value(5, 0, 5) == 1
    assert normalize_objective_value(50, 0, 5) == 1


def test_fitness_strongly_penalizes_training_testing_divergence():
    overfit_score = calculate_fitness_score(6, 0.05, 50, 50, 0, 5)
    stable_score = calculate_fitness_score(3, 2, 50, 50, 0, 5)

    assert overfit_score == pytest.approx(0.001)
    assert stable_score > overfit_score * 300


def test_testing_improvement_is_bounded_by_training_quality():
    score = calculate_fitness_score(1, 2, 50, 50, 0, 5)

    assert score == pytest.approx(0.2)


def test_trade_count_can_change_fitness_by_at_most_ten_percent():
    low_trade_score = calculate_fitness_score(2, 2, 0, 50, 0, 5)
    target_trade_score = calculate_fitness_score(2, 2, 50, 50, 0, 5)
    excess_trade_score = calculate_fitness_score(2, 2, 500, 50, 0, 5)

    assert low_trade_score == pytest.approx(target_trade_score * 0.9)
    assert excess_trade_score == pytest.approx(target_trade_score)


def test_fitness_rejects_non_positive_or_non_finite_edge():
    assert calculate_fitness_score(2, 0, 50, 50, 0, 5) == 0
    assert calculate_fitness_score(2, -1, 50, 50, 0, 5) == 0
    assert calculate_fitness_score(2, math.nan, 50, 50, 0, 5) == 0
