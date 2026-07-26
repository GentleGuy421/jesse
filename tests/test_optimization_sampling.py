import optuna
import pytest

from jesse.services.optuna_utils import (
    ask_trial_params,
    fail_running_trials,
    suggest_trial_params,
)


STRATEGY_HP = [
    {'name': 'period', 'type': int, 'min': 10, 'max': 30, 'step': 5},
    {'name': 'threshold', 'type': float, 'min': 0.1, 'max': 0.5, 'step': 0.1},
    {'name': 'mode', 'type': 'categorical', 'options': ['fast', 'slow']},
]


def test_trial_suggestions_support_all_strategy_parameter_types():
    study = optuna.create_study(
        direction='maximize',
        sampler=optuna.samplers.RandomSampler(seed=7),
    )
    trial = study.ask()

    params = suggest_trial_params(trial, STRATEGY_HP)
    study.tell(trial, 1.0)

    assert params['period'] in range(10, 31, 5)
    assert params['threshold'] == pytest.approx(
        round(params['threshold'] * 10) / 10
    )
    assert params['mode'] in ('fast', 'slow')


def test_tpe_uses_completed_fitness_to_focus_later_suggestions():
    study = optuna.create_study(
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=7, n_startup_trials=10),
    )
    strategy_hp = [
        {'name': 'period', 'type': int, 'min': 0, 'max': 100},
    ]
    suggestions = []

    for _ in range(60):
        trial = study.ask()
        params = suggest_trial_params(trial, strategy_hp)
        period = params['period']
        suggestions.append(period)
        study.tell(trial, -(period - 80) ** 2)

    startup_distance = sum(abs(value - 80) for value in suggestions[:10]) / 10
    final_distance = sum(abs(value - 80) for value in suggestions[-20:]) / 20

    assert final_distance < startup_distance / 2
    assert abs(study.best_params['period'] - 80) <= 2


def test_trials_can_finish_out_of_order_without_losing_feedback():
    study = optuna.create_study(
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=7),
    )
    strategy_hp = [
        {'name': 'period', 'type': int, 'min': 1, 'max': 20},
    ]
    trials = []

    for _ in range(4):
        trial = study.ask()
        params = suggest_trial_params(trial, strategy_hp)
        trials.append((trial, params))

    for trial, params in reversed(trials):
        study.tell(trial, float(params['period']))

    completed = study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))

    assert len(completed) == 4
    assert study.best_value == max(params['period'] for _, params in trials)


def test_interrupted_running_trials_are_marked_failed_on_resume():
    study = optuna.create_study(direction='maximize')
    completed_trial = study.ask()
    interrupted_trial = study.ask()
    study.tell(completed_trial, 1.0)

    failed_count = fail_running_trials(study)
    states = {trial.number: trial.state for trial in study.trials}

    assert failed_count == 1
    assert states[completed_trial.number] == optuna.trial.TrialState.COMPLETE
    assert states[interrupted_trial.number] == optuna.trial.TrialState.FAIL


def test_invalid_parameter_definition_does_not_leave_a_running_trial():
    study = optuna.create_study(direction='maximize')

    with pytest.raises(ValueError, match='Unsupported hyperparameter type'):
        ask_trial_params(study, [{'name': 'broken', 'type': 'date'}])

    assert study.trials[0].state == optuna.trial.TrialState.FAIL
