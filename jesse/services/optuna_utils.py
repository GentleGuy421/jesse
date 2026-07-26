import optuna


def suggest_trial_params(trial: optuna.trial.Trial, strategy_hp: list) -> dict:
    hp = {}
    for param in strategy_hp:
        param_name = str(param['name'])
        param_type = param['type']
        if isinstance(param_type, type):
            param_type = param_type.__name__
        else:
            param_type = param_type.strip("'").strip('"')

        if param_type == 'int':
            hp[param_name] = trial.suggest_int(
                param_name,
                param['min'],
                param['max'],
                step=param.get('step') or 1,
            )
        elif param_type == 'float':
            hp[param_name] = trial.suggest_float(
                param_name,
                param['min'],
                param['max'],
                step=param.get('step'),
            )
        elif param_type == 'categorical':
            hp[param_name] = trial.suggest_categorical(param_name, param['options'])
        else:
            raise ValueError(f"Unsupported hyperparameter type: {param_type}")

    return hp


def ask_trial_params(
    study: optuna.study.Study,
    strategy_hp: list,
) -> tuple[optuna.trial.Trial, dict]:
    trial = study.ask()
    try:
        return trial, suggest_trial_params(trial, strategy_hp)
    except Exception:
        study.tell(
            trial,
            state=optuna.trial.TrialState.FAIL,
            skip_if_finished=True,
        )
        raise


def fail_running_trials(study: optuna.study.Study) -> int:
    running_trials = study.get_trials(
        deepcopy=False,
        states=(optuna.trial.TrialState.RUNNING,),
    )
    for trial in running_trials:
        study.tell(
            trial.number,
            state=optuna.trial.TrialState.FAIL,
            skip_if_finished=True,
        )

    return len(running_trials)
