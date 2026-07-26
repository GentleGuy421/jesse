import sys
from math import sqrt
import jesse.helpers as jh
from jesse.research.backtest import _isolated_backtest as isolated_backtest
from jesse.services import logger
import numpy as np
from jesse import exceptions


MIN_FITNESS = 0.0001
TRADE_COUNT_WEIGHT = 0.1
OBJECTIVE_SPECS = {
    'sharpe': ('sharpe_ratio', 0.0, 5.0),
    'calmar': ('calmar_ratio', 0.0, 30.0),
    'sortino': ('sortino_ratio', 0.0, 15.0),
    'omega': ('omega_ratio', 1.0, 5.0),
    'serenity': ('serenity_index', 0.0, 15.0),
    'smart sharpe': ('smart_sharpe', 0.0, 5.0),
    'smart sortino': ('smart_sortino', 0.0, 15.0),
}


def normalize_objective_value(value: float, neutral_value: float, target_value: float) -> float:
    if not np.isfinite(value):
        return 0.0

    return float(np.clip(
        (value - neutral_value) / (target_value - neutral_value),
        0.0,
        1.0,
    ))


def calculate_fitness_score(
        training_ratio: float,
        testing_ratio: float,
        training_total: int,
        optimal_total: int,
        neutral_value: float,
        target_value: float,
) -> float:
    training_quality = normalize_objective_value(training_ratio, neutral_value, target_value)
    testing_quality = normalize_objective_value(testing_ratio, neutral_value, target_value)
    if training_quality == 0 or testing_quality == 0:
        return 0.0

    retention = min(testing_quality / training_quality, 1.0)
    robust_quality = min(training_quality, testing_quality)
    trade_saturation = float(np.clip(
        training_total / max(optimal_total, 1),
        0.0,
        1.0,
    ))
    trade_factor = 1 - TRADE_COUNT_WEIGHT + TRADE_COUNT_WEIGHT * trade_saturation

    return robust_quality * sqrt(retention) * trade_factor


def _formatted_inputs_for_isolated_backtest(user_config, routes):
    # Format input parameters required for backtest simulation
    return {
        'starting_balance': user_config['exchange']['balance'],
        'fee': user_config['exchange']['fee'],
        'type': user_config['exchange']['type'],
        'futures_leverage': user_config['exchange']['futures_leverage'],
        'futures_leverage_mode': user_config['exchange']['futures_leverage_mode'],
        'exchange': routes[0]['exchange'],
        'warm_up_candles': jh.get_config('env.data.warmup_candles_num')
    }


def get_fitness(
        user_config: dict, routes: list, data_routes: list, strategy_hp, hp: dict,
        training_warmup_candles: dict, training_candles: dict,
        testing_warmup_candles: dict, testing_candles: dict, optimal_total: int, fast_mode: bool, session_id
) -> tuple:
    """
    Evaluates the fitness (i.e. backtest performance) of the strategy
    using the given hyperparameters (hp). The fitness score is calculated based on the backtest results.
    """
    try:
        inputs = _formatted_inputs_for_isolated_backtest(user_config, routes)
        # Run backtest simulation for the training data using the suggested hyperparameters
        training_metrics = isolated_backtest(
            inputs,
            routes,
            data_routes,
            candles=training_candles,
            warmup_candles=training_warmup_candles,
            hyperparameters=hp,
            fast_mode=fast_mode
        )['metrics']

        objective_function_config = jh.get_config('env.optimization.objective_function', 'sharpe')
        if objective_function_config not in OBJECTIVE_SPECS:
            raise ValueError(
                f'The entered ratio configuration `{objective_function_config}` for the optimization is unknown. '
                f'Choose between sharpe, calmar, sortino, serenity, smart sharpe, smart sortino and omega.'
            )

        metric_key, neutral_value, target_value = OBJECTIVE_SPECS[objective_function_config]
        training_ratio = training_metrics[metric_key]
        training_quality = normalize_objective_value(training_ratio, neutral_value, target_value)
        if training_quality == 0:
            logger.log_optimize_mode(
                f"Training {objective_function_config} has no positive edge: {training_ratio}",
                session_id,
            )
            return MIN_FITNESS, training_metrics, {}

        testing_metrics = isolated_backtest(
            inputs,
            routes,
            data_routes,
            candles=testing_candles,
            warmup_candles=testing_warmup_candles,
            hyperparameters=hp,
            fast_mode=fast_mode
        )['metrics']
        testing_ratio = testing_metrics[metric_key]

        score = calculate_fitness_score(
            training_ratio,
            testing_ratio,
            training_metrics['total'],
            optimal_total,
            neutral_value,
            target_value,
        )
        if not np.isfinite(score) or score <= 0:
            score = MIN_FITNESS
            logger.log_optimize_mode(
                f"hp configuration has no robust edge => {objective_function_config}: "
                f"{training_ratio} / {testing_ratio}",
                session_id,
            )
        else:
            logger.log_optimize_mode(
                f"hp config is usable => {objective_function_config}: "
                f"{round(training_ratio, 2)} / {round(testing_ratio, 2)}, "
                f"fitness: {round(score, 4)}, total: {training_metrics['total']}",
                session_id,
            )

        return score, training_metrics, testing_metrics

    except exceptions.RouteNotFound as e:
        raise e
    except Exception as e:
        import sys, traceback
        exc_type, exc_value, exc_traceback = sys.exc_info()
        traceback_details = {
            "filename": exc_traceback.tb_frame.f_code.co_filename,
            "line": exc_traceback.tb_lineno,
            "name": exc_traceback.tb_frame.f_code.co_name,
            "type": exc_type.__name__,
            "message": str(e)
        }
        logger.log_optimize_mode(f"Trial evaluation failed: {traceback_details}", session_id)
        return MIN_FITNESS, {}, {}
