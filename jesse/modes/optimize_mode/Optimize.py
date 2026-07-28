import os
import json
import base64
from datetime import timedelta
from multiprocessing import cpu_count
import optuna
import ray
import numpy as np
import jesse.helpers as jh
import jesse.services.logger as logger
from jesse import exceptions
from jesse.services.redis import sync_publish
from jesse.modes.optimize_mode.fitness import get_fitness
from jesse.routes import router
from jesse.services.progressbar import Progressbar
from jesse.services.redis import is_process_active
from jesse.services.optimization_usability import (
    DEFAULT_CONSISTENCY_LIMIT,
    DEFAULT_USABILITY_CANDIDATES_COUNT,
    add_ranked_candidate,
    calculate_usability,
    objective_metric_key,
)
from jesse.models.OptimizationSession import update_optimization_session_status, update_optimization_session_trials, get_optimization_session, get_optimization_session_by_id
import traceback

# Define a Ray-compatible remote function


@ray.remote
def ray_evaluate_trial(
    user_config,
    formatted_routes,
    formatted_data_routes,
    strategy_hp,
    hp,
    training_warmup_candles,
    training_candles,
    testing_warmup_candles,
    testing_candles,
    optimal_total,
    fast_mode,
    trial_number,
    session_id
):
    """Ray remote function to evaluate a trial.

    Note: Ray automatically dereferences ObjectRefs before invoking remote
    functions, so arguments passed via ray.put() arrive here as plain objects.
    Do NOT call ray.get() on any parameter — it will raise a ValueError.
    """
    try:
        score, training_metrics, testing_metrics = get_fitness(
            user_config,
            formatted_routes,
            formatted_data_routes,
            strategy_hp,
            hp,
            training_warmup_candles,
            training_candles,
            testing_warmup_candles,
            testing_candles,
            optimal_total,
            fast_mode,
            session_id
        )

        # Log the trial details if debugging is enabled
        if jh.is_debugging():
            logger.log_optimize_mode(f"Ray Trial {trial_number}: Score={score}, Params={hp}", session_id )

        return {
            'trial_number': trial_number,
            'score': score,
            'params': hp,
            'training_metrics': training_metrics,
            'testing_metrics': testing_metrics
        }
    except exceptions.RouteNotFound as e:
        # Convert RouteNotFound to a standard RuntimeError to avoid serialization issues
        error_msg = str(e)
        logger.log_optimize_mode(f"Ray Trial {trial_number} failed with RouteNotFound: {error_msg}", session_id )
        logger.log_optimize_mode(f"Trial {trial_number} hyperparameters: {hp}", session_id )
        raise RuntimeError(f"RouteNotFound: {error_msg}")
    except Exception as e:
        # Log and re-raise other exceptions
        logger.log_optimize_mode(f"Ray Trial {trial_number} failed with exception: {str(e)}", session_id )
        raise

# Optimizer class that uses Ray for hyperparameter optimization


class Optimizer:
    def __init__(
            self,
            session_id: str,
            user_config: dict,
            training_warmup_candles: dict,
            training_candles: dict,
            testing_warmup_candles: dict,
            testing_candles: dict,
            fast_mode: bool,
            optimal_total: int,
            cpu_cores: int,
    ) -> None:
        self.session_id = session_id

        # Retrieve the target strategy and its hyperparameter configuration
        strategy_class = jh.get_strategy_class(router.routes[0].strategy_name)

        self.strategy_hp = strategy_class.hyperparameters(None)

        if not self.strategy_hp:
            update_optimization_session_status(self.session_id, 'stopped')
            raise exceptions.InvalidStrategy('Targeted strategy does not implement a valid hyperparameters() method.')

        # Create study storage for persistence
        os.makedirs('./storage/temp/optuna', exist_ok=True)
        self.storage_url = f"sqlite:///./storage/temp/optuna/optuna_study.db"
        # The study_name uniquely identifies the optimization session - changing it will create a new session
        self.study_name = f"{router.routes[0].strategy_name}_optuna_ray_{self.session_id}"

        self.solution_len = len(self.strategy_hp)
        self.start_time = jh.now_to_timestamp()
        self.fast_mode = fast_mode
        self.optimal_total = optimal_total
        self.training_warmup_candles = training_warmup_candles
        self.training_candles = training_candles
        self.testing_warmup_candles = testing_warmup_candles
        self.testing_candles = testing_candles
        self.user_config = user_config

        # Validate and set the number of CPU cores to use
        if cpu_cores < 1:
            raise ValueError('cpu_cores must be an integer value greater than 0.')
        available = cpu_count()
        self.cpu_cores = cpu_cores if cpu_cores <= available else available

        # Get number of trials from settings
        self.n_trials = self.solution_len * jh.get_config('env.optimization.trials', 200)

        # Create a progress bar instance to update the front end about optimization progress
        self.progressbar = Progressbar(self.n_trials)

        # Initialize best trials tracking
        self.best_trials = []
        self.best_usable_trials = []

        # Trial counter and completed trials
        self.trial_counter = 0
        self.completed_trials = 0

        # Create or load the Optuna study for persistence
        self.study = optuna.create_study(
            direction='maximize',
            storage=self.storage_url,
            study_name=self.study_name,
            load_if_exists=True
        )

        # Initialize Ray if not already
        if not ray.is_initialized():
            try:
                ray.init(num_cpus=self.cpu_cores, ignore_reinit_error=True)
                logger.log_optimize_mode(f"Successfully started optimization session with {self.cpu_cores} CPU cores", self.session_id )
            except Exception as e:
                logger.log_optimize_mode(f"Error initializing Ray: {e}. Falling back to 1 CPU.", self.session_id )
                self.cpu_cores = 1
                ray.init(num_cpus=1, ignore_reinit_error=True)

        # Setup a periodic termination check in case the user ends the session
        client_id = jh.get_session_id()
        from timeloop import Timeloop
        self.tl = Timeloop()

        @self.tl.job(interval=timedelta(seconds=1))
        def check_for_termination():
            if is_process_active(client_id) is False:
                # Update session status to 'stopped' in the database
                if get_optimization_session(self.session_id)['status'] != 'terminated':
                    update_optimization_session_status(self.session_id, 'stopped')
                raise exceptions.Termination
        self.tl.start()

        # Load existing trials from the Optuna study
        self._load_study_trials()

    def _load_study_trials(self):
        """Load trials from the database session"""
        session_data = get_optimization_session_by_id(self.session_id)

        def replace_inf_with_null(obj):
            if isinstance(obj, dict):
                return {k: replace_inf_with_null(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [replace_inf_with_null(item) for item in obj]
            elif isinstance(obj, float) and (obj == float('inf') or obj == float('-inf')):
                return None
            return obj
        try:
            # Get completed trials from the Optuna study
            completed_trials = session_data.completed_trials
            if not completed_trials:
                logger.log_optimize_mode("No previous trials found. Starting new optimization session.", self.session_id )
                return

            # Update completed trials count
            self.completed_trials = completed_trials
            logger.log_optimize_mode(f"Loaded {self.completed_trials} completed trials from previous session", self.session_id )
            self.best_trials = replace_inf_with_null(json.loads(session_data.best_trials)) if session_data.best_trials else []
            self.best_usable_trials = (
                replace_inf_with_null(json.loads(session_data.best_usable_trials))
                if session_data.best_usable_trials
                else []
            )
            if not self.best_usable_trials:
                self.best_usable_trials = self._rebuild_usable_trials()
            # Update best candidates display
            self._update_best_candidates()
            self._update_best_usable_candidates()

            # Update progress bar efficiently
            self._set_progressbar_index(self.completed_trials)

            # Set trial counter to start from after the last trial
            self.trial_counter = completed_trials

            # Update the database with loaded trials
            update_optimization_session_trials(
                self.session_id,
                self.completed_trials,
                self.best_trials,
                self.n_trials,
                self.best_usable_trials,
            )

        except Exception as e:
            logger.log_optimize_mode(f"Error loading previous trials: {e}", self.session_id )
            # Reset counters in case of failure
            self.completed_trials = 0
            self.trial_counter = 0

    def _rebuild_usable_trials(self):
        """Backfill the usability ranking when resuming a pre-feature session."""
        objective = jh.get_config('env.optimization.objective_function', 'sharpe').lower()
        consistency_limit = float(jh.get_config(
            'env.optimization.usability_consistency_limit',
            DEFAULT_CONSISTENCY_LIMIT,
        ))
        candidate_limit = int(jh.get_config(
            'env.optimization.usability_candidates_count',
            DEFAULT_USABILITY_CANDIDATES_COUNT,
        ))
        candidates = []

        for trial in self.study.trials:
            if trial.state != optuna.trial.TrialState.COMPLETE:
                continue

            training_metrics = trial.user_attrs.get('training_metrics', {})
            testing_metrics = trial.user_attrs.get('testing_metrics', {})
            usability = calculate_usability(
                training_metrics,
                testing_metrics,
                objective,
                consistency_limit=consistency_limit,
            )
            if not usability['eligible']:
                continue

            params_str = json.dumps(trial.params, sort_keys=True)
            candidate = {
                'trial': trial.user_attrs.get('trial_number', trial.number),
                'params': trial.params,
                'fitness': round(trial.value or 0.0, 4),
                'value': trial.value or 0.0,
                'usability': round(usability['score'], 4),
                'usability_value': usability['score'],
                'retention': round(usability['retention'], 4),
                'consistency_ratio': round(usability['consistency_ratio'], 4),
                'objective': objective,
                'dna': base64.b64encode(params_str.encode()).decode(),
                'training_metrics': training_metrics,
                'testing_metrics': testing_metrics,
            }
            candidates = add_ranked_candidate(
                candidates,
                candidate,
                'usability_value',
                candidate_limit,
            )

        return candidates

    def _generate_trial_params(self):
        """Generate random hyperparameters for a trial"""
        hp = {}
        for param in self.strategy_hp:
            param_name = str(param['name'])
            param_type = param['type']
            # Convert to string whether input is type class or string
            if isinstance(param_type, type):
                param_type = param_type.__name__
            else:
                # Remove quotes if they exist
                param_type = param_type.strip("'").strip('"')

            if param_type == 'int':
                if 'step' in param and param['step'] is not None:
                    steps = (param['max'] - param['min']) // param['step'] + 1
                    value = param['min'] + np.random.randint(0, steps) * param['step']
                else:
                    value = np.random.randint(param['min'], param['max'] + 1)
                hp[param_name] = value
            elif param_type == 'float':
                if 'step' in param and param['step'] is not None:
                    steps = int((param['max'] - param['min']) / param['step']) + 1
                    value = param['min'] + np.random.randint(0, steps) * param['step']
                else:
                    value = np.random.uniform(param['min'], param['max'])
                hp[param_name] = value
            elif param_type == 'categorical':
                options = param['options']
                hp[param_name] = options[np.random.randint(0, len(options))]
            else:
                raise ValueError(f"Unsupported hyperparameter type: {param_type}")

        return hp

    def _create_optuna_trial(
        self,
        trial_number,
        params,
        score,
        training_metrics,
        testing_metrics,
        usability,
    ):
        """Create and store an Optuna trial for persistence"""
        try:
            # Create distributions for the parameters
            distributions = {}
            for param in self.strategy_hp:
                param_name = str(param['name'])
                param_type = param['type']
                if isinstance(param_type, type):
                    param_type = param_type.__name__
                else:
                    param_type = param_type.strip("'").strip('"')

                if param_type == 'int':
                    if 'step' in param and param['step'] is not None:
                        distributions[param_name] = optuna.distributions.IntDistribution(
                            low=param['min'],
                            high=param['max'],
                            step=param['step']
                        )
                    else:
                        distributions[param_name] = optuna.distributions.IntDistribution(
                            low=param['min'],
                            high=param['max']
                        )
                elif param_type == 'float':
                    if 'step' in param and param['step'] is not None:
                        distributions[param_name] = optuna.distributions.FloatDistribution(
                            low=param['min'],
                            high=param['max'],
                            step=param['step']
                        )
                    else:
                        distributions[param_name] = optuna.distributions.FloatDistribution(
                            low=param['min'],
                            high=param['max']
                        )
                elif param_type == 'categorical':
                    distributions[param_name] = optuna.distributions.CategoricalDistribution(param['options'])

            # Create a new trial
            trial = optuna.create_trial(
                params=params,
                distributions=distributions,
                value=score,
                user_attrs={
                    'trial_number': trial_number,
                    'training_metrics': training_metrics,
                    'testing_metrics': testing_metrics,
                    'usability': usability,
                }
            )

            # Add the trial to the study
            self.study.add_trial(trial)
            return True

        except Exception as e:
            logger.log_optimize_mode(f"Error creating Optuna trial: {e}", self.session_id )
            return False

    def _process_trial_result(self, result):
        """Process the result of a completed trial"""
        trial_number = result['trial_number']
        score = result['score']
        params = result['params']
        training_metrics = result['training_metrics']
        testing_metrics = result['testing_metrics']
        objective = jh.get_config('env.optimization.objective_function', 'sharpe').lower()
        consistency_limit = jh.get_config(
            'env.optimization.usability_consistency_limit',
            DEFAULT_CONSISTENCY_LIMIT,
        )
        usability = calculate_usability(
            training_metrics,
            testing_metrics,
            objective,
            consistency_limit=float(consistency_limit),
        )

        # Update progress
        self.completed_trials += 1
        self.progressbar.update()

        # Store trial in Optuna for persistence
        self._create_optuna_trial(
            trial_number,
            params,
            score,
            training_metrics,
            testing_metrics,
            usability,
        )

        # Update the dashboard with general information about the progress
        general_info = {
            'started_at': jh.timestamp_to_arrow(self.start_time).humanize(),
            'trial': f'{self.completed_trials}/{self.n_trials}',
            'objective_function': jh.get_config('env.optimization.objective_function', 'sharpe'),
            'exchange_type': self.user_config['exchange']['type'],
            'leverage_mode': self.user_config['exchange']['futures_leverage_mode'],
            'leverage': self.user_config['exchange']['futures_leverage'],
            'cpu_cores': self.cpu_cores,
        }
        sync_publish('general_info', general_info)

        # Update the progress bar and publish the current progress to the dashboard
        sync_publish('progressbar', {
            'current': self.progressbar.current,
            'estimated_remaining_seconds': self.progressbar.estimated_remaining_seconds
        })

        params_str = json.dumps(params, sort_keys=True)
        dna = base64.b64encode(params_str.encode()).decode()
        current_trial_info = {
            'trial': trial_number,
            'params': params,
            'fitness': round(score, 4),
            'value': score,
            'usability': round(usability['score'], 4),
            'usability_value': usability['score'],
            'retention': round(usability['retention'], 4),
            'consistency_ratio': (
                round(usability['consistency_ratio'], 4)
                if usability['consistency_ratio'] is not None
                else None
            ),
            'objective': objective,
            'dna': dna,
            'training_metrics': training_metrics,
            'testing_metrics': testing_metrics,
        }

        if score > 0.0001:
            best_candidates_count = jh.get_config('env.optimization.best_candidates_count', 20)
            self.best_trials = add_ranked_candidate(
                self.best_trials,
                current_trial_info,
                'value',
                best_candidates_count,
            )
            self._update_best_candidates()

        if usability['eligible']:
            self.best_usable_trials = add_ranked_candidate(
                self.best_usable_trials,
                current_trial_info,
                'usability_value',
                jh.get_config(
                    'env.optimization.usability_candidates_count',
                    DEFAULT_USABILITY_CANDIDATES_COUNT,
                ),
            )
            self._update_best_usable_candidates()

        if jh.is_debugging():
            jh.debug(
                f"Trial {trial_number} processed - fitness: {score}, "
                f"usability: {usability['score']}, eligible: {usability['eligible']}"
            )

        # Persist both independent rankings every five completed trials.
        if self.completed_trials % 5 == 0:
            update_optimization_session_trials(
                self.session_id,
                self.completed_trials,
                self.best_trials,
                self.n_trials,
                self.best_usable_trials,
            )

    def _update_best_candidates(self):
        """Update the best candidates table in the dashboard"""
        sync_publish('best_candidates', self._format_candidates(self.best_trials))

    def _update_best_usable_candidates(self):
        """Update the independent usability candidates table in the dashboard."""
        sync_publish(
            'best_usable_candidates',
            self._format_candidates(self.best_usable_trials),
        )

    def _format_candidates(self, trials):
        default_objective = jh.get_config('env.optimization.objective_function', 'sharpe').lower()
        candidates = []
        for idx, trial in enumerate(trials):
            objective = trial.get('objective', default_objective)
            metric_key = objective_metric_key(objective)
            train_value = trial.get('training_metrics', {}).get(metric_key)
            test_value = trial.get('testing_metrics', {}).get(metric_key)
            if isinstance(train_value, (int, float)):
                train_value = round(train_value, 2)
            if isinstance(test_value, (int, float)):
                test_value = round(test_value, 2)
            if train_value is None:
                train_value = "N/A"
            if test_value is None:
                test_value = "N/A"

            candidates.append({
                'rank': f"#{idx + 1}",
                'trial': f"Trial {trial['trial']}",
                'params': trial['params'],
                'fitness': trial['fitness'],
                'usability': trial.get('usability', 0),
                'retention': trial.get('retention', 0),
                'consistency_ratio': trial.get('consistency_ratio'),
                'dna': trial['dna'],
                'training_metrics': trial.get('training_metrics', {}),
                'testing_metrics': trial.get('testing_metrics', {}),
                'objective_metric': f"{train_value} / {test_value}",
            })

        return candidates

    def _set_progressbar_index(self, index):
        """Manually set the progressbar index for resuming sessions efficiently"""
        self.progressbar.index = index
        # Update UI to reflect progress
        sync_publish('progressbar', {
            'current': self.progressbar.current,
            'estimated_remaining_seconds': self.progressbar.estimated_remaining_seconds
        })

    def run(self) -> optuna.trial.FrozenTrial:
        # Log the start of the optimization session
        logger.log_optimize_mode(f"Optimization session started with {self.cpu_cores} CPU cores", self.session_id )

        if self.completed_trials > 0:
            logger.log_optimize_mode(f"Resuming from previous session with {self.completed_trials} trials already completed", self.session_id )
            # Make sure the progress bar is synchronized
            self._set_progressbar_index(self.completed_trials)

        # Track the best trial - handle empty study gracefully
        try:
            best_trial_value = self.study.best_value if self.study.trials else 0.0
            best_trial_params = self.study.best_params if self.study.trials else None
        except (ValueError, AttributeError) as e:
            logger.log_optimize_mode(f"Could not access best trial: {e}. Using default values.", self.session_id )
            best_trial_value = 0.0
            best_trial_params = None

        try:
            shared_user_config = ray.put(self.user_config)
            shared_formatted_routes = ray.put(router.formatted_routes)
            shared_formatted_data_routes = ray.put(router.formatted_data_routes)
            shared_strategy_hp = ray.put(self.strategy_hp)
            shared_training_warmup_candles = ray.put(self.training_warmup_candles)
            shared_training_candles = ray.put(self.training_candles)
            shared_testing_warmup_candles = ray.put(self.testing_warmup_candles)
            shared_testing_candles = ray.put(self.testing_candles)

            max_workers = min(self.cpu_cores * 2, self.n_trials - self.completed_trials)

            active_refs = {}
            while self.completed_trials < self.n_trials:
                if self.completed_trials == 0:
                    update_optimization_session_trials(
                        self.session_id,
                        0,
                        [],
                        self.n_trials,
                        [],
                    )
                while len(active_refs) < max_workers and self.trial_counter < self.n_trials:
                    hp = self._generate_trial_params()

                    ref = ray_evaluate_trial.options(num_cpus=1).remote(
                        shared_user_config,
                        shared_formatted_routes,
                        shared_formatted_data_routes,
                        shared_strategy_hp,
                        hp,
                        shared_training_warmup_candles,
                        shared_training_candles,
                        shared_testing_warmup_candles,
                        shared_testing_candles,
                        self.optimal_total,
                        self.fast_mode,
                        self.trial_counter,
                        self.session_id
                    )

                    # Store the reference
                    active_refs[ref] = self.trial_counter
                    self.trial_counter += 1

                # No more workers to launch, wait for results
                if not active_refs:
                    break

                # Wait for any trial to complete (with timeout to ensure responsiveness)
                done_refs, _ = ray.wait(list(active_refs.keys()), num_returns=1, timeout=0.5)

                # Process completed trials
                for ref in done_refs:
                    trial_number = active_refs.pop(ref)
                    try:
                        result = ray.get(ref)
                        # Process the result
                        self._process_trial_result(result)

                        # Update best trial if better
                        if result['score'] > best_trial_value:
                            best_trial_value = result['score']
                            best_trial_params = result['params']
                    except ray.exceptions.RayTaskError as e:
                        # Check if this is a RouteNotFound error converted to RuntimeError
                        if hasattr(e, 'cause') and isinstance(e.cause, RuntimeError) and 'RouteNotFound:' in str(e.cause):
                            raise e.cause
                        else:
                            jh.debug(f'Ray task error for trial {trial_number}: {e}')
                            original_exception = e.cause
                            raise
                    except Exception as e:
                        jh.debug(f'Exception raised in the ray method for trial {trial_number}: {e}')
                        raise e

            # Get the best trial from the study
            try:
                best_trial = self.study.best_trial
            except (ValueError, AttributeError) as e:
                logger.log_optimize_mode(f"Could not access best trial at the end: {e}", self.session_id )
                # Create a dummy trial if no best trial exists
                best_trial = None

            # Update the database with final results
            update_optimization_session_trials(
                self.session_id,
                self.completed_trials,
                self.best_trials,
                self.n_trials,
                self.best_usable_trials,
            )

            # Update session status to 'finished'
            update_optimization_session_status(self.session_id, 'finished')

            # Publish completion alert
            sync_publish('alert', {
                'message': f"Finished {self.n_trials} trials. Check the \"Best Trials\" table for the best performing parameters.",
                'type': 'success'
            })

        except exceptions.Termination:
            # Handle user-initiated termination
            logger.log_optimize_mode("Optimization terminated by user", self.session_id )
            # Update session status to 'stopped'
            update_optimization_session_status(self.session_id, 'stopped')
            raise
        except Exception as e:
            logger.log_optimize_mode(f"Error during optimization: {e}", self.session_id )
            # Update session status to 'stopped' due to error
            update_optimization_session_status(self.session_id, 'stopped')
            from jesse.models.OptimizationSession import add_session_exception
            add_session_exception(self.session_id, str(e), str(traceback.format_exc()))
            raise
        finally:
            # Shutdown Ray
            ray.shutdown()

        # Create an empty FrozenTrial if best_trial is None
        if best_trial is None:
            logger.log_optimize_mode("No best trial found. Returning empty result.", self.session_id )
            from optuna.trial import FrozenTrial
            return FrozenTrial(
                number=0,
                trial_id=0,
                state=optuna.trial.TrialState.COMPLETE,
                value=0.0,
                datetime_start=None,
                datetime_complete=None,
                params={},
                distributions={},
                user_attrs={},
                system_attrs={},
                intermediate_values={},
            )
        return best_trial
