from collections import deque
from typing import Dict, List, Optional, Union

import numpy as np
from ray.tune.search.basic_variant import BasicVariantGenerator
from ray.tune.experiment.config_parser import _create_trial_from_spec, _make_parser
from ray.tune.search.variant_generator import generate_variants, _flatten_resolved_vars


class OrderByParamSearch(BasicVariantGenerator):
    """Search algorithm that generates trials sorted by a specified parameter path.
    
    This class pre-generates all trial configurations, sorts them by a nested
    parameter value, then serves them in the sorted order while respecting
    concurrency limits from the parent BasicVariantGenerator.
    
    Args:
        key_path: Dot-separated path to sort parameter (e.g., "batch_size" or "model.lr")
        ascending: Sort in ascending order if True, descending if False
        max_concurrent: Maximum concurrent trials (0 = unlimited)
        constant_grid_search: Whether to sample random values once per grid combination
        random_state: Random seed for reproducibility
    """

    def __init__(
        self,
        key_path: str,
        ascending: bool = True,
        max_concurrent: int = 0,
        constant_grid_search: bool = False,
        random_state: Optional[Union[int, np.random.Generator, np.random.RandomState]] = None,
    ) -> None:
        """Initialize the OrderByParamSearch algorithm.
        
        Args:
            key_path: Dot-separated path to the parameter for sorting
            ascending: Sort direction (True for ascending, False for descending)  
            max_concurrent: Maximum number of concurrent trials
            constant_grid_search: Sampling strategy for grid search
            random_state: Random seed for reproducible results
        """
        super().__init__(
            max_concurrent=max_concurrent,
            constant_grid_search=constant_grid_search,
            random_state=random_state,
        )
        
        self.key_path = key_path.split(".")
        self.ascending = ascending
        self._parser = _make_parser()
        self._queue: deque = deque()
        self._counter = 0

    def _get_by_path(self, cfg: Dict, path: List[str], default=None) -> any:
        """Extract nested value from config dict using dot-separated path.
        
        Args:
            cfg: Configuration dictionary
            path: List of keys for nested access
            default: Default value if path not found
            
        Returns:
            The value at the specified path or default if not found
        """
        cur = cfg
        for p in path:
            if not isinstance(cur, dict) or p not in cur:
                return default
            cur = cur[p]
        return cur

    def _create_trial(self, resolved_vars: Dict, spec_variant: Dict):
        """Create trial with sorted counter-based ID.
        
        Args:
            resolved_vars: Resolved parameter values
            spec_variant: Trial specification variant
            
        Returns:
            Trial object ready for execution
        """
        trial_id = self._uuid_prefix + f"{self._counter:05d}"
        from ray.tune.search.variant_generator import format_vars
        experiment_tag = str(self._counter)
        if resolved_vars:
            experiment_tag += "_" + format_vars(resolved_vars)
        self._counter += 1

        return _create_trial_from_spec(
            spec_variant, 
            self._parser,
            evaluated_params=_flatten_resolved_vars(resolved_vars),
            trial_id=trial_id,
            experiment_tag=experiment_tag,
        )

    def add_configurations(self, experiments) -> None:
        """Generate, sort, and queue all trials based on key_path.
        
        Args:
            experiments: Experiment configurations to process
        """
        from ray.tune.experiment import _convert_to_experiment_list
        exp_list = _convert_to_experiment_list(experiments)
        
        for exp in exp_list:
            num_samples = exp.spec.get("num_samples", 1)
            all_candidates = []
            
            # Generate all variants
            for _ in range(num_samples):
                it = generate_variants(
                    exp.spec,
                    constant_grid_search=self._constant_grid_search,
                    random_state=self._random_state,
                )
                for resolved_vars, spec_variant in it:
                    cfg = spec_variant.get("config", {})
                    sort_val = self._get_by_path(cfg, self.key_path, default=None)
                    all_candidates.append((sort_val, resolved_vars, spec_variant))

            # Sort by key_path value (None values go to end)
            all_candidates.sort(
                key=lambda x: (x[0] is None, x[0]), 
                reverse=not self.ascending
            )

            # Queue sorted trials
            for _, rv, sv in all_candidates:
                self._queue.append((rv, sv))

            self._total_samples += len(all_candidates)

    def next_trial(self):
        """Serve next trial from sorted queue, respecting concurrency limits.
        
        Returns:
            Trial object if available, None if finished or blocked by concurrency
        """
        if self.is_finished():
            return None
        if self.max_concurrent > 0 and len(self._live_trials) >= self.max_concurrent:
            return None
        if not self._queue:
            self.set_finished()
            return None
            
        resolved_vars, spec_variant = self._queue.popleft()
        trial = self._create_trial(resolved_vars, spec_variant)
        self._live_trials.add(trial.trial_id)
        return trial
    
    def get_state(self):
        pass

    def set_state(self, state):
        pass

    def save_to_dir(self, dirpath, session_str):
        pass

    def has_checkpoint(self, dirpath: str):
        pass

    def restore_from_dir(self, dirpath: str):
        pass