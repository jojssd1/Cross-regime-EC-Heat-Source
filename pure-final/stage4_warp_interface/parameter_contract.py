"""One production optimization-domain contract for proposer and evaluator."""
from pathlib import Path
import json
import math

CONTRACT_PATH=Path(__file__).with_suffix('.json')
CONTRACT=json.loads(CONTRACT_PATH.read_text(encoding='utf-8'))
PARAMETER_NAMES=tuple(CONTRACT['local_parameters'])
BOUNDS=CONTRACT['bounds']

def validate_candidate(params,kappa):
    if set(params)!=set(PARAMETER_NAMES):
        raise ValueError('Local parameters must be eta, chi and ell_um; kappa is shared')
    values={**params,'kappa':kappa}
    for name,(lo,hi) in BOUNDS.items():
        value=float(values[name])
        if not math.isfinite(value) or not lo<=value<=hi:
            raise ValueError(f'{name} outside production bounds [{lo}, {hi}]: {value}')
    return {name:float(params[name]) for name in PARAMETER_NAMES}
