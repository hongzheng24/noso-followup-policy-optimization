from __future__ import annotations
import os
from typing import Any, Dict, List

import pickle
from pathlib import Path

from submission.features import featurize


MODEL_DIR = os.path.join(Path(__file__).resolve().parent, 'models')

with open(os.path.join(MODEL_DIR, 'bc_classifier.pkl'), 'rb') as f:
    _bc_classifier = pickle.load(f)
with open(os.path.join(MODEL_DIR, 'reward_model.pkl'), 'rb') as f:
    _reward_model = pickle.load(f)


def act(observation: Dict[str, Any], history: List[Dict[str, Any]]) -> str:
    '''
    Determine an action given an observation.

    Parameters
    ==========
    observation: Dict[str, Any]
        Observation on which to run the policy.

    Returns
    =======
    pred_action: str
        Predicted action.
    '''
    if observation.get('customer_signal') == 'unhappy' or observation.get('service_risk_score') > 0.78:
        return 'ESCALATE_TO_HUMAN'

    features = [featurize(observation)]
    pred_action = _bc_classifier.predict(features)[0]
    return str(pred_action)

