from __future__ import annotations
import os
from pathlib import Path
from typing import Any, Dict, List
 
import argparse
import json
import math
import pickle

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

from submission.features import featurize

ACTIONS = [
    'WAIT',
    'CHECK_IN',
    'ESTIMATE_NUDGE',
    'ASK_OBJECTION',
    'OFFER_SCHEDULING',
    'MEMBERSHIP_TOUCH',
    'PARK_THREAD',
    'ESCALATE_TO_HUMAN'
]


def load_samples(filepath: str) -> List[Dict[str, Any]]:
    '''
    Load JSON objects from log files.

    Parameters
    ==========
    filepath: str
        Filepath to log files.
    
    Returns
    =======
    samples: List[Dict[str, Any]]
    '''
    samples = []
    with open(filepath) as f:
        for line in f:
            samples.append(json.loads(line))
    return samples


def get_features(observation: Dict[str, Any], action: str) -> List[float]:
    '''
    Featurize logged step into a vector with its observation and action.

    Parameters
    ==========
    observation: Dict[str, Any]
        Observation for current logged step.
    action: str
        Action taken.

    Returns
    =======
    features: List[float]
        Featurized vector containing the observation and action.
    '''
    action_feature = [1.0 if action == x else 0.0 for x in ACTIONS]
    return featurize(observation) + action_feature


def fit_reward_model(samples: List[Dict[str, Any]]) -> GradientBoostingRegressor:
    '''
    Train reward model.

    Parameter
    ========
    samples: List[Dict[str, Any]]
        Sample training logs.
    
    Returns
    =======
    model: GradientBoostingRegressor
        Trained gradient boosted regressor reward model.
    '''
    X = [get_features(sample['observation'], sample['action']) for sample in samples]
    y = [sample['reward'] for sample in samples]

    model = GradientBoostingRegressor(
        n_estimators=150,
        max_depth=3,
        learning_rate=0.08,
        subsample=0.8,   # a little row subsampling for regularization
        random_state=0,
    )

    model.fit(X, y)
    return model


def calculate_advantage_weights(
        samples: List[Dict[str, Any]],
        reward_model: GradientBoostingRegressor,
        temperature: float,
        min_weight: float,
        max_weight: float
) -> List[float]:
    '''
    Calculate advantage weights for Advantage Weighted Regression (AWR).
    For each sample, compute the difference between reward of action taken and
    mean reward of all actions from the same state. Smooth and clip.

    Parameters
    ==========
    samples: List[Dict[str, Any]]
        List of sample training logs.
    reward_model: GradientBoostingRegressor
        Leaned reward model.
    temperature: float
        Advantage weight temperature.
    min_weight: float
        Min advantage weight.
    max_weight: float
        Max advantage weight.

    Returns
    =======
    weights: List[floats]
        Calculated advantage weights.
    '''
    weights = []

    for sample in samples:
        observation, action = sample['observation'], sample['action']
        reward_cur = reward_model.predict([get_features(observation, action)])[0]
        reward_all = reward_model.predict(
            [get_features(observation, x) for x in ACTIONS]
        )
        advantage = reward_cur - reward_all.mean()
        weight = math.exp(advantage / temperature)
        weight = max(min_weight, min(max_weight, weight))
        weights.append(weight)

    return weights



def fit_bc_classifier(
        samples: List[Dict[str, Any]],
        weights: List[float]
) -> LogisticRegression:
    '''
    Train behavior cloning model constrained on advantage weights for Advantage Weight Regression (AWR).

    Parameters
    ==========
    samples: List[Dict[str, Any]]
        List of sample training logs.
    weights: List[float]
        List of advantage weights.

    Returns
    =======
    model: LogisticRegression
        Logistic regression behavior cloning model.
    '''
    X = [featurize(sample['observation']) for sample in samples]
    y = [sample['action'] for sample in samples]

    model = LogisticRegression(max_iter=200)
    model.fit(X, y, sample_weight=weights)

    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='data/train_logs.jsonl')
    parser.add_argument('--out_dir', default='models')
    parser.add_argument('--temperature', type=float, default=4.0)
    parser.add_argument('--min_weight', type=float, default=0.05)
    parser.add_argument('--max_weight', type=float, default=20.0)
    args = parser.parse_args()

    data_dir = args.data_dir
    out_dir = args.out_dir
    temperature = args.temperature
    min_weight = args.min_weight
    max_weight = args.max_weight

    # Train reward and behavior cloning model
    samples = load_samples(data_dir)
    reward_model = fit_reward_model(samples)
    weights = calculate_advantage_weights(
        samples, reward_model, temperature, min_weight, max_weight
    )
    bc_classifier = fit_bc_classifier(samples, weights)

    # Save models
    working_dir = Path(__file__).parent.resolve()
    with open(os.path.join(working_dir, out_dir, 'TEST_reward_model.pkl'), 'wb') as f:
        pickle.dump(reward_model, f)
    with open(os.path.join(working_dir, out_dir, 'TESbc_classifier.pkl'), 'wb') as f:
        pickle.dump(bc_classifier, f)


if __name__ == '__main__':
    main()
