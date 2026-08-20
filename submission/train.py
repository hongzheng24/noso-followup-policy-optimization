from __future__ import annotations
import os
from pathlib import Path
 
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


def load_samples(filepath: str):
    samples = []
    with open(filepath) as f:
        for line in f:
            samples.append(json.loads(line))
    return samples


def get_features(observation: dict[str, any], action: str):
    action_feature = [1.0 if action == x else 0.0 for x in ACTIONS]
    return featurize(observation) + action_feature


def fit_reward_model(samples):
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
        samples,
        reward_model,
        temperature,
        min_weight,
        max_weight
):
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



def fit_bc_classifier(samples, weights):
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

    samples = load_samples(data_dir)
    reward_model = fit_reward_model(samples)
    weights = calculate_advantage_weights(
        samples, reward_model, temperature, min_weight, max_weight
    )
    bc_classifier = fit_bc_classifier(samples, weights)

    working_dir = Path(__file__).parent.resolve()
    with open(os.path.join(working_dir, out_dir, 'TEST_reward_model.pkl'), 'wb') as f:
        pickle.dump(reward_model, f)
    with open(os.path.join(working_dir, out_dir, 'TESbc_classifier.pkl'), 'wb') as f:
        pickle.dump(bc_classifier, f)


if __name__ == '__main__':
    main()
