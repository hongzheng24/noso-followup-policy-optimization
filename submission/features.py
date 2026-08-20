from __future__ import annotations
 
from typing import Any, Dict, List

NUMERIC_FIELDS = [
    'turn',
    'day',
    'ignored_count',
    'touch_count',
    'user_patience',
    'urgency_score',
    'price_sensitivity_score',
    'service_risk_score',
    'relationship_score',
    'days_since_last_inbound',
    'days_since_last_outbound',
]

CATEGORICAL_FIELDS = {
    'topic': [
        'open_estimate', 'maintenance_checkin', 'membership_renewal', 'service_issue',
        'plan_visit', 'aging_equipment', 'weather_tip', 'install_warranty',
        'competitor_quote', 'repair_vs_replace',
    ],
    'equipment_type': ['central_ac', 'furnace', 'heat_pump', 'mini_split', 'thermostat', 'air_quality'],
    'season': ['spring', 'summer', 'fall', 'winter'],
    'track_hint': ['relationship', 'nurture', 'deal'],
    'heat': ['cold', 'warm', 'hot'],
    'estimate_value_bucket': ['none', 'low', 'medium', 'high'],
    'membership_status': ['none', 'active', 'expiring', 'lapsed'],
    'customer_signal': [
        'none', 'positive', 'price_objection', 'competitor',
        'ask_spouse', 'timing_delay', 'unhappy',
    ]
}

FEATURE_NAMES = (
    list(NUMERIC_FIELDS)
    + ['weather_extreme']
    + [f'{field}__{value}' for field, values in CATEGORICAL_FIELDS.items() for value in values]
)


def featurize(observation: Dict[str, Any]) -> List[float]:
    '''
    Create a 1D feature vector for an observation, in which the categorical values
    are flattened and one-hot encoded.

    Parameter
    =========
    observation: Dict[str, Any]
        Observation object to be featurized.

    Returns
    =======
    featurized_observation: List[float]
        1D feature vector.
    '''
    sample = []
    for field in NUMERIC_FIELDS:
        sample.append(float(observation.get(field, 0)) or 0)

    sample.append(1.0 if observation.get('weather_extreme') else 0.0)

    for field, values in CATEGORICAL_FIELDS.items():
        value_cur = observation.get(field)
        for value in values:
            sample.append(1.0 if value_cur == value else 0.0)
    return sample