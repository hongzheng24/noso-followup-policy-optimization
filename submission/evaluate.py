
from __future__ import annotations

import json
from collections import defaultdict
from typing import Any, Callable, Dict, List

PolicyFn = Callable[[Dict[str, Any], List[Dict[str, Any]]], str]


def load_episodes(path: str) -> Dict[str, List[Dict[str, Any]]]:
    episodes: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            episodes[row["episode_id"]].append(row)
    for ep in episodes.values():
        ep.sort(key=lambda r: r["step"])
    return episodes


def step_ips(policy: PolicyFn, path: str, clip: float = 20.0) -> Dict[str, float]:
    episodes = load_episodes(path)
    weighted_reward_sum, weight_sum = 0.0, 0.0
    n_match, n_total = 0, 0

    for ep in episodes.values():
        history: List[Dict[str, Any]] = []
        for row in ep:
            observation = row["observation"]
            # History passed to the policy reflects the LOGGED trajectory
            # (the old policy's), since that's the only trajectory we
            # actually observed up to this point.
            chosen_action = policy(dict(observation), list(history))
            n_total += 1

            if chosen_action == row["action"]:
                n_match += 1
                importance_weight = min(1.0 / max(row["action_prob"], 1e-3), clip)
                weighted_reward_sum += importance_weight * row["reward"]
                weight_sum += importance_weight

            history.append({
                "observation": observation,
                "action": row["action"],
                "reward": row["reward"],
                "done": row["done"],
            })

    return {
        "estimate": weighted_reward_sum / weight_sum if weight_sum > 0 else float("nan"),
        "match_rate": n_match / n_total if n_total else 0.0,
        "effective_n": weight_sum,
        "n_total": n_total,
    }


def trajectory_ips(policy: PolicyFn, path: str, clip: float = 50.0) -> Dict[str, float]:
    episodes = load_episodes(path)
    weighted_return_sum, weight_sum = 0.0, 0.0
    n_full_match = 0

    for ep in episodes.values():
        history: List[Dict[str, Any]] = []
        importance_weight = 1.0
        episode_return = 0.0
        matched_every_step = True

        for row in ep:
            observation = row["observation"]
            chosen_action = policy(dict(observation), list(history))
            if chosen_action != row["action"]:
                matched_every_step = False
                break
            importance_weight *= 1.0 / max(row["action_prob"], 1e-3)
            episode_return += row["reward"]
            history.append({
                "observation": observation,
                "action": row["action"],
                "reward": row["reward"],
                "done": row["done"],
            })

        if matched_every_step:
            importance_weight = min(importance_weight, clip)
            weighted_return_sum += importance_weight * episode_return
            weight_sum += importance_weight
            n_full_match += 1

    return {
        "estimate": weighted_return_sum / weight_sum if weight_sum > 0 else float("nan"),
        "n_full_match_episodes": n_full_match,
        "n_episodes": len(episodes),
        "coverage": n_full_match / len(episodes) if episodes else 0.0,
    }


def compare(policies: Dict[str, PolicyFn], path: str) -> None:
    header = f"{'policy':28s} {'step-IPS':>10s} {'match%':>8s} {'eff_n':>10s} {'traj-IPS':>10s} {'coverage%':>10s}"
    print(header)
    print("-" * len(header))
    for name, policy in policies.items():
        s = step_ips(policy, path)
        t = trajectory_ips(policy, path)
        print(
            f"{name:28s} {s['estimate']:10.3f} {100 * s['match_rate']:7.1f}% "
            f"{s['effective_n']:10.1f} {t['estimate']:10.3f} {100 * t['coverage']:9.2f}%"
        )


if __name__ == "__main__":
    import sys
    sys.path.append("starter")
    from starter.baselines import always_check_in, always_estimate_nudge, always_escalate, simple_rule

    from submission.policy import act as combined_policy

    policies = {
        "always_check_in": always_check_in,
        "always_estimate_nudge": always_estimate_nudge,
        "always_escalate": always_escalate,
        "simple_rule (starter baseline)": simple_rule,
        "combined_policy (submission)": combined_policy,
    }

    compare(policies, "data/valid_logs.jsonl")