This is an AI tool for HVAC contractors to determine course of action after a completed visit. The tool may need to check on the operation of a system after a tune-up or repair, follow up on an open estimate, ask about what is delaying a decision, stop nudging if the client is not engaging, and escalate to a human reviewer if the customer is unhappy or the situation is risky.

Notes:
- Requires Python>=3.11 for scikit-learn module.
- Execute with /hvac_followup_policy_optimization as the working directory. 
- Training has been completed and model pkl files are stored in /submission/models.
    If re-training is needed, execute the corresponding command below.
- Run:
    python -m starter.check_policy      to check policy smoke test
    python -m submission.evaluate       to evaluate baseline and learned policy
    python -m submission.train          to train policy if needed