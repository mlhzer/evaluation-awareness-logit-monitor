"""Evaluation-awareness logit monitor: a small-scale controlled-dataset pilot.

This package scores the conditional log-probability of prespecified
evaluation-aware phrases at the initial assistant-generation position of
chat-formatted prompts. It is a Goodfire-inspired robustness audit, not a
detector of internal awareness and not a replication of the Goodfire
rollout monitor.
"""

__version__ = "0.1.0"
