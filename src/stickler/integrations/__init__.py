"""Adapters that turn another system's wire format into Stickler models and inputs.

Each subpackage targets one external format and imports nothing from that
system's SDK, so using it adds no dependency. The exception is
``stickler.integrations.mlflow``: subclassing MLflow's ``Scorer`` requires
importing MLflow, so it is kept out of this module and gated behind the
``[mlflow]`` extra, and ``import stickler`` never loads MLflow.
``stickler.integrations.langfuse`` imports Langfuse only when its evaluator
runs, so it needs no extra.
"""
