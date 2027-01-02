"""Langfuse integration: score structured output field by field.

Usage::

    from langfuse import get_client
    from stickler.integrations.langfuse import stickler_evaluator

    get_client().run_experiment(
        name="invoices",
        data=data,  # items with "input" and "expected_output"
        task=extract_invoice,
        evaluators=[stickler_evaluator(Invoice)],
    )
"""

from .evaluator import stickler_evaluator

__all__ = ["stickler_evaluator"]
