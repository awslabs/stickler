"""MLflow integration: score structured output with stickler inside
``mlflow.genai.evaluate``.

Unlike the other adapters in ``stickler.integrations``, this subpackage
imports MLflow at module level, because ``SticklerScorer`` subclasses
MLflow's ``Scorer``. It is kept out of ``stickler.integrations.__init__``
so ``import stickler`` never loads MLflow; importing this subpackage
without MLflow installed raises an ``ImportError`` naming the extra::

    pip install "stickler-eval[mlflow]"

Usage::

    import mlflow
    from stickler.integrations.mlflow import SticklerScorer

    result = mlflow.genai.evaluate(
        data=data,  # rows with "outputs" and "expectations" dicts
        scorers=[SticklerScorer(model=Invoice)],
    )
    result.metrics    # one entry per field, e.g. "stickler/amount/mean"
    result.result_df  # one column per field, e.g. "stickler/amount/value"
"""

from .scorer import SticklerScorer

__all__ = ["SticklerScorer"]
