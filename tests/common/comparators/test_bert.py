"""Exercise BERTScore rounding without downloading a model."""

import runpy
import sys
from importlib.util import find_spec
from unittest.mock import Mock


def test_bert_clips_float32_overshoot(monkeypatch):
    evaluate = Mock()
    evaluate.load.return_value.compute.return_value = {"f1": [1.0000004768371582]}
    monkeypatch.setitem(sys.modules, "evaluate", evaluate)
    module = runpy.run_path(find_spec("stickler.comparators.bert").origin)
    comparator = module["BERTComparator"]()
    assert comparator._compare("Net 30", "Net 30") == 1.0
    evaluate.load.return_value.compute.assert_called_once()
