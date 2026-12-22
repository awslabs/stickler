"""The nested refusal for ``required_match`` under postponed annotations.

Every annotation here is a string until the class is rebuilt, so a nested
class defined further down can only be checked once pydantic resolves it. This
needs its own module because ``from __future__ import annotations`` applies to
the whole file.
"""

from __future__ import annotations

import pytest

from stickler.structured_object_evaluator import ComparableField, StructuredModel


def test_a_nested_model_defined_further_down_is_refused_on_first_use():
    class Holder(StructuredModel):
        position: LaterPosition = ComparableField()

    class LaterPosition(StructuredModel):
        x: float = ComparableField(threshold=1.0, required_match=True)

    with pytest.raises(ValueError, match="nested LaterPosition"):
        Holder(position=LaterPosition(x=1.0))
