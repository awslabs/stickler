"""LLMComparator through a real strands Agent on a stub Model (no network).

The unit tests in tests/common/comparators/test_llm.py mock the Agent, which
keeps no history, so they can't see what each request carries. strands keeps
every prompt, reply and failed attempt in ``agent.messages``; this checks that
a comparison sends only its own prompt (#584).
"""

import copy

import pytest

pytest.importorskip("strands")

from strands.models import Model  # noqa: E402

from stickler.comparators.llm import LLMComparator  # noqa: E402


class _RecordingModel(Model):
    """Records each request; calls the structured-output tool if it may."""

    def __init__(self, tool_use):
        self.tool_use = tool_use
        self.requests = []

    def update_config(self, **model_config):
        pass

    def get_config(self):
        return {}

    async def structured_output(
        self, output_model, prompt, system_prompt=None, **kwargs
    ):
        raise NotImplementedError
        yield  # pragma: no cover

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        self.requests.append(copy.deepcopy(messages))
        if tool_specs and not self.tool_use:
            raise RuntimeError("This model doesn't support tool use")
        yield {"messageStart": {"role": "assistant"}}
        if tool_specs:
            tool = {
                "toolUseId": f"t{len(self.requests)}",
                "name": tool_specs[0]["name"],
            }
            yield {"contentBlockStart": {"start": {"toolUse": tool}}}
            yield {
                "contentBlockDelta": {
                    "delta": {"toolUse": {"input": '{"match": true}'}}
                }
            }
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
        else:
            yield {"contentBlockDelta": {"delta": {"text": "true"}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}


@pytest.mark.parametrize("tool_use", [True, False])
def test_each_request_carries_only_its_own_prompt(tool_use):
    model = _RecordingModel(tool_use)
    comparator = LLMComparator(model=model)
    assert comparator.compare("first-a", "first-b") == 1.0
    assert comparator.compare("second-a", "second-b") == 1.0

    # One request per comparison with tool use; without it, a refused
    # structured request and then a text request per comparison.
    assert len(model.requests) == (2 if tool_use else 4)
    for request in model.requests:
        assert [message["role"] for message in request] == ["user"]
    last_prompt = model.requests[-1][0]["content"][0]["text"]
    assert "second-a" in last_prompt
    assert "first-a" not in last_prompt
