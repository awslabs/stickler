"""Promptfoo integration: grade JSON output field by field from a Promptfoo config.

Needs nothing beyond stickler, because Promptfoo is a Node tool that calls
Python. Use it from ``promptfooconfig.yaml``::

    assert:
      - type: python
        value: |
          from stickler.integrations.promptfoo import get_assert
          return get_assert(output, context)
        config:
          schema: invoice.schema.json
"""

from .assertion import get_assert

__all__ = ["get_assert"]
