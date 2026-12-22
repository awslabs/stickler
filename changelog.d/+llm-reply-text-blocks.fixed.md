**`LLMComparator` no longer raises `KeyError: 'text'` when the reply does not
start with a text block**, as with a reasoning model that sends
`reasoningContent` first. The verdict is read from the reply's text blocks; a
reply with none still raises, now as a `ValueError` that says so.
