# Structured output: support ticket triage

A small Python script that asks a language model to classify a support message and
always hands your code a valid, typed result.

## Run it

Needs Python 3.10 or newer.

```bash
pip install -r requirements.txt
python triage.py --demo      # offline examples, no API key
python -m pytest             # tests, no API key
python triage.py --schema    # print the JSON Schema
```

With a live model (the default is Gemini through its OpenAI-compatible endpoint):

```bash
export LLM_API_KEY="your key"        # PowerShell: $env:LLM_API_KEY="your key"
python triage.py "I was charged twice for order #4821."
```

To use another OpenAI-compatible provider, also set `LLM_BASE_URL` and `LLM_MODEL`.
Never commit your key.

## Output

```json
{
  "ticket": {"category": "billing", "priority": "high", "summary": "..."},
  "needs_review": false,
  "attempts": 1,
  "errors": []
}
```

## Where each requirement is

| Requirement | In `triage.py` |
| --- | --- |
| Schema | `Ticket` (exported to `schema.json`) |
| Rejects bad output | `parse_ticket`: strict types, fixed values, no extra keys, 20-word limit |
| Retry and repair | `triage`: up to 3 attempts, then a fallback |

## How failures are handled

1. A code fence around the whole reply is removed locally.
2. Invalid output is sent back to the model with the exact validation errors.
3. Network errors, timeouts, HTTP 429 and 5xx are retried after 1s, then 2s.
4. Other HTTP errors, or a missing key, stop at once.
5. If nothing works, a fixed fallback ticket is returned with `needs_review: true`.

## Decisions

- **Fallback instead of an exception.** Callers always get the same type. They must
  check `needs_review`, because the fallback's labels are placeholders.
- **Fallback priority is high**, so a failed message is not left at the back of the queue.
- **No guessing.** `"Billing"` is rejected rather than silently lowercased.
- **Validation happens in code.** The script does not rely on a provider's JSON mode,
  so it is not tied to one provider.

## Limits

- Valid does not mean correct: a well-formed ticket can still have the wrong label.
- Tests and the demo use scripted model replies. They do not call a live API.
- `schema.json` records the 20-word limit as a description; the code enforces it.
