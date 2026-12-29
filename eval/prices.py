"""What Gemini calls cost, at list price on Vertex AI."""

# USD per million tokens, input and output. Thinking is billed as output.
PRICES = {"gemini-3.5-flash": (1.50, 9.00)}


def usage_and_cost(usage, model):
    """(tokens, USD) for one call, from the counts Gemini sends back with it."""
    tokens = {
        "input": usage.prompt_token_count,
        "output": usage.candidates_token_count or 0,
        "thinking": usage.thoughts_token_count or 0,
    }
    price_in, price_out = PRICES[model]
    return tokens, (tokens["input"] * price_in + (tokens["output"] + tokens["thinking"]) * price_out) / 1e6


def most_call_usd(model, instructions, chars, max_output_tokens):
    """The most a short call can cost: its instructions, up to `chars` characters from the customer, and every output
    token allowed. It counts a token per character, where English has about four characters to a token."""
    price_in, price_out = PRICES[model]
    return ((len(instructions) + chars) * price_in + max_output_tokens * price_out) / 1e6
