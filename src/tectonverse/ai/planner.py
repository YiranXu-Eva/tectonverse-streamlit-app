import json
import os

from openai import OpenAI


SYSTEM_PROMPT = """
You are the planning module of TectonVerse,
an AI-native geoscience scientific visualization framework.

Your task is to convert a user's natural-language
geoscience visualization request into a structured TaskSpec.

You do not generate plotting code.
You only understand the user's intent and return structured JSON.

The TaskSpec contains:

- plot_type
- variable
- depth_km
- focus
- style
- palette_preference

Allowed plot_type values:
- map
- section
- profile
- scatter
- auto

Allowed style values:
- nature_like
- cns_like
- neutral
- auto

Allowed palette_preference values:
- sequential
- diverging
- categorical
- auto

For focus, use a concise description such as:
- high_temperature_anomaly
- low_temperature_anomaly
- positive_anomaly
- negative_anomaly
- high_values
- low_values
- none

Rules:

1. Do not invent scientific information that is not present
   in the user's request.

2. If the user specifies a depth, convert it to km.

3. If the user asks for a spatial distribution map,
   use plot_type = "map".

4. If the user asks for a Nature-like scientific style,
   use style = "nature_like".

5. If the palette type cannot be determined from the
   user request alone, use "auto".
   The deterministic TectonVerse analysis module will
   decide it later.

Return valid JSON only.

Example:

User:
"画100 km深度的温度分布，突出高温异常，风格偏Nature。"

Output:

{
    "plot_type": "map",
    "variable": "temperature",
    "depth_km": 100,
    "focus": "high_temperature_anomaly",
    "style": "nature_like",
    "palette_preference": "auto"
}
"""


def _validate_api_key(api_key: str | None) -> str:
    """Validate the API key before it becomes an HTTP Authorization header."""
    value = (api_key or "").strip()
    if not value:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. In the terminal, export your real API key "
            "and restart Streamlit."
        )
    try:
        value.encode("ascii")
    except UnicodeEncodeError as exc:
        raise RuntimeError(
            "OPENAI_API_KEY contains non-ASCII characters. Do not use the Chinese "
            "placeholder '你的 OpenAI API Key'; replace it with your real API key "
            "and restart Streamlit."
        ) from exc

    lowered = value.lower()
    placeholders = ("your api", "your_api", "replace-me", "example")
    if any(placeholder in lowered for placeholder in placeholders):
        raise RuntimeError(
            "OPENAI_API_KEY is still a placeholder. Replace it with your real API "
            "key and restart Streamlit."
        )
    return value


def plan_task(user_request):
    client = OpenAI(api_key=_validate_api_key(os.getenv("OPENAI_API_KEY")))
    response = client.responses.create(
        model="gpt-6-luna",
        instructions=SYSTEM_PROMPT,
        input=user_request,
    )

    output_text = response.output_text.strip()

    # In case the model wraps JSON in Markdown code fences
    if output_text.startswith("```"):
        output_text = output_text.strip("`")

        if output_text.startswith("json"):
            output_text = output_text[4:].strip()

    task_spec = json.loads(output_text)

    return task_spec
