"""
Smart palette suggestion via the Claude API.

Sends a downscaled copy of the uploaded image to Claude with a request
for a contextually appropriate flat-coloring palette (e.g. an underwater
photo gets ocean tones, an autumn forest gets warm foliage colors).

Requires the ANTHROPIC_API_KEY environment variable. Fails soft: callers
catch SmartPaletteError and fall back to a stock palette so processing
never breaks because of a network or API issue.
"""

import base64
import io
import json
import logging
import os
from typing import Dict, List

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

MODEL = os.environ.get("SMART_PALETTE_MODEL", "claude-haiku-4-5")
MAX_SIDE = 512  # analysis doesn't need full resolution; keeps tokens low


class SmartPaletteError(Exception):
    pass


def _encode_jpeg_b64(image_np: np.ndarray) -> str:
    h, w = image_np.shape[:2]
    if max(h, w) > MAX_SIDE:
        f = MAX_SIDE / max(h, w)
        image_np = cv2.resize(image_np, (int(w * f), int(h * f)),
                              interpolation=cv2.INTER_AREA)
    buf = io.BytesIO()
    Image.fromarray(image_np).convert("RGB").save(buf, format="JPEG",
                                                  quality=80)
    return base64.standard_b64encode(buf.getvalue()).decode()


def _build_prompt(max_colors: int, is_lineart: bool) -> str:
    if is_lineart:
        context = """The attached image is an UNCOLORED coloring book page \
(black line art on white). First identify what the drawing depicts, then \
design the palette you would use to color that subject in."""
    else:
        context = """The attached image is a photograph. It will be \
converted to line art and then colored. First identify the scene, then \
design a palette that suits it contextually (an ocean scene suggests \
water and sand tones, a desert suggests warm earth, a night scene \
suggests deep cool colors, and so on)."""

    return f"""You are choosing a color palette for a four-color-theorem \
coloring app. The image will be divided into regions and each region \
filled with ONE of exactly {max_colors} flat colors, with black line work \
drawn on top.

{context}

Rules for the palette:
- Exactly {max_colors} colors as RGB triplets, each channel 0-255.
- Colors must be clearly distinguishable from each other.
- Every color must contrast well against black lines: keep each color's \
luminance above roughly 60.
- Spread the luminances out (include at least one darker and one \
lighter color) so shading structure reads well.
- Flat, print-friendly colors; avoid near-black and pure white.
- Give each color a short role describing what it is meant to paint.

Respond with ONLY a JSON object, no markdown fences, no prose:
{{"subject": "<one short sentence: what you see in the image>", \
"name": "<2-4 word palette name>", \
"rationale": "<one sentence on why this palette fits>", \
"colors": [{{"rgb": [r,g,b], "role": "<2-4 words>"}}, ...]}}"""


def _parse_response(text: str, max_colors: int) -> Dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.startswith("json"):
            cleaned = cleaned[4:]
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end == -1:
        raise SmartPaletteError("No JSON object in model response")
    data = json.loads(cleaned[start:end + 1])

    raw = data.get("colors")
    if not isinstance(raw, list) or len(raw) < max_colors:
        raise SmartPaletteError("Response missing colors")

    palette, roles = [], []
    for entry in raw[:max_colors]:
        if isinstance(entry, dict):
            rgb = entry.get("rgb")
            role = str(entry.get("role", ""))[:40]
        else:  # tolerate the bare [[r,g,b]] shape
            rgb, role = entry, ""
        if not isinstance(rgb, (list, tuple)) or len(rgb) != 3:
            raise SmartPaletteError(f"Bad color entry: {entry!r}")
        palette.append([int(np.clip(int(v), 0, 255)) for v in rgb])
        roles.append(role)

    return {
        "subject": str(data.get("subject", ""))[:200],
        "name": str(data.get("name", "Smart palette"))[:60],
        "rationale": str(data.get("rationale", ""))[:300],
        "colors": palette,
        "roles": roles,
    }


def suggest_palette(image_np: np.ndarray, max_colors: int = 4,
                    is_lineart: bool = False) -> Dict:
    """
    Ask Claude to identify the image and design a fitting palette.

    Returns {"subject", "name", "rationale", "colors": [[r,g,b]],
    "roles": [str]}. Raises SmartPaletteError on any failure
    (no key, network, bad JSON).
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise SmartPaletteError(
            "ANTHROPIC_API_KEY is not set on the server")

    try:
        import anthropic
    except ImportError as e:
        raise SmartPaletteError("anthropic package not installed") from e

    try:
        client = anthropic.Anthropic(api_key=api_key, timeout=30.0)
        message = client.messages.create(
            model=MODEL,
            max_tokens=400,
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": _encode_jpeg_b64(image_np),
                        },
                    },
                    {"type": "text", "text": _build_prompt(max_colors, is_lineart)},
                ],
            }],
        )
        text = "".join(
            block.text for block in message.content
            if getattr(block, "type", "") == "text"
        )
    except SmartPaletteError:
        raise
    except Exception as e:
        raise SmartPaletteError(f"Claude API call failed: {e}") from e

    result = _parse_response(text, max_colors)
    logger.info(f"Smart palette '{result['name']}' "
                f"(subject: {result['subject']}): {result['colors']}")
    return result
