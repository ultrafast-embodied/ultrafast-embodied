"""OpenAI chat wire format for RPent's two-camera Lento task only."""

import base64
import io
import json
import time
import uuid
from PIL import Image

from planner_code import planner_code
from observer_image import observer_image

MODEL = "Qwen-Lento-1.0"


def unpack(body):
    if body.get("model") != MODEL or body.get("stream") or body.get("n", 1) != 1:
        raise ValueError("Expected a single non-streaming Lento completion")
    tools = body.get("tools") or []
    if tools and [t["function"]["name"] for t in tools] != ["python"]:
        raise ValueError("Only RPent's python tool is supported")
    messages, images = [], []
    resolved = None
    if tools:
        from gap_cache import PREFIX, FRAMES
        urls = [p["image_url"]["url"] for m in body["messages"]
                if isinstance(m["content"], list) for p in m["content"]
                if p["type"] == "image_url"]
        if any(u.startswith(PREFIX) for u in urls):
            resolved = FRAMES.resolve(urls)
    for msg in body["messages"]:
        content = msg["content"]
        if isinstance(content, list):
            parts = []
            for part in content:
                if part["type"] == "text":
                    parts.append(part)
                    continue
                if part["type"] != "image_url":
                    raise ValueError("Unsupported chat content")
                if resolved is not None:
                    images.append(resolved[len(images)])
                    parts.append({"type": "image"})
                    continue
                url = part["image_url"]["url"]
                if not tools and url.startswith("ruainfer://lento-observer/"):
                    from gap_cache import FRAMES
                    images.append(FRAMES.observation(url))
                    parts.append({"type": "image"})
                    continue
                header, data = url.split(",", 1)
                if header not in ("data:image/png;base64", "data:image/jpeg;base64"):
                    raise ValueError("Expected inline PNG or JPEG")
                with Image.open(
                    io.BytesIO(base64.b64decode(data, validate=True))
                ) as im:
                    if max(im.size) > 512:
                        raise ValueError("Image exceeds the LIBERO camera size")
                    rgb = im.convert("RGB")
                if tools and rgb.size != (512, 512):
                    raise ValueError("Expected 512px planner views")
                if not tools:
                    rgb = observer_image(rgb)
                images.append(rgb)
                parts.append({"type": "image"})
            content = parts
        messages.append({"role": msg["role"], "content": content})
    if tools and len(images) != 2:
        raise ValueError("Expected both agentview and wrist")
    limit = int(
        body.get("max_completion_tokens")
        or body.get("max_tokens")
        or (8192 if tools else 96)
    )
    if limit < 1 or limit > (8192 if tools else 96):
        raise ValueError("Output length outside the supported RPent workload")
    return messages, images, tools, limit


def completion(text, n, k, cached, *, planner, limit):
    text = text.split("<|im_end|>", 1)[0].split("<|endoftext|>", 1)[0].strip()
    message = dict(role="assistant", content=text)
    reason = "length" if k >= limit else "stop"
    code = planner_code(text) if planner else None
    if code is not None:
        call = dict(name="python", arguments=json.dumps({"code": code}))
        message.update(
            content=None,
            tool_calls=[
                dict(id="call_" + uuid.uuid4().hex, type="function", function=call)
            ],
        )
        reason = "tool_calls"
    return dict(
        id="chatcmpl-" + uuid.uuid4().hex,
        object="chat.completion",
        created=int(time.time()),
        model=MODEL,
        choices=[dict(index=0, message=message, finish_reason=reason)],
        usage=dict(
            prompt_tokens=n,
            completion_tokens=k,
            total_tokens=n + k,
            prompt_tokens_details=dict(cached_tokens=cached),
        ),
    )
