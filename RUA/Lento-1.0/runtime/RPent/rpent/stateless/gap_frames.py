"""Hide lossless PNG generation under the map RPC and reuse the exact registered pair."""
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from collections import OrderedDict
from io import BytesIO

_WORKERS = ThreadPoolExecutor(max_workers=2, thread_name_prefix="frame-png")
_LOCK = Lock()
_RECENT = OrderedDict()
_CAMERAS = ("agentview", "wrist")


def start(obs):
    if obs._png_cache is not None or getattr(obs, "_gap_images", None) is not None:
        return
    if tuple(f.camera for f in obs.frames) != _CAMERAS:
        return
    if any(f.rgb.flags.writeable or f.rgb.shape != (512, 512, 3)
           or f.observation_id != obs.observation_id for f in obs.frames):
        return
    from components.tools.lento.state_format import encode_png_bytes
    obs._gap_images = tuple(_WORKERS.submit(encode_png_bytes, f.rgb) for f in obs.frames)


def finish(obs):
    tasks = getattr(obs, "_gap_images", None)
    if not tasks or obs._png_cache is not None:
        return
    try:
        pair = []
        for frame, job in zip(obs.frames, tasks, strict=True):
            meta = dict(camera=frame.camera, observation_id=obs.observation_id,
                        width=frame.rgb.shape[1], height=frame.rgb.shape[0])
            pair.append((meta, job.result()))
    except Exception:
        # The unmodified synchronous encoder below can handle a failed worker.
        obs._gap_images = None
        return
    token = getattr(obs, "_gap_token", None)
    with _LOCK:
        _RECENT[obs.observation_id] = (
            token, tuple(item[1] for item in pair), tuple(f.rgb for f in obs.frames)
        )
        _RECENT.move_to_end(obs.observation_id)
        while len(_RECENT) > 6:
            _RECENT.popitem(last=False)
    obs._png_cache = tuple(pair)
    obs._gap_images = None


def planner_refs(images):
    if len(images) != 2:
        return None
    oid = images[0].meta.get("observation_id")
    if not oid or images[1].meta.get("observation_id") != oid:
        return None
    if tuple(img.meta.get("camera") for img in images) != _CAMERAS:
        return None
    with _LOCK:
        if not _RECENT or next(reversed(_RECENT)) != oid:
            return None
        token, encoded, _ = _RECENT[oid]
    if not token or any(img.png_bytes != png for img, png in zip(images, encoded, strict=True)):
        return None
    return tuple(f"ruainfer://lento-frame/{token}/{cam}" for cam in _CAMERAS)


def ground_ref(rgb):
    with _LOCK:
        if not _RECENT:
            return None
        token, _, frames = next(reversed(_RECENT.values()))
        if token:
            for cam, saved in zip(_CAMERAS, frames, strict=True):
                if rgb is saved and not saved.flags.writeable:
                    return "ruainfer://lento-ground/" + token + "/" + cam
    return None


def observer_input(png):
    # Keep the original resize, color and JPEG options. Only skip a lossless round-trip.
    from PIL import Image
    with _LOCK:
        recent = tuple(reversed(_RECENT.values()))
    for _, encoded, frames in recent:
        for saved, rgb in zip(encoded, frames, strict=True):
            if saved is png or saved == png:
                return Image.fromarray(rgb)
    return Image.open(BytesIO(png))

def observer_ref(img, max_side, fmt, quality):
    if (max_side, fmt, quality) != (336, "jpeg", 80):
        return None
    if img.meta.get("encoded_format") == fmt or not img.png_bytes:
        return None
    oid = img.meta.get("observation_id")
    camera = img.meta.get("camera")
    with _LOCK:
        pairs = tuple(reversed(_RECENT.items()))
    for mapped, (token, encoded, _) in pairs:
        if not token or (oid and oid != mapped):
            continue
        for name, png in zip(_CAMERAS, encoded, strict=True):
            if camera and camera != name:
                continue
            if img.png_bytes is png or img.png_bytes == png:
                return "ruainfer://lento-observer/" + token + "/" + name
    return None
