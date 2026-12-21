"""Private in-process RGB handles for frame pairs already sent to the integrated map."""
from collections import OrderedDict
from threading import Lock
import secrets

OBS_PREFIX = "ruainfer://lento-observer/"


def observer_pair(rgb_pair):
    # Reproduce the 336px quality-80 JPEG and the server's 320px transform exactly.
    import io
    from PIL import Image
    from observer_image import observer_image
    out = []
    for frame in rgb_pair:
        view = Image.fromarray(frame).resize((336, 336), Image.Resampling.BILINEAR)
        payload = io.BytesIO()
        view.save(payload, format="JPEG", quality=80)
        payload.seek(0)
        with Image.open(payload) as im:
            out.append(observer_image(im.convert("RGB")))
    return tuple(out)


PREFIX = "ruainfer://lento-frame/"


class FramePairs:
    def __init__(self):
        self.pairs = OrderedDict()
        self.lock = Lock()
        self.episode = None

    def publish(self, episode, oid, frames, photos=None):
        if tuple(f.camera for f in frames) != ("agentview", "wrist"):
            raise ValueError("Unexpected camera order")
        if any(f.observation_id != oid or f.rgb.shape != (512, 512, 3) for f in frames):
            raise ValueError("Invalid observation frames")
        token = secrets.token_hex(16)
        with self.lock:
            if self.episode != episode:
                self.pairs.clear()
                self.episode = episode
            self.pairs[token] = (tuple(f.rgb for f in frames), photos)
            if len(self.pairs) > 8:
                self.pairs.popitem(last=False)
        return token

    def resolve(self, urls):
        if len(urls) != 2 or not all(u.startswith(PREFIX) for u in urls):
            raise ValueError("A frame reference requires a pair")
        token = urls[0][len(PREFIX):].split("/")[0]
        if urls != [PREFIX + token + "/" + k for k in ("agentview", "wrist")]:
            raise ValueError("Mismatched frame reference")
        with self.lock:
            pair = self.pairs.get(token)
        if pair is None:
            raise ValueError("Expired frame reference")
        return pair[0]

    def ground_image(self, url):
        prefix = "ruainfer://lento-ground/"
        if not url.startswith(prefix):
            raise ValueError("Invalid camera reference")
        token, camera = url[len(prefix):].split("/")
        idx = ("agentview", "wrist").index(camera)
        with self.lock:
            pair = self.pairs.get(token)
            if pair is None:
                raise ValueError("Expired Molmo frame")
            return pair[0][idx]


    def observation(self, url):
        if not url.startswith(OBS_PREFIX):
            raise ValueError("Unknown observer reference")
        token, camera = url[len(OBS_PREFIX):].split("/")
        idx = ("agentview", "wrist").index(camera)
        with self.lock:
            pair = self.pairs.get(token)
        if pair is None:
            raise ValueError("Expired observer reference")
        rgb, pending = pair
        views = pending.result() if pending is not None else observer_pair(rgb)
        return views[idx]


FRAMES = FramePairs()
