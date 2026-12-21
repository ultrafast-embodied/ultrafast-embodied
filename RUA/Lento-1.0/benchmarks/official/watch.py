"""Reference image decode for the Observer transport tests."""
import base64
import io
from PIL import Image
from observer_image import observer_image


def _picture(url):
    raw = base64.b64decode(url.split(",", 1)[1])
    with Image.open(io.BytesIO(raw)) as image:
        return observer_image(image.convert("RGB"))
