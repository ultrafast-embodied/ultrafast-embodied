"""Fixed Qwen Observer image grid for the LIBERO cameras."""

from PIL import Image

# RPent sends 336px JPEGs. Qwen rounds 336 / (16 * 2) to 10 merged patches.
OBSERVER_SIDE = 320


def observer_image(rgb):
    """Mirror the official Qwen torchvision processor on decoded RGB bytes."""
    if rgb.size == (OBSERVER_SIDE, OBSERVER_SIDE):
        return rgb
    from torchvision.transforms.v2 import functional as tv
    from torchvision.transforms import InterpolationMode

    pixels = tv.resize(
        tv.pil_to_tensor(rgb),
        [OBSERVER_SIDE, OBSERVER_SIDE],
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    )
    return Image.fromarray(pixels.permute(1, 2, 0).numpy())
