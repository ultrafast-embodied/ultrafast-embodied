"""LIBERO cameras and action fields in the order used by GR00T."""

CAMERAS = ("image", "wrist_image")
FIELDS = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")
LANG = "annotation.human.action.task_description"


def observation(images, state, prompt):
    video = {k: img.reshape(1, 1, 256, 256, 3) for k, img in zip(CAMERAS, images, strict=True)}
    fields = {k: state[i : i + (2 if i == 6 else 1)].reshape(1, 1, -1) for i, k in enumerate(FIELDS)}
    return {"video": video, "state": fields, "language": {LANG: [[prompt]]}}
