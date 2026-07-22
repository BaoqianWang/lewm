"""Reacher (DMControl) variant with a static decorative object in a corner.

The object is visual-only: it is painted onto the rendered frame (not part
of the MuJoCo scene), so physics and the observation vector are unchanged.
Sizes are expressed in pixels of a 224x224 render, matching the TwoRoom /
PushT exterior variants.
"""

from __future__ import annotations

import numpy as np
from stable_worldmodel import spaces as swm_spaces
from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper


class ReacherWithExteriorObjectEnv(ReacherDMControlWrapper):
    """ReacherDMControlWrapper + one non-interactive square in an image corner."""

    # Distance from the image border to the square, in base-render pixels.
    CORNER_PAD = 8.0
    # Reference render size for exterior.radius units.
    BASE_SIZE = 224.0

    def __init__(
        self,
        task="qpos_match",
        seed=None,
        environment_kwargs=None,
        render_mode=None,
        init_value=None,
    ):
        super().__init__(
            task=task,
            seed=seed,
            environment_kwargs=environment_kwargs,
            render_mode=render_mode,
        )
        self.env_name = "ReacherWithExteriorObject"
        self._inject_exterior_variation_space()

        if init_value is not None:
            self.variation_space.set_init_value(init_value)

    def _inject_exterior_variation_space(self) -> None:
        exterior = swm_spaces.Dict(
            {
                "color": swm_spaces.RGBBox(
                    init_value=np.array([40, 120, 255], dtype=np.uint8)
                ),
                # Half-size of the square in pixels of a 224x224 render.
                "radius": swm_spaces.Box(
                    low=np.array([1.0], dtype=np.float32),
                    high=np.array([80.0], dtype=np.float32),
                    init_value=np.array([20.0], dtype=np.float32),
                    shape=(1,),
                    dtype=np.float32,
                ),
                # 0=top-left, 1=bottom-left, 2=top-right, 3=bottom-right
                "corner": swm_spaces.Discrete(4, init_value=0),
            },
            sampling_order=["color", "radius", "corner"],
        )
        self.variation_space.spaces["exterior"] = exterior
        order = list(getattr(self.variation_space, "_sampling_order", []))
        if order and "exterior" not in order:
            order.append("exterior")
            self.variation_space._sampling_order = order

    def render(self, width=224, height=224, camera_id=None):
        img = super().render(width, height, camera_id)

        ext = self.variation_space["exterior"]
        color = ext["color"].value
        scale = float(min(width, height)) / self.BASE_SIZE
        half = float(ext["radius"].value.item()) * scale
        pad = self.CORNER_PAD * scale
        corner = int(ext["corner"].value)

        cx = pad + half if corner in (0, 1) else float(width) - pad - half
        cy = pad + half if corner in (0, 2) else float(height) - pad - half

        x0 = max(0, int(np.floor(cx - half)))
        x1 = min(int(width), int(np.ceil(cx + half)) + 1)
        y0 = max(0, int(np.floor(cy - half)))
        y1 = min(int(height), int(np.ceil(cy + half)) + 1)

        img = np.array(img)  # physics.render output may be read-only
        if x1 > x0 and y1 > y0:
            img[y0:y1, x0:x1, 0] = int(color[0])
            img[y0:y1, x0:x1, 1] = int(color[1])
            img[y0:y1, x0:x1, 2] = int(color[2])
        return img
