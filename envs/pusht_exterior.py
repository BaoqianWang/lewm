"""PushT variant with a static decorative object in a corner.

The object is visual-only (no pymunk body / no physics) and sits inset
from the walls so it is clearly inside the play area.
"""

from __future__ import annotations

import numpy as np
from stable_worldmodel import spaces as swm_spaces
from stable_worldmodel.envs.pusht.env import PushT


class PushTWithExteriorObjectEnv(PushT):
    """PushT + one non-interactive colored square in a canvas corner."""

    # How far past the wall inset to place the object.
    CORNER_PAD = 6.0
    # Walls are segments from (5,5)-(506,506) with radius 2.
    WALL_INSET = 7.0

    def __init__(
        self,
        block_cog=None,
        damping=None,
        render_action=False,
        resolution=224,
        with_target=True,
        render_mode="rgb_array",
        relative=True,
        init_value=None,
    ):
        super().__init__(
            block_cog=block_cog,
            damping=damping,
            render_action=render_action,
            resolution=resolution,
            with_target=with_target,
            render_mode=render_mode,
            relative=relative,
            init_value=None,
        )
        self.env_name = "PushTWithExteriorObject"
        self._inject_exterior_variation_space()

        if init_value is not None:
            self.variation_space.set_init_value(init_value)
            self._refresh_position_init_from_corner()

        self.exterior_position = np.zeros(2, dtype=np.float32)

    def _refresh_position_init_from_corner(self) -> None:
        """Update exterior.position init so it matches corner + radius."""
        ext = self.variation_space["exterior"]
        for key in ("radius", "corner"):
            space = ext[key]
            if hasattr(space, "set_value") and hasattr(space, "_init_value"):
                space.set_value(space._init_value)
        corner = int(ext["corner"].value)
        pos = self._corner_position(corner)
        ext["position"].set_init_value(pos)
        ext["position"].set_value(pos)

    def _inject_exterior_variation_space(self) -> None:
        """Add object params; default position is a canvas corner."""
        default_r = 20.0
        inset = self.WALL_INSET + self.CORNER_PAD + default_r
        default_pos = np.array([inset, inset], dtype=np.float32)

        exterior = swm_spaces.Dict(
            {
                "color": swm_spaces.RGBBox(
                    init_value=np.array([40, 120, 255], dtype=np.uint8)
                ),
                "radius": swm_spaces.Box(
                    low=np.array([1.0], dtype=np.float32),
                    high=np.array([80.0], dtype=np.float32),
                    init_value=np.array([default_r], dtype=np.float32),
                    shape=(1,),
                    dtype=np.float32,
                ),
                # 0=top-left, 1=bottom-left, 2=top-right, 3=bottom-right
                "corner": swm_spaces.Discrete(4, init_value=0),
                "position": swm_spaces.Box(
                    low=np.array([0.0, 0.0], dtype=np.float32),
                    high=np.array(
                        [
                            float(self.window_size - 1),
                            float(self.window_size - 1),
                        ],
                        dtype=np.float32,
                    ),
                    shape=(2,),
                    dtype=np.float32,
                    init_value=default_pos,
                    constrain_fn=self._constrain_object_in_play_area,
                ),
            },
            sampling_order=["color", "radius", "corner", "position"],
        )
        self.variation_space.spaces["exterior"] = exterior
        order = list(getattr(self.variation_space, "_sampling_order", []))
        if "exterior" not in order:
            order.append("exterior")
        self.variation_space._sampling_order = order

    def _constrain_object_in_play_area(self, pos) -> bool:
        """True iff the square sits fully inside the walls."""
        r = float(self.variation_space["exterior"]["radius"].value.item())
        x, y = float(pos[0]), float(pos[1])
        lo = self.WALL_INSET + r
        hi = float(self.window_size) - self.WALL_INSET - r
        return lo <= x <= hi and lo <= y <= hi

    def _corner_position(self, corner: int) -> np.ndarray:
        """Map corner index -> xy inside the play area (clear of walls)."""
        r = float(self.variation_space["exterior"]["radius"].value.item())
        inset = self.WALL_INSET + self.CORNER_PAD + r
        hi = float(self.window_size) - inset
        corners = {
            0: (inset, inset),  # top-left
            1: (inset, hi),  # bottom-left
            2: (hi, inset),  # top-right
            3: (hi, hi),  # bottom-right
        }
        x, y = corners[int(corner) % 4]
        return np.array([x, y], dtype=np.float32)

    def _sync_exterior_position_from_corner(self) -> None:
        corner = int(self.variation_space["exterior"]["corner"].value)
        pos = self._corner_position(corner)
        self.variation_space["exterior"]["position"].set_value(pos)
        self.exterior_position = np.asarray(pos, dtype=np.float32)

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        options = options or {}

        if "exterior_state" in options:
            pos = np.asarray(options["exterior_state"], dtype=np.float32)
            self.variation_space["exterior"]["position"].set_value(pos)
            self.exterior_position = pos
        else:
            self._sync_exterior_position_from_corner()

        # Re-render goal image so the distractor appears there too.
        current_state = self._get_obs()
        if self.goal_state is not None:
            self._set_state(self.goal_state)
            self._goal = self.render()
            self._set_state(current_state)

        state = self._get_obs()
        proprio = np.concatenate((state[:2], state[-2:]))
        observation = {"proprio": proprio, "state": state}
        info = self._get_info()
        return observation, info

    def _get_info(self):
        info = super()._get_info()
        info["exterior_state"] = np.asarray(
            self.exterior_position, dtype=np.float32
        )
        return info

    def _render_frame(self, mode):
        img = super()._render_frame(mode)

        color = self.variation_space["exterior"]["color"].value
        radius = float(self.variation_space["exterior"]["radius"].value.item())
        # Parent returns an image already resized to render_size.
        scale = float(self.render_size) / float(self.window_size)
        half = radius * scale
        cx = float(self.exterior_position[0]) * scale
        cy = float(self.exterior_position[1]) * scale

        h, w = img.shape[:2]
        x0 = max(0, int(np.floor(cx - half)))
        x1 = min(w, int(np.ceil(cx + half)) + 1)
        y0 = max(0, int(np.floor(cy - half)))
        y1 = min(h, int(np.ceil(cy + half)) + 1)
        if x1 > x0 and y1 > y0:
            img[y0:y1, x0:x1, 0] = int(color[0])
            img[y0:y1, x0:x1, 1] = int(color[1])
            img[y0:y1, x0:x1, 2] = int(color[2])
        return img

    def _set_exterior_state(self, exterior_state):
        pos = np.asarray(exterior_state, dtype=np.float32)
        self.variation_space["exterior"]["position"].set_value(pos)
        self.exterior_position = pos
