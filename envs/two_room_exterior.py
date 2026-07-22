"""TwoRoom variant with a static decorative object in a room corner.

The object is visual-only (does not affect physics/obs dim) and sits inset
from the room border so it is clearly inside one of the two rooms.
"""

from __future__ import annotations

import numpy as np
import torch
from stable_worldmodel import spaces as swm_spaces
from stable_worldmodel.envs.two_room.env import TwoRoomEnv


class TwoRoomWithExteriorObjectEnv(TwoRoomEnv):
    """TwoRoomEnv + one non-interactive object in a room corner."""

    # How far past BORDER_SIZE / before the dividing wall to place the object.
    CORNER_PAD = 6.0

    def __init__(
        self,
        render_mode: str = "rgb_array",
        render_target: bool = False,
        init_value: dict | None = None,
    ):
        super().__init__(
            render_mode=render_mode,
            render_target=render_target,
            init_value=None,
        )
        self.env_name = "TwoRoomWithExteriorObject"
        self._inject_exterior_variation_space()

        # Keep the stock TwoRoom observation dim (10). The object is
        # visual-only so dataset-driven eval / EnvPool stacking stay compatible.

        if init_value is not None:
            self.variation_space.set_init_value(init_value)
            # Keep corner position consistent with the (possibly overridden) radius.
            self._refresh_position_init_from_corner()

        self.exterior_position = torch.zeros(2, dtype=torch.float32)

    def _refresh_position_init_from_corner(self) -> None:
        """Update exterior.position init so it matches corner + radius."""
        # Temporarily adopt init values so _corner_position can read them.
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
        """Add object params; default position is a room corner."""
        default_r = 20.0
        inset = float(self.BORDER_SIZE) + self.CORNER_PAD + default_r
        # Default: top-left corner of the left room
        default_pos = np.array([inset, inset], dtype=np.float32)

        exterior = swm_spaces.Dict(
            {
                "color": swm_spaces.RGBBox(
                    init_value=np.array([40, 120, 255], dtype=np.uint8)
                ),
                "radius": swm_spaces.Box(
                    low=np.array([1.0], dtype=np.float32),
                    high=np.array([40.0], dtype=np.float32),
                    init_value=np.array([default_r], dtype=np.float32),
                    shape=(1,),
                    dtype=np.float32,
                ),
                # 0=left-top, 1=left-bottom, 2=right-top, 3=right-bottom
                "corner": swm_spaces.Discrete(4, init_value=0),
                "position": swm_spaces.Box(
                    low=np.array([0.0, 0.0], dtype=np.float32),
                    high=np.array(
                        [float(self.IMG_SIZE - 1), float(self.IMG_SIZE - 1)],
                        dtype=np.float32,
                    ),
                    shape=(2,),
                    dtype=np.float32,
                    init_value=default_pos,
                    constrain_fn=self._constrain_object_in_room_corner,
                ),
            },
            sampling_order=["color", "radius", "corner", "position"],
        )
        self.variation_space.spaces["exterior"] = exterior
        order = list(getattr(self.variation_space, "_sampling_order", []))
        if "exterior" not in order:
            order.append("exterior")
        self.variation_space._sampling_order = order

    def _constrain_object_in_room_corner(self, pos) -> bool:
        """True iff the object sits fully inside the playable area (not in the wall)."""
        bs = float(self.BORDER_SIZE)
        r = float(self.variation_space["exterior"]["radius"].value.item())
        x, y = float(pos[0]), float(pos[1])

        # Inside border walls
        if x - r < bs or x + r > self.IMG_SIZE - bs:
            return False
        if y - r < bs or y + r > self.IMG_SIZE - bs:
            return False

        # Not overlapping the dividing wall (axis from variation / cache)
        half = int(self.variation_space["wall"]["thickness"].value) // 2
        wall_axis = int(self.variation_space["wall"]["axis"].value)
        c = float(self.WALL_CENTER)
        if wall_axis == 1:  # vertical wall
            if (c - half - r) <= x <= (c + half + r):
                return False
        else:  # horizontal wall
            if (c - half - r) <= y <= (c + half + r):
                return False
        return True

    def _corner_position(self, corner: int) -> np.ndarray:
        """Map corner index -> xy inside one room (clear of borders and wall)."""
        r = float(self.variation_space["exterior"]["radius"].value.item())
        inset = float(self.BORDER_SIZE) + self.CORNER_PAD + r
        half = int(self.variation_space["wall"]["thickness"].value) // 2
        wall_axis = int(self.variation_space["wall"]["axis"].value)
        c = float(self.WALL_CENTER)

        if wall_axis == 1:  # vertical wall → left / right rooms
            left_x = min(inset, c - half - self.CORNER_PAD - r)
            right_x = max(
                float(self.IMG_SIZE) - inset, c + half + self.CORNER_PAD + r
            )
            top_y = inset
            bot_y = float(self.IMG_SIZE) - inset
        else:  # horizontal wall → top / bottom rooms
            left_x = inset
            right_x = float(self.IMG_SIZE) - inset
            top_y = min(inset, c - half - self.CORNER_PAD - r)
            bot_y = max(
                float(self.IMG_SIZE) - inset, c + half + self.CORNER_PAD + r
            )

        corners = {
            0: (left_x, top_y),
            1: (left_x, bot_y),
            2: (right_x, top_y),
            3: (right_x, bot_y),
        }
        x, y = corners[int(corner) % 4]
        return np.array([x, y], dtype=np.float32)

    def _sync_exterior_position_from_corner(self) -> None:
        corner = int(self.variation_space["exterior"]["corner"].value)
        pos = self._corner_position(corner)
        self.variation_space["exterior"]["position"].set_value(pos)
        self.exterior_position = torch.as_tensor(pos, dtype=torch.float32)

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        options = options or {}

        if "exterior_state" in options:
            pos = np.asarray(options["exterior_state"], dtype=np.float32)
            self.variation_space["exterior"]["position"].set_value(pos)
            self.exterior_position = torch.as_tensor(pos, dtype=torch.float32)
        else:
            self._sync_exterior_position_from_corner()

        # Re-render goal image so the object appears there too
        self._target_img = self._render_frame(agent_pos=self.target_position)

        obs = self._get_obs()
        info = self._get_info()
        info["distance_to_target"] = float(
            torch.norm(self.agent_position - self.target_position)
        )
        return obs, info

    def _get_info(self):
        info = super()._get_info()
        info["exterior_state"] = self.exterior_position.detach().cpu().numpy()
        return info

    def _render_frame(self, agent_pos: torch.Tensor):
        img = super()._render_frame(agent_pos)

        color = self.variation_space["exterior"]["color"].value
        radius = float(self.variation_space["exterior"]["radius"].value.item())
        half = radius
        cx = float(self.exterior_position[0])
        cy = float(self.exterior_position[1])
        square = (
            (self.grid_x >= cx - half)
            & (self.grid_x <= cx + half)
            & (self.grid_y >= cy - half)
            & (self.grid_y <= cy + half)
        )
        if square.any():
            img[0, square] = int(color[0])
            img[1, square] = int(color[1])
            img[2, square] = int(color[2])
        return img

    def _set_exterior_state(self, exterior_state):
        pos = np.asarray(exterior_state, dtype=np.float32)
        self.variation_space["exterior"]["position"].set_value(pos)
        self.exterior_position = torch.as_tensor(pos, dtype=torch.float32)
