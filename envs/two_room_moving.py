"""TwoRoom with a visual-only object that slides vertically in a room column.

The object does not collide with the agent (red ball) or change the
observation vector — it only appears in rendered pixels.
"""

from __future__ import annotations

import numpy as np
import torch

from .two_room_exterior import TwoRoomWithExteriorObjectEnv


class TwoRoomWithMovingObjectEnv(TwoRoomWithExteriorObjectEnv):
    """Blue square oscillates from top corner to bottom corner of one room."""

    def __init__(
        self,
        render_mode: str = "rgb_array",
        render_target: bool = False,
        init_value: dict | None = None,
        object_speed: float = 3.0,
    ):
        super().__init__(
            render_mode=render_mode,
            render_target=render_target,
            init_value=init_value,
        )
        self.env_name = "TwoRoomWithMovingObject"
        self.object_speed = float(object_speed)
        self._object_vy = abs(self.object_speed)
        self._y_min = 0.0
        self._y_max = float(self.IMG_SIZE)
        self._object_x = 0.0

    def _setup_vertical_path(self) -> None:
        """Lock x to a room column; y travels between that column's top/bottom."""
        corner = int(self.variation_space["exterior"]["corner"].value)
        # corners 0,1 = left room; 2,3 = right room
        if corner in (0, 1):
            top = self._corner_position(0)
            bot = self._corner_position(1)
        else:
            top = self._corner_position(2)
            bot = self._corner_position(3)

        self._object_x = float(top[0])
        self._y_min = float(min(top[1], bot[1]))
        self._y_max = float(max(top[1], bot[1]))
        # Start at the upper corner
        pos = np.array([self._object_x, self._y_min], dtype=np.float32)
        self.variation_space["exterior"]["position"].set_value(pos)
        self.exterior_position = torch.as_tensor(pos, dtype=torch.float32)
        self._object_vy = abs(self.object_speed)

    def _advance_object(self) -> None:
        """Move the distractor vertically; bounce at top/bottom corners."""
        y = float(self.exterior_position[1]) + self._object_vy
        if y >= self._y_max:
            y = self._y_max
            self._object_vy = -abs(self.object_speed)
        elif y <= self._y_min:
            y = self._y_min
            self._object_vy = abs(self.object_speed)

        pos = np.array([self._object_x, y], dtype=np.float32)
        self.variation_space["exterior"]["position"].set_value(pos)
        self.exterior_position = torch.as_tensor(pos, dtype=torch.float32)

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self._setup_vertical_path()
        # Refresh goal image with object at the start of its path
        self._target_img = self._render_frame(agent_pos=self.target_position)
        info = self._get_info()
        info["distance_to_target"] = float(
            torch.norm(self.agent_position - self.target_position)
        )
        return self._get_obs(), info

    def step(self, action):
        # Visual-only motion — does not affect agent physics / reward.
        self._advance_object()
        # Exterior base does not override step; this hits TwoRoomEnv.step.
        obs, reward, terminated, truncated, info = TwoRoomWithExteriorObjectEnv.__bases__[0].step(
            self, action
        )
        info = self._get_info()
        info["distance_to_target"] = float(
            torch.norm(self.agent_position - self.target_position)
        )
        return obs, reward, terminated, truncated, info
