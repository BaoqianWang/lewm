"""Local envs registered for le-wm eval/train scripts."""

from gymnasium.envs.registration import register

from .pusht_exterior import PushTWithExteriorObjectEnv
from .reacher_exterior import ReacherWithExteriorObjectEnv
from .two_room_exterior import TwoRoomWithExteriorObjectEnv
from .two_room_moving import TwoRoomWithMovingObjectEnv

_SPECS = (
    (
        "local/TwoRoomExterior-v1",
        "envs.two_room_exterior:TwoRoomWithExteriorObjectEnv",
    ),
    (
        "local/TwoRoomMovingObject-v1",
        "envs.two_room_moving:TwoRoomWithMovingObjectEnv",
    ),
    (
        "local/PushTExterior-v1",
        "envs.pusht_exterior:PushTWithExteriorObjectEnv",
    ),
    (
        "local/ReacherExterior-v1",
        "envs.reacher_exterior:ReacherWithExteriorObjectEnv",
    ),
)

for _id, _entry in _SPECS:
    try:
        register(id=_id, entry_point=_entry)
    except Exception:
        pass

__all__ = [
    "TwoRoomWithExteriorObjectEnv",
    "TwoRoomWithMovingObjectEnv",
    "PushTWithExteriorObjectEnv",
    "ReacherWithExteriorObjectEnv",
]
