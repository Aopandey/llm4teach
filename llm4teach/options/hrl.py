"""Hierarchical RL baseline: the policy chooses an option instead of a primitive action.

Same options and same plans the LLM can propose, so this baseline isolates the value of the
LLM's *choice* of option. Each step the chosen plan is executed for one primitive action and
re-chosen next step (like the teacher). Discrete choices, in a fixed order:
    0 explore | 1 get key #1 | 2 get key #2 | 3 open door #1 | 4 open door #2 | 5 drop
"Key #i" / "door #i" = the i-th remembered one (map order); in KeyCorridor the ball joins the keys and
only the locked door counts. Choosing a slot that is empty is a no-op.
"""

import gymnasium as gym

from ..obs import DOOR_LOCKED, ObsView
from .options import DONE, Drop, DropNearby, Explore, GoTo, Open, Pickup, execute_plan

N_OPTIONS = 6


class OptionActions(gym.ActionWrapper):
    def __init__(self, env, lava_passable: bool = True, drop_nearby: bool = False):
        super().__init__(env)
        self.action_space = gym.spaces.Discrete(N_OPTIONS)
        self.lava_passable = lava_passable
        self.drop_nearby = drop_nearby  # KeyCorridor: same drop skill the teacher gets there
        self._image = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._image = obs["image"]
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        self._image = obs["image"]
        return obs, reward, terminated, truncated, info

    def action(self, choice: int) -> int:
        view = ObsView(self._image)
        lp = self.lava_passable
        # "keys" = pickable objects (the ball in KeyCorridor is slot 2); "doors" = locked doors only.
        # For the DoorKey tasks this is exactly keys / doors, since all their doors are locked.
        keys = view.objects("key") + view.objects("ball")
        doors = [d for d in view.objects("door") if d.state == DOOR_LOCKED]
        if choice == 0:
            plan = [Explore(lp)]
        elif choice in (1, 2):
            plan = [GoTo(keys[choice - 1].pos, lp), Pickup] if len(keys) >= choice else []
        elif choice in (3, 4):
            plan = [GoTo(doors[choice - 3].pos, lp), Open] if len(doors) >= choice - 2 else []
        else:
            plan = [DropNearby() if self.drop_nearby else Drop]
        return execute_plan(plan, view) if plan else DONE
