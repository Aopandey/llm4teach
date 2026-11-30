"""Chain-of-thought prompts for the LLM teacher.

Same structure and content as the authors' prompt/task_info.json (paper Fig. 2):
  * an instruction block: the task rules, the 5 available actions, and a 3-step CoT
    (1. what the agent sees/holds, 2. what it should do, 3. the action);
  * one example of the expected answer format, ending in  "Action: {...}".
The state description c(s) is sent as the user message.
"""

_RULES = {
    "default": (
        "In a locked 2D grid room, there is an agent whose task is to open the door. "
        "The door can only be opened while agent holds the key."
    ),
    "ColoredDoorKey": (
        "In a locked 2D grid room, agent can only open door while holding a key that matches "
        "color of door. Agent can only hold one object."
    ),
    # Generalization task (not in the paper): same instruction style, new goal and rules.
    "KeyCorridor": (
        "In a 2D grid with several rooms connected by doors, there is an agent whose task is to pick up "
        "the ball. The ball is in a room behind a locked door, which can only be opened while agent holds "
        "the key. Other doors open freely while exploring. Agent can only hold one object, so it must drop "
        "an object before picking up another."
    ),
}

_STEPS = (
    " The agent can perform the following actions: explore, go to <object>, pick up <object>, "
    "drop <object>, or open <object>. Please clarify which object the agent has seen and is "
    "holding given the information provided. Then, please inference what the agent should do "
    "in current state. Finally, please select the correct agent action."
)

_EXAMPLE = (
    "\nExample:\n"
    "Agent sees <key>, holds <nothing>.\n"
    "1. What agent sees and holds: Agent sees key, holds nothing, has not seen door yet.\n"
    "2. What should the agent do: the agent should go to the key and then, pick it up.\n"
    "3. Action: {go to <key>, pick up <key>}\n"
)


def system_prompt(task: str) -> str:
    return _RULES.get(task, _RULES["default"]) + _STEPS + _EXAMPLE
