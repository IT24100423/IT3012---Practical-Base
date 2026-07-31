"""Agents used by the grid-hunt simulations."""

import random


class GreedyGridAgent:
    """A simple baseline agent that chooses a random legal-looking direction."""

    def __init__(self):
        self.actions_pool = ["Up", "Down", "Left", "Right"]

    def sense_and_act(self, percept: dict) -> str:
        return random.choice(self.actions_pool)


class SimpleReflexAgent:
    """An agent whose decision depends only on the current percept."""

    def sense_and_act(self, percept: dict) -> str:
        if percept.get("food_here"):
            return "Stay"
        if percept.get("wall_ahead"):
            return "Right"
        return "Up"


class ModelBasedAgent:
    """A reflex agent with an internal model of explored cells and failed moves."""

    _TURN_RIGHT = {"Up": "Right", "Right": "Down", "Down": "Left", "Left": "Up"}
    _TURN_LEFT = {value: key for key, value in _TURN_RIGHT.items()}
    _OPPOSITE = {"Up": "Down", "Down": "Up", "Left": "Right", "Right": "Left"}
    _MOVE = {"Up": (0, 1), "Down": (0, -1), "Left": (-1, 0), "Right": (1, 0)}

    def __init__(self):
        # Internal state (the agent's model of what it has experienced).
        self.visited_cells = set()
        self.failed_moves = {}          # cell -> directions that did not move the agent
        self.last_action = None
        self.last_position = None
        self.last_percept = None
        self.percept_counts = {}        # fallback when a position is not supplied

    def _remember(self, percept: dict, position):
        """Transition/sensor model: update memory before choosing a new action."""
        if position is not None:
            self.visited_cells.add(position)
            # If the position did not change after a movement action, that action hit a
            # wall or boundary.  Do not choose that direction from this cell again.
            if self.last_position == position and self.last_action in self._MOVE:
                self.failed_moves.setdefault(position, set()).add(self.last_action)

            facing = percept.get("facing")
            if percept.get("wall_ahead") and facing in self._MOVE:
                self.failed_moves.setdefault(position, set()).add(facing)

    def _next_cell(self, position, action):
        dx, dy = self._MOVE[action]
        return position[0] + dx, position[1] + dy

    def _choose_with_map(self, percept: dict, position: tuple) -> str:
        facing = percept.get("facing", self.last_action or "Up")
        if facing not in self._MOVE:
            facing = "Up"

        # At a wall, prefer a turn. Otherwise prefer continuing straight.  In both
        # cases, an unvisited neighbouring cell is preferred over a known cell.
        if percept.get("wall_ahead"):
            choices = [self._TURN_RIGHT[facing], self._TURN_LEFT[facing], self._OPPOSITE[facing]]
        else:
            choices = [facing, self._TURN_RIGHT[facing], self._TURN_LEFT[facing], self._OPPOSITE[facing]]

        blocked = self.failed_moves.get(position, set())
        available = [action for action in choices if action not in blocked]
        if not available:
            # All directions have been tried; backtrack rather than repeatedly
            # attempting the same wall.
            available = [self._OPPOSITE[facing]]

        unvisited = [action for action in available if self._next_cell(position, action) not in self.visited_cells]
        return (unvisited or available)[0]

    def _choose_without_position(self, percept: dict) -> str:
        """Graceful fallback for the small two-field practical percept."""
        key = (bool(percept.get("wall_ahead")), bool(percept.get("food_here")))
        count = self.percept_counts.get(key, 0)
        self.percept_counts[key] = count + 1
        # Repeated wall percepts represent a failed route, so rotate the turn.
        return ["Right", "Left", "Down", "Up"][count % 4] if key[0] else "Up"

    def sense_and_act(self, percept: dict) -> str:
        position_value = percept.get("agent_pos")
        position = tuple(position_value) if position_value is not None else None
        self._remember(percept, position)

        if percept.get("food_here") or percept.get("smells_food"):
            action = "Stay"
        elif position is None:
            action = self._choose_without_position(percept)
        else:
            action = self._choose_with_map(percept, position)

        self.last_percept = dict(percept)
        self.last_position = position
        self.last_action = action
        return action
