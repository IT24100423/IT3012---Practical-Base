"""Agents used by the grid-hunt simulations."""

import random
from collections import deque
import heapq
import math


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

    _TURN_RIGHT = {
        "Up": "Right",
        "Right": "Down",
        "Down": "Left",
        "Left": "Up"
    }

    _TURN_LEFT = {
        value: key for key, value in _TURN_RIGHT.items()
    }

    _OPPOSITE = {
        "Up": "Down",
        "Down": "Up",
        "Left": "Right",
        "Right": "Left"
    }

    _MOVE = {
        "Up": (0, 1),
        "Down": (0, -1),
        "Left": (-1, 0),
        "Right": (1, 0)
    }

    def __init__(self):
        # Internal state (the agent's model of what it has experienced).
        self.visited_cells = set()
        self.failed_moves = {}
        self.last_action = None
        self.last_position = None
        self.last_percept = None
        self.percept_counts = {}

    def _remember(self, percept: dict, position):
        """Transition/sensor model: update memory before choosing a new action."""

        if position is not None:
            self.visited_cells.add(position)

            # If the position did not change after a movement action,
            # that action hit a wall or boundary.
            if (
                self.last_position == position
                and self.last_action in self._MOVE
            ):
                self.failed_moves.setdefault(
                    position,
                    set()
                ).add(self.last_action)

            facing = percept.get("facing")

            if (
                percept.get("wall_ahead")
                and facing in self._MOVE
            ):
                self.failed_moves.setdefault(
                    position,
                    set()
                ).add(facing)

    def _next_cell(self, position, action):
        dx, dy = self._MOVE[action]

        return (
            position[0] + dx,
            position[1] + dy
        )

    def _choose_with_map(self, percept: dict, position: tuple) -> str:

        facing = percept.get(
            "facing",
            self.last_action or "Up"
        )

        if facing not in self._MOVE:
            facing = "Up"

        # At a wall, prefer a turn.
        # Otherwise prefer continuing straight.
        if percept.get("wall_ahead"):
            choices = [
                self._TURN_RIGHT[facing],
                self._TURN_LEFT[facing],
                self._OPPOSITE[facing]
            ]
        else:
            choices = [
                facing,
                self._TURN_RIGHT[facing],
                self._TURN_LEFT[facing],
                self._OPPOSITE[facing]
            ]

        blocked = self.failed_moves.get(
            position,
            set()
        )

        available = [
            action
            for action in choices
            if action not in blocked
        ]

        if not available:
            available = [
                self._OPPOSITE[facing]
            ]

        unvisited = [
            action
            for action in available
            if self._next_cell(
                position,
                action
            ) not in self.visited_cells
        ]

        return (unvisited or available)[0]

    def _choose_without_position(self, percept: dict) -> str:
        """Graceful fallback for the small two-field practical percept."""

        key = (
            bool(percept.get("wall_ahead")),
            bool(percept.get("food_here"))
        )

        count = self.percept_counts.get(
            key,
            0
        )

        self.percept_counts[key] = count + 1

        # Repeated wall percepts represent a failed route,
        # so rotate the turn.
        return (
            ["Right", "Left", "Down", "Up"][count % 4]
            if key[0]
            else "Up"
        )

    def sense_and_act(self, percept: dict) -> str:

        position_value = percept.get(
            "agent_pos"
        )

        position = (
            tuple(position_value)
            if position_value is not None
            else None
        )

        self._remember(
            percept,
            position
        )

        if (
            percept.get("food_here")
            or percept.get("smells_food")
        ):
            action = "Stay"

        elif position is None:
            action = self._choose_without_position(
                percept
            )

        else:
            action = self._choose_with_map(
                percept,
                position
            )

        self.last_percept = dict(percept)
        self.last_position = position
        self.last_action = action

        return action


class SearchAgent:
    """Goal-based agent using BFS, DFS, UCS, or A*."""

    _MOVE = {
        "Up": (0, 1),
        "Down": (0, -1),
        "Left": (-1, 0),
        "Right": (1, 0)
    }

    def __init__(self):
        self.plan = []
        self.active_algo = "DFS"

    # =========================================================
    # NEIGHBOR GENERATION
    # =========================================================

    def _get_neighbors(self, state, grid_size, walls):

        x, y = state

        width, height = grid_size

        neighbors = []

        for action, (dx, dy) in self._MOVE.items():

            new_x = x + dx
            new_y = y + dy

            new_state = (
                new_x,
                new_y
            )

            # Check grid boundaries
            if not (
                0 <= new_x < width
                and
                0 <= new_y < height
            ):
                continue

            # Check walls
            if new_state in walls:
                continue

            neighbors.append(
                (
                    new_state,
                    action
                )
            )

        return neighbors

    # =========================================================
    # PATH RECONSTRUCTION
    # =========================================================

    def _reconstruct_path(
        self,
        parent,
        action_taken,
        goal
    ):

        actions = []

        current = goal

        while parent[current] is not None:

            actions.append(
                action_taken[current]
            )

            current = parent[current]

        actions.reverse()

        return actions

    # =========================================================
    # BFS
    # =========================================================

    def bfs_search(
        self,
        start,
        goals,
        grid_size,
        walls
    ):

        queue = deque([start])

        reached = {start}

        parent = {
            start: None
        }

        action_taken = {}

        while queue:

            current = queue.popleft()

            if current in goals:

                return self._reconstruct_path(
                    parent,
                    action_taken,
                    current
                )

            for next_state, action in self._get_neighbors(
                current,
                grid_size,
                walls
            ):

                if next_state not in reached:

                    reached.add(
                        next_state
                    )

                    parent[next_state] = current

                    action_taken[next_state] = action

                    queue.append(
                        next_state
                    )

        return []

    # =========================================================
    # DFS
    # =========================================================

    def dfs_search(
        self,
        start,
        goals,
        grid_size,
        walls
    ):

        stack = [start]

        reached = {start}

        parent = {
            start: None
        }

        action_taken = {}

        while stack:

            current = stack.pop()

            if current in goals:

                return self._reconstruct_path(
                    parent,
                    action_taken,
                    current
                )

            neighbors = self._get_neighbors(
                current,
                grid_size,
                walls
            )

            for next_state, action in reversed(
                neighbors
            ):

                if next_state not in reached:

                    reached.add(
                        next_state
                    )

                    parent[next_state] = current

                    action_taken[next_state] = action

                    stack.append(
                        next_state
                    )

        return []

    # =========================================================
    # UCS
    # =========================================================

    def ucs_search(
        self,
        start,
        goals,
        grid_size,
        walls
    ):

        frontier = []

        counter = 0

        heapq.heappush(
            frontier,
            (
                0,
                counter,
                start
            )
        )

        reached = {start}

        parent = {
            start: None
        }

        action_taken = {}

        while frontier:

            cost, _, current = heapq.heappop(
                frontier
            )

            if current in goals:

                return self._reconstruct_path(
                    parent,
                    action_taken,
                    current
                )

            for next_state, action in self._get_neighbors(
                current,
                grid_size,
                walls
            ):

                if next_state not in reached:

                    reached.add(
                        next_state
                    )

                    parent[next_state] = current

                    action_taken[next_state] = action

                    counter += 1

                    new_cost = cost + 1

                    heapq.heappush(
                        frontier,
                        (
                            new_cost,
                            counter,
                            next_state
                        )
                    )

        return []

    # =========================================================
    # FIND CLOSEST FOOD
    # =========================================================

    def _find_closest_food(
        self,
        start,
        food_positions
    ):

        if not food_positions:
            return None

        return min(
            food_positions,
            key=lambda food:
                abs(food[0] - start[0])
                +
                abs(food[1] - start[1])
        )

    # =========================================================
    # STEP 1.1 - MANHATTAN DISTANCE
    # =========================================================

    def manhattan_distance(
        self,
        pos,
        goal
    ):

        x1, y1 = pos

        x2, y2 = goal

        return (
            abs(x1 - x2)
            +
            abs(y1 - y2)
        )

    # =========================================================
    # STEP 1.1 - EUCLIDEAN DISTANCE
    # =========================================================

    def euclidean_distance(
        self,
        pos,
        goal
    ):

        x1, y1 = pos

        x2, y2 = goal

        return math.sqrt(
            (x1 - x2) ** 2
            +
            (y1 - y2) ** 2
        )

    # =========================================================
    # STEP 1.2 - A* SEARCH
    # =========================================================

    def astar_search(
        self,
        start_pos,
        goal_pos,
        walls,
        grid_size,
        heuristic_type="manhattan"
    ):

        # -----------------------------------------------------
        # 1. Create priority queue
        # -----------------------------------------------------

        priority_queue = []

        # -----------------------------------------------------
        # 2. Create reached states set
        # -----------------------------------------------------

        reached_states = set()

        # -----------------------------------------------------
        # 3. Select heuristic
        # -----------------------------------------------------

        if heuristic_type == "manhattan":

            heuristic = self.manhattan_distance

        elif heuristic_type == "euclidean":

            heuristic = self.euclidean_distance

        else:

            raise ValueError(
                "heuristic_type must be "
                "'manhattan' or 'euclidean'"
            )

        # -----------------------------------------------------
        # 4. Calculate starting node costs
        # -----------------------------------------------------

        g_cost = 0

        h_cost = heuristic(
            start_pos,
            goal_pos
        )

        f_cost = g_cost + h_cost

        # -----------------------------------------------------
        # 5. Add starting node to priority queue
        #
        # Required format:
        # (f_cost, g_cost, current_pos, path_taken)
        # -----------------------------------------------------

        heapq.heappush(
            priority_queue,
            (
                f_cost,
                g_cost,
                start_pos,
                [start_pos]
            )
        )

        # -----------------------------------------------------
        # 6. Main A* loop
        # -----------------------------------------------------

        while priority_queue:

            (
                f_cost,
                g_cost,
                current_pos,
                path_taken
            ) = heapq.heappop(
                priority_queue
            )

            # -------------------------------------------------
            # Check whether goal has been reached
            # -------------------------------------------------

            if current_pos == goal_pos:

                return self._positions_to_actions(
                    path_taken
                )

            # -------------------------------------------------
            # Skip states already expanded
            # -------------------------------------------------

            if current_pos in reached_states:

                continue

            # Add current state to reached states
            reached_states.add(
                current_pos
            )

            # -------------------------------------------------
            # Expand four neighboring cells
            # -------------------------------------------------

            for neighbor, action in self._get_neighbors(
                current_pos,
                grid_size,
                walls
            ):

                # Skip already reached states
                if neighbor in reached_states:
                    continue

                # -------------------------------------------------
                # Calculate g(n)
                # -------------------------------------------------

                g_new = g_cost + 1

                # -------------------------------------------------
                # Calculate h(n)
                # -------------------------------------------------

                h_new = heuristic(
                    neighbor,
                    goal_pos
                )

                # -------------------------------------------------
                # Calculate f(n)
                #
                # f(n) = g(n) + h(n)
                # -------------------------------------------------

                f_new = g_new + h_new

                # -------------------------------------------------
                # Create new path
                # -------------------------------------------------

                new_path = path_taken + [
                    neighbor
                ]

                # -------------------------------------------------
                # Add new node to priority queue
                # -------------------------------------------------

                heapq.heappush(
                    priority_queue,
                    (
                        f_new,
                        g_new,
                        neighbor,
                        new_path
                    )
                )

        # -----------------------------------------------------
        # No path found
        # -----------------------------------------------------

        return []

    # =========================================================
    # CONVERT POSITION PATH TO ACTION PATH
    # =========================================================

    def _positions_to_actions(
        self,
        positions
    ):

        if (
            not positions
            or len(positions) < 2
        ):
            return []

        actions = []

        for current, next_pos in zip(
            positions,
            positions[1:]
        ):

            dx = next_pos[0] - current[0]

            dy = next_pos[1] - current[1]

            if dx == 0 and dy == 1:

                actions.append("Up")

            elif dx == 0 and dy == -1:

                actions.append("Down")

            elif dx == -1 and dy == 0:

                actions.append("Left")

            elif dx == 1 and dy == 0:

                actions.append("Right")

        return actions

    # =========================================================
    # SENSE AND ACT
    # =========================================================

    def sense_and_act(self, percept):

    # Food is already here
        if percept.get("food_here"):
            self.plan = []
            return "Stay"

    # Execute existing plan one action at a time
        if self.plan:
            return self.plan.pop(0)

    # Get agent position
        position_value = percept.get("agent_pos")

        if position_value is None:
           return "Stay"

        start = tuple(position_value)

    # Get grid size
        grid_size = percept.get("grid_size")

    # Get walls
        walls = set(
            tuple(wall)
            for wall in percept.get("walls", [])
        )

    # Get remaining food
    # Use all_food because this is what your existing
    # visual-grid percept appears to provide.
        all_food = set(
            tuple(food)
            for food in percept.get("all_food", [])
        )

        if grid_size is None or not all_food:
            return "Stay"

    # Find closest food
        closest_food = self._find_closest_food(
            start,
            all_food
        )

        if closest_food is None:
            return "Stay"

    # =========================================================
    # SELECT SEARCH ALGORITHM
    # =========================================================

        if self.active_algo == "BFS":

            self.plan = self.bfs_search(
                start,
                {closest_food},
                grid_size,
                walls
        )

        elif self.active_algo == "DFS":

            self.plan = self.dfs_search(
                start,
                {closest_food},
                grid_size,
                walls
        )

        elif self.active_algo == "UCS":

            self.plan = self.ucs_search(
            start,
            {closest_food},
            grid_size,
            walls
        )

        elif self.active_algo == "AStar":

            self.plan = self.astar_search(
            start_pos=start,
            goal_pos=closest_food,
            walls=walls,
            grid_size=grid_size,
            heuristic_type="manhattan"
        )

        else:

            raise ValueError(
            "active_algo must be BFS, DFS, UCS, or AStar"
        )

    # =========================================================
    # TAKE FIRST ACTION
    # =========================================================

        if self.plan:
            return self.plan.pop(0)

        return "Stay"
# =============================================================
# STEP 1.1 TESTING
# =============================================================

agent = SearchAgent()

start = (0, 0)

goal = (3, 4)

print(
    "Manhattan:",
    agent.manhattan_distance(
        start,
        goal
    )
)

print(
    "Euclidean:",
    agent.euclidean_distance(
        start,
        goal
    )
)