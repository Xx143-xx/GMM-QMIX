import numpy as np

# --------------------------- Terrain --------------------------
TERRAIN_TYPES = {
    "normal": {"speed_factor": 1.0, "fuel_factor": 1.0},
    "mud":    {"speed_factor": 0.5, "fuel_factor": 1.5},
    "hill":   {"speed_factor": 0.7, "fuel_factor": 1.2},
    "road":   {"speed_factor": 1.2, "fuel_factor": 0.8},
}

# --------------------------- Nodes ----------------------------
class Loading:
    def __init__(self, idx: int, position):
        self.id = idx
        self.position = np.array(position, dtype=int)
        self.queue: list[int] = []

    # Simplified queue check – the env itself already confirms proximity
    def add_to_queue(self, truck_id: int):
        if truck_id not in self.queue:
            self.queue.append(truck_id)

    def remove_from_queue(self):
        return self.queue.pop(0) if self.queue else None


class Unloading:
    def __init__(self, idx: int, position):
        self.id = idx
        self.position = np.array(position, dtype=int)
        self.queue: list[int] = []

    def add_to_queue(self, truck_id: int):
        if truck_id not in self.queue:
            self.queue.append(truck_id)

    def remove_from_queue(self):
        return self.queue.pop(0) if self.queue else None


# --------------------------- Trucks ---------------------------
class TruckState:
    def __init__(self, idx: int, position, load: int):
        self.id = idx
        self.position = np.array(position, dtype=int)  # always integer grid
        self.load: int = load
        self.fuel: float = 100.0
        self.is_loading: bool = True  # True → heading / waiting to load
        self.done: bool = False
        # speeds can be tuned later
        self.speed_loaded: float = 0.8
        self.speed_empty: float  = 1.2


# --------------------------- Actions --------------------------
ACTION_MAPPING = {
    0: np.array([0, 1]),   # up
    1: np.array([0, -1]),  # down
    2: np.array([-1, 0]),  # left
    3: np.array([1, 0]),   # right
}


# -------------------------- Environment -----------------------
class MultiTruckProblem:
    def __init__(self, num_agents: int, config: dict, max_steps: int | None = None):
        self.num_agents = num_agents
        self.config = config
        self.max_steps = max_steps or 1000
        self.current_step = 0

        # Map & terrain
        map_cfg = self.config["map_config"]
        self.map_size = map_cfg["map_size"]
        self.map = np.zeros(self.map_size, dtype=int)       #  ‑1 will denote obstacle
        self.terrain_map = np.full(self.map_size, "normal", dtype=object)

        # terrain patches
        for patch in self.config.get("terrain", []):
            x, y = patch["position"]
            self.terrain_map[x, y] = patch["type"]

        # obstacles
        for (x, y) in self.config.get("obstacles", []):
            self.map[x, y] = -1

        # nodes
        self.loadings  = [Loading(i, pos)  for i, pos in enumerate(self.config["loadings"])]
        self.unloadings = [Unloading(i, pos) for i, pos in enumerate(self.config["unloadings"])]

        # sensing range
        self.sensing_range = self.config.get("sensing_range", 3)

        # trucks
        self.start_positions = [np.array(p, dtype=int) for p in self.config["start_positions"]]
        self.trucks_states: list[TruckState] = []
        self.reset()

    # -------------------- Helper functions -------------------
    @staticmethod
    def _close(pos_a, pos_b, tol: float = 2.5) -> bool:
        return np.linalg.norm(pos_a - pos_b) <= tol

    # -------------------- Gym‑like API ------------------------
    def reset(self):
        self.current_step = 0
        self.trucks_states = [TruckState(i, p, 0) for i, p in enumerate(self.start_positions)]
        for l in self.loadings:  l.queue.clear()
        for u in self.unloadings: u.queue.clear()
        return self.get_observations()

    def get_observations(self):
        obs = []
        for t in self.trucks_states:
            local = self.get_local_view(t)
            obs.append({
                **local,
                "position": t.position.copy(),
                "load":     t.load,
                "fuel":     t.fuel,
                "is_loading": t.is_loading,
                "distance_to_loading":  self._distance_to_nearest_node(t.position, self.loadings),
                "distance_to_unloading":self._distance_to_nearest_node(t.position, self.unloadings),
                "queue_position": self._queue_position(t.id)
            })
        return obs

    # -------------------- Core step --------------------------
    def step(self, actions):
        rewards = np.zeros(self.num_agents, dtype=float)
        dones   = np.zeros(self.num_agents, dtype=bool)
        success_count = 0

        for i, act in enumerate(actions):
            truck = self.trucks_states[i]
            if truck.fuel <= 0:
                truck.done = True
                dones[i] = True

            # ---------- move ----------
            new_pos = truck.position + ACTION_MAPPING[int(act)]
            new_pos = np.clip(new_pos, [0, 0], np.array(self.map_size) - 1)
            if self.map[tuple(new_pos)] != -1:  # obstacle check
                truck.position = new_pos.astype(int)

            # ---------- node detection ----------
            at_loading  = next((l for l in self.loadings  if self._close(truck.position, l.position)), None)
            at_unloading = next((u for u in self.unloadings if self._close(truck.position, u.position)), None)

            # ---------- reward ----------
            rewards[i] = self._calculate_reward(truck, at_loading, at_unloading)

            # ---------- load / unload ----------
            if at_loading and truck.is_loading:
                at_loading.add_to_queue(truck.id)
            if at_loading.queue[0] == truck.id:
                if not hasattr(truck, "loading_timer"):
                    truck.loading_timer = self.config["loading_config"]["loading_time"]
                truck.loading_timer -= 1
            if truck.loading_timer <= 0:
               truck.load += 1
               truck.is_loading = False
               at_loading.remove_from_queue()
               del truck.loading_timer
               success_count += 1

            elif at_unloading and not truck.is_loading:
                if (not at_unloading.queue) or (at_unloading.queue[0] == truck.id):
                    truck.load -= 1
                    truck.is_loading = True
                    at_unloading.remove_from_queue()
                    success_count += 1
                else:
                    at_unloading.add_to_queue(truck.id)

            # ---------- completion / fuel ----------
            if truck.fuel <= 0 or truck.load == 0 and truck.is_loading is True:
                truck.done = True
                dones[i] = True

        self.current_step += 1
        if self.current_step >= self.max_steps:
            dones[:] = True

        return self.get_observations(), rewards, dones, success_count

    # -------------------- Reward helper ----------------------
    def _calculate_reward(self, truck: TruckState, at_loading, at_unloading):
        # distance‑based shaping
        if truck.is_loading:
            dist = self._distance_to_nearest_node(truck.position, self.loadings)
        else:
            dist = self._distance_to_nearest_node(truck.position, self.unloadings)
        reward = -0.2 * dist  # shaped penalty

        # main events
        if at_loading and truck.is_loading and truck.load < 10:
            reward += 10
        if at_unloading and not truck.is_loading and truck.load > 0:
            reward += 5

        # queue penalty
        qp = self._queue_position(truck.id)
        if qp > 0:
            reward -= 1.0 * qp

        return reward

    # -------------------- Utilities --------------------------
    def get_local_view(self, truck_state: TruckState):
        x, y = truck_state.position
        r = self.sensing_range
        view_size = 2 * r + 1
        local_map = np.zeros((view_size, view_size), dtype=int)
        local_terr = np.full((view_size, view_size), "normal", dtype=object)

        xs, xe = max(0, x - r), min(self.map_size[0], x + r + 1)
        ys, ye = max(0, y - r), min(self.map_size[1], y + r + 1)

        lx, ly = r - (x - xs), r - (y - ys)
        local_map[lx:lx + (xe - xs), ly:ly + (ye - ys)] = self.map[xs:xe, ys:ye]
        local_terr[lx:lx + (xe - xs), ly:ly + (ye - ys)] = self.terrain_map[xs:xe, ys:ye]

        return {"local_map": local_map, "local_terrain": local_terr}

    def _distance_to_nearest_node(self, pos, nodes):
        return min(np.linalg.norm(pos - n.position) for n in nodes)

    def _queue_position(self, truck_id):
        for l in self.loadings:
            if truck_id in l.queue:
                return l.queue.index(truck_id)
        for u in self.unloadings:
            if truck_id in u.queue:
                return u.queue.index(truck_id)
        return -1
