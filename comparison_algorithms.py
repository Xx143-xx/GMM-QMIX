import numpy as np
from collections import defaultdict
import heapq


class AuctionBasedScheduling:
    """基于拍卖机制的调度算法"""

    def __init__(self, env, num_agents):
        self.env = env
        self.num_agents = num_agents
        self.agent_tasks = {}
        self.bid_history = defaultdict(list)
        self.action_mapping = {
            0: np.array([0, 1]),  # 上
            1: np.array([0, -1]),  # 下
            2: np.array([-1, 0]),  # 左
            3: np.array([1, 0])  # 右
        }

    def calculate_bid(self, agent_id, obs, task_pos):
        """计算投标值"""
        position = np.array(obs['position'])
        distance = np.linalg.norm(position - np.array(task_pos))

        # 基础投标值基于距离
        base_bid = 1.0 / (distance + 1e-6)

        # 考虑负载状态
        load_factor = 1.0 if obs['load'] == 0 else 0.5

        # 获取当前位置的地形
        local_terrain = obs['local_terrain']
        center = len(local_terrain) // 2
        terrain_type = local_terrain[center][center]

        # 地形影响因子
        terrain_factor = {
            'normal': 1.0,
            'mud': 0.6,
            'hill': 0.8,
            'road': 1.2
        }.get(terrain_type, 1.0)

        # 考虑燃料状态
        fuel_factor = obs['fuel'] / 100.0

        # 综合计算投标值
        return base_bid * load_factor * terrain_factor * fuel_factor

    def get_queue_length(self, task_pos, is_loading):
        """获取装卸点队列长度"""
        if is_loading:
            for loading in self.env.loadings:
                if np.array_equal(loading.position, task_pos):
                    return len(loading.queue)
        else:
            for unloading in self.env.unloadings:
                if np.array_equal(unloading.position, task_pos):
                    return len(unloading.queue)
        return 0

    def select_actions(self, observations):
        """选择动作"""
        actions = []

        for i in range(self.num_agents):
            obs = observations[i]
            current_pos = np.array(obs['position'])

            # 根据装载状态确定目标点
            is_loading = obs['is_loading']
            potential_tasks = []
            if is_loading:  # 需要装货
                potential_tasks = [(np.array(pos), True) for pos in self.env.config['loadings']]
            else:  # 需要卸货
                potential_tasks = [(np.array(pos), False) for pos in self.env.config['unloadings']]

            # 计算每个任务的投标
            best_bid = -float('inf')
            best_task = None

            for task_pos, is_load in potential_tasks:
                # 基础投标值
                bid_value = self.calculate_bid(i, obs, task_pos)

                # 考虑队列长度
                queue_length = self.get_queue_length(task_pos, is_load)
                queue_factor = 1.0 / (queue_length + 1)

                # 最终投标值
                final_bid = bid_value * queue_factor

                if final_bid > best_bid:
                    best_bid = final_bid
                    best_task = task_pos

            # 根据最佳任务确定动作
            if best_task is not None:
                # 计算方向向量
                direction = best_task - current_pos

                # 选择主要移动方向
                if abs(direction[0]) > abs(direction[1]):
                    action = 2 if direction[0] < 0 else 3  # 左或右
                else:
                    action = 1 if direction[1] < 0 else 0  # 下或上
            else:
                action = np.random.randint(4)

            actions.append(action)

        return np.array(actions)


class AdaptiveLookAheadRouting:
    """优化后的自适应前瞻路由算法"""

    def __init__(self, env, num_agents, look_ahead_steps=3):
        self.env = env
        self.num_agents = num_agents
        self.look_ahead_steps = look_ahead_steps
        self.traffic_density = defaultdict(float)
        self.decay_factor = 0.95
        self.path_cache = {}  # 添加路径缓存
        self.cache_timeout = 5  # 缓存有效期（步数）
        self.current_step = 0

        # 预计算所有可能的动作
        self.action_mapping = {
            0: np.array([0, 1]),  # 上
            1: np.array([0, -1]),  # 下
            2: np.array([-1, 0]),  # 左
            3: np.array([1, 0])  # 右
        }

        # 初始化路径缓存
        self.path_cache = {}
        self.cache_time = {}

    def get_cached_path(self, start, goal):
        """从缓存中获取路径"""
        key = (tuple(start), tuple(goal))
        if key in self.path_cache:
            if self.current_step - self.cache_time[key] < self.cache_timeout:
                return self.path_cache[key]
        return None

    def cache_path(self, start, goal, path):
        """缓存路径"""
        key = (tuple(start), tuple(goal))
        self.path_cache[key] = path
        self.cache_time[key] = self.current_step

    def get_path(self, start_pos, target_pos):
        """优化后的A*路径查找"""
        # 检查缓存
        cached_path = self.get_cached_path(start_pos, target_pos)
        if cached_path is not None:
            return cached_path

        # 如果起点和终点相同，直接返回
        if np.array_equal(start_pos, target_pos):
            return [tuple(start_pos)]

        # 创建闭集来跟踪已经评估过的节点
        closed_set = set()

        start = tuple(map(int, start_pos))
        goal = tuple(map(int, target_pos))

        # 使用优先队列进行搜索
        frontier = []
        heapq.heappush(frontier, (0, start))

        # 记录来源节点和成本
        came_from = {start: None}
        cost_so_far = {start: 0}

        # 设置搜索限制
        max_iterations = 1000
        current_iterations = 0

        while frontier and current_iterations < max_iterations:
            current_iterations += 1

            # 获取当前代价最小的节点
            current = heapq.heappop(frontier)[1]

            if current == goal:
                break

            # 如果节点已经在闭集中，跳过
            if current in closed_set:
                continue

            # 将当前节点添加到闭集
            closed_set.add(current)

            # 检查四个方向的相邻节点
            for action in self.action_mapping.values():
                next_pos = tuple(map(int, np.array(current) + action))

                # 检查是否在地图范围内且不是障碍物
                if (0 <= next_pos[0] < self.env.map_size[0] and
                        0 <= next_pos[1] < self.env.map_size[1] and
                        self.env.map[next_pos[0]][next_pos[1]] != -1):

                    # 计算新的代价
                    new_cost = cost_so_far[current] + 1

                    # 如果是更好的路径或者是新节点
                    if next_pos not in cost_so_far or new_cost < cost_so_far[next_pos]:
                        cost_so_far[next_pos] = new_cost
                        # 使用曼哈顿距离作为启发式
                        priority = new_cost + abs(goal[0] - next_pos[0]) + abs(goal[1] - next_pos[1])
                        heapq.heappush(frontier, (priority, next_pos))
                        came_from[next_pos] = current

        # 重建路径
        path = []
        current = goal
        while current is not None and current in came_from:
            path.append(current)
            current = came_from[current]
        path.reverse()

        # 缓存计算出的路径
        if path:
            self.cache_path(start_pos, target_pos, path)

        return path if path else [tuple(start_pos)]

    def select_actions(self, observations):
        """选择动作"""
        self.current_step += 1
        actions = []

        for i in range(self.num_agents):
            obs = observations[i]
            current_pos = np.array(obs['position'])

            # 确定可能的目标点
            if obs['is_loading']:  # 需要装货
                potential_targets = [np.array(pos) for pos in self.env.config['loadings']]
            else:  # 需要卸货
                potential_targets = [np.array(pos) for pos in self.env.config['unloadings']]

            # 找到最近的目标点
            min_dist = float('inf')
            nearest_target = None

            for target_pos in potential_targets:
                dist = np.linalg.norm(current_pos - target_pos)
                if dist < min_dist:
                    min_dist = dist
                    nearest_target = target_pos

            # 获取到最近目标的路径
            if nearest_target is not None:
                path = self.get_path(current_pos, nearest_target)
                if len(path) > 1:
                    next_pos = np.array(path[1])
                    direction = next_pos - current_pos

                    # 转换为离散动作
                    if direction[0] > 0:
                        action = 3  # 右
                    elif direction[0] < 0:
                        action = 2  # 左
                    elif direction[1] > 0:
                        action = 0  # 上
                    else:
                        action = 1  # 下
                else:
                    action = np.random.randint(4)
            else:
                action = np.random.randint(4)

            actions.append(action)

        return np.array(actions)


def create_agent(algorithm_name, env, num_agents):
    """创建算法实例的工厂函数"""
    if algorithm_name.lower() == 'auction':
        return AuctionBasedScheduling(env, num_agents)
    elif algorithm_name.lower() == 'adaptive':
        return AdaptiveLookAheadRouting(env, num_agents)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm_name}")