# test.py

import numpy as np
import torch
from config import config
from ENV import MultiTruckProblem, ACTION_MAPPING
from QMIX import QMIX

def test():
    num_agents = 4
    state_dim = num_agents * 3  # 每个智能体有2个位置坐标和1个载荷状态
    action_dim = len(ACTION_MAPPING)  # 动作空间大小
    num_actions = action_dim

    env = MultiTruckProblem(num_agents, config)
    qmix = QMIX(num_agents, state_dim, action_dim, num_actions)

    # 加载预训练模型权重
    qmix.q_network.load_state_dict(torch.load('qmix_gmm_model.pth', map_location=torch.device('cpu')))

    num_episodes = 10
    max_steps = 200

    for episode in range(num_episodes):
        observations = env.reset()
        episode_reward = 0

        for step in range(max_steps):
            # 在测试中，不需要epsilon贪心，直接选择最大Q值的动作
            actions = qmix.select_actions(observations, epsilon=0.0)

            next_observations, rewards, dones = env.step(actions)
            episode_reward += np.sum(rewards)

            observations = next_observations

            if all(dones):
                break

        print(f"Test Episode {episode + 1}, Total Reward: {episode_reward}")

if __name__ == "__main__":
    test()
