import numpy as np
import torch
import matplotlib.pyplot as plt
from ENV import MultiTruckProblem
from QMIX import QMIX
from config import config
from comparison_algorithms import AuctionBasedScheduling, AdaptiveLookAheadRouting


def plot_comparison_results(results, save_path='comparison_results'):
    """绘制对比实验结果"""
    metrics = ['rewards', 'wait_times', 'completions']
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for i, metric in enumerate(metrics):
        ax = axes[i]
        for alg_name, alg_results in results.items():
            data = alg_results[metric]
            # 计算移动平均
            window_size = 10
            smoothed_data = np.convolve(data, np.ones(window_size) / window_size, mode='valid')
            ax.plot(smoothed_data, label=alg_name)

        ax.set_xlabel('Episode')
        ax.set_ylabel(metric.replace('_', ' ').title())
        ax.legend()
        ax.grid(True)

    plt.tight_layout()
    plt.savefig(f'{save_path}.png')
    plt.close()


def run_comparison_experiment(num_episodes=100, max_steps=200):
    # 初始化环境
    num_agents = 10  # 与你的配置文件保持一致
    env = MultiTruckProblem(num_agents, config)

    # 计算状态维度
    sensing_range = config.get("sensing_range", 3)
    local_map_size = (2 * sensing_range + 1) ** 2
    per_agent_state_dim = local_map_size * 2 + 2 + 1 + 1 + 1  # 与你的计算保持一致
    state_dim = per_agent_state_dim * num_agents
    action_dim = 4  # 上下左右四个动作

    # 初始化算法
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 创建QMIX实例并设置环境
    qmix = QMIX(num_agents, state_dim, per_agent_state_dim, action_dim, device=device)
    qmix.env = env  # 设置环境属性

    # 加载已训练的模型权重（如果有的话）
    try:
        checkpoint = torch.load('qmix_model.pth', map_location=device)
        qmix.load_state_dict(checkpoint)
        print("Loaded pre-trained QMIX model")
    except:
        print("No pre-trained model found, using untrained QMIX")

    algorithms = {
        'QMIX': qmix,
        'Auction': AuctionBasedScheduling(env, num_agents),
        'Adaptive': AdaptiveLookAheadRouting(env, num_agents)
    }

    # 设置探索率
    epsilon = 0.05  # 测试阶段使用较小的探索率

    # 记录结果
    results = {name: {'rewards': [], 'wait_times': [], 'completions': []}
               for name in algorithms.keys()}

    # 运行实验
    for alg_name, algorithm in algorithms.items():
        print(f"\nEvaluating {alg_name}...")

        for episode in range(num_episodes):
            print(f"\rEpisode {episode + 1}/{num_episodes}", end="")  # 添加进度显示
            observations = env.reset()

            if alg_name == 'QMIX':
                algorithm.init_eval_hidden()

            episode_reward = 0
            total_wait_time = 0
            completed_tasks = 0

            for step in range(max_steps):
                # 显示每个episode的步骤进度
                if (step + 1) % 50 == 0:
                    print(f"\rEpisode {episode + 1}/{num_episodes}, Step {step + 1}/{max_steps}", end="")

                if alg_name == 'QMIX':
                    actions = algorithm.select_actions(observations, epsilon)
                else:
                    actions = algorithm.select_actions(observations)

                next_observations, rewards, dones = env.step(actions)
                episode_reward += sum(rewards)

                # 统计等待时间和完成任务数
                for loading in env.loadings:
                    total_wait_time += len(loading.queue)
                for unloading in env.unloadings:
                    total_wait_time += len(unloading.queue)

                for agent_idx in range(num_agents):
                    if next_observations[agent_idx]['load'] != observations[agent_idx]['load']:
                        completed_tasks += 1

                observations = next_observations
                if all(dones):
                    break

            # 每10个episode打印一次详细信息
            if (episode + 1) % 10 == 0:
                print(f"\nEpisode {episode + 1}/{num_episodes}: "
                      f"Reward = {episode_reward:.2f}, "
                      f"Avg Wait Time = {total_wait_time / max_steps:.2f}, "
                      f"Completions = {completed_tasks}")

            results[alg_name]['rewards'].append(episode_reward)
            results[alg_name]['wait_times'].append(total_wait_time / max_steps)
            results[alg_name]['completions'].append(completed_tasks)

    return results

if __name__ == "__main__":
    # 设置随机种子以确保可重复性
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)

    # 运行实验
    results = run_comparison_experiment(num_episodes=100, max_steps=200)

    # 打印最终统计结果
    print("\nFinal Results Summary:")
    for alg_name, alg_results in results.items():
        print(f"\n{alg_name}:")
        print(f"Average Reward: {np.mean(alg_results['rewards']):.2f} ± {np.std(alg_results['rewards']):.2f}")
        print(f"Average Wait Time: {np.mean(alg_results['wait_times']):.2f} ± {np.std(alg_results['wait_times']):.2f}")
        print(
            f"Average Completions: {np.mean(alg_results['completions']):.2f} ± {np.std(alg_results['completions']):.2f}")