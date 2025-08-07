import numpy as np
import copy
from collections import defaultdict
import psutil
import time
import json
import torch
from config import config
from ENV import MultiTruckProblem
from QMIX import QMIX, GMMStateProcessor


class MultiRunTester:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def create_dynamic_config(self, num_agents):
        """为指定数量的车辆创建动态配置"""
        dynamic_config = copy.deepcopy(config)

        # 生成网格形式的起始位置
        grid_size = int(np.ceil(np.sqrt(num_agents)))
        start_positions = []
        for i in range(grid_size):
            for j in range(grid_size):
                if len(start_positions) < num_agents:
                    start_positions.append((i * 2, j * 2))

        # 根据车队规模调整装卸点数量
        num_points = max(2, num_agents // 5)
        loadings = [(i * 10, i * 10) for i in range(num_points)]
        unloadings = [(i * 10 + 30, i * 10 + 30) for i in range(num_points)]

        dynamic_config["start_positions"] = start_positions
        dynamic_config["loadings"] = loadings
        dynamic_config["unloadings"] = unloadings

        return dynamic_config

    def run_single_test(self, num_agents):
        """运行单次测试"""
        try:
            current_config = self.create_dynamic_config(num_agents)
            env = MultiTruckProblem(num_agents, current_config)

            sensing_range = current_config.get("sensing_range", 3)
            local_map_size = (2 * sensing_range + 1) ** 2
            per_agent_state_dim = local_map_size * 2 + 2 + 1 + 1 + 1
            state_dim = per_agent_state_dim * num_agents
            action_dim = 4

            qmix = QMIX(num_agents, state_dim, per_agent_state_dim, action_dim, device=self.device)
            qmix.env = env

            initial_memory = psutil.Process().memory_info().rss / 1024 / 1024
            observations = env.reset()

            # GMM训练
            start_time = time.time()
            n_samples = min(1000, num_agents * 100)
            batch_size = min(100, num_agents)

            for _ in range(n_samples // batch_size):
                batch_obs = [qmix.preprocess_observation(obs) for obs in observations[:batch_size]]
                for sample in batch_obs:
                    qmix.state_encoder.gmm_processor.collect_states(
                        torch.tensor(sample).float()
                    )

            qmix.state_encoder.gmm_processor.fit_gmm()
            training_time = time.time() - start_time

            # 推理测试
            inference_times = []
            cpu_usages = []
            qmix.init_eval_hidden()

            test_iterations = 100
            for _ in range(test_iterations):
                cpu = psutil.cpu_percent()
                cpu_usages.append(cpu)

                start = time.time()
                with torch.no_grad():
                    actions = qmix.select_actions(observations, epsilon=0.0)
                inference_times.append((time.time() - start) * 1000)

            final_memory = psutil.Process().memory_info().rss / 1024 / 1024

            return {
                'fleet_size': num_agents,
                'training_time': training_time,
                'mean_inference_time': np.mean(inference_times),
                '95th_latency': np.percentile(inference_times, 95),
                'avg_cpu_usage': np.mean(cpu_usages),
                'memory_overhead': final_memory - initial_memory,
                'num_loading_points': len(current_config["loadings"]),
                'success': True
            }

        except Exception as e:
            print(f"Error in test: {str(e)}")
            return {
                'fleet_size': num_agents,
                'error': str(e),
                'success': False
            }

    def test_multiple_sizes(self, fleet_sizes=[5, 10, 15, 20, 25, 30], num_runs=10):
        """对每个车队规模进行多次测试"""
        all_results = defaultdict(list)

        for size in fleet_sizes:
            print(f"\nTesting fleet size: {size}")
            for run in range(num_runs):
                print(f"Run {run + 1}/{num_runs}")
                result = self.run_single_test(size)

                if result['success']:
                    print(f"Training time: {result['training_time']:.3f}s")
                    print(f"Mean inference time: {result['mean_inference_time']:.2f}ms")
                    all_results[size].append(result)
                else:
                    print(f"Test failed: {result.get('error', 'Unknown error')}")

        return all_results

    def calculate_statistics(self, results):
        """计算统计指标"""
        stats = {}
        for size, runs in results.items():
            if not runs:
                continue

            size_stats = {
                'fleet_size': size,
                'sample_size': len(runs),
                'training_time': {
                    'mean': np.mean([r['training_time'] for r in runs]),
                    'std': np.std([r['training_time'] for r in runs]),
                    'min': np.min([r['training_time'] for r in runs]),
                    'max': np.max([r['training_time'] for r in runs])
                },
                'inference_time': {
                    'mean': np.mean([r['mean_inference_time'] for r in runs]),
                    'std': np.std([r['mean_inference_time'] for r in runs]),
                    'min': np.min([r['mean_inference_time'] for r in runs]),
                    'max': np.max([r['mean_inference_time'] for r in runs])
                },
                'latency_95': {
                    'mean': np.mean([r['95th_latency'] for r in runs]),
                    'std': np.std([r['95th_latency'] for r in runs])
                },
                'cpu_usage': {
                    'mean': np.mean([r['avg_cpu_usage'] for r in runs]),
                    'std': np.std([r['avg_cpu_usage'] for r in runs])
                },
                'memory_overhead': {
                    'mean': np.mean([r['memory_overhead'] for r in runs]),
                    'std': np.std([r['memory_overhead'] for r in runs])
                }
            }
            stats[size] = size_stats

        return stats


def main():
    tester = MultiRunTester()
    fleet_sizes = [5, 10, 15, 20, 25, 30]
    num_runs = 10

    print("Starting multiple runs performance test...")
    results = tester.test_multiple_sizes(fleet_sizes, num_runs)

    # 计算统计数据
    stats = tester.calculate_statistics(results)

    # 保存原始数据
    with open('performance_raw_data.json', 'w') as f:
        json.dump(results, f, indent=2, default=lambda x: float(x))

    # 保存统计数据
    with open('performance_statistics.json', 'w') as f:
        json.dump(stats, f, indent=2, default=lambda x: float(x))

    # 打印统计结果
    print("\nPerformance Statistics:")
    print("-" * 50)
    for size, stat in stats.items():
        print(f"\nFleet Size: {size} (Sample size: {stat['sample_size']})")
        print(f"Training Time (s): {stat['training_time']['mean']:.3f} ± {stat['training_time']['std']:.3f}")
        print(f"Inference Time (ms): {stat['inference_time']['mean']:.2f} ± {stat['inference_time']['std']:.2f}")
        print(f"95th Percentile Latency (ms): {stat['latency_95']['mean']:.2f} ± {stat['latency_95']['std']:.2f}")
        print(f"CPU Usage (%): {stat['cpu_usage']['mean']:.1f} ± {stat['cpu_usage']['std']:.1f}")
        print(f"Memory Overhead (MB): {stat['memory_overhead']['mean']:.2f} ± {stat['memory_overhead']['std']:.2f}")


if __name__ == "__main__":
    main()