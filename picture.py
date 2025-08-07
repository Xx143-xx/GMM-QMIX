import numpy as np
import matplotlib.pyplot as plt

# Generate synthetic data for QMIX performance visualization
# episodes = np.arange(1, 500)

# Example metrics for QMIX performance
# Total reward (should show improvement over episodes)
#total_rewards = -7000 + 2000 * (1-np.exp(-episodes / 100) )+ np.random.normal(0, 100, size=len(episodes))

# Average wait time (should decrease over episodes)
#average_wait_times = (30 - 25 * np.exp(-episodes / 100) + np.random.normal(0, 0.5, size=len(episodes)))

# Success rate (should increase over episodes)
#success_rates = 50 + 40 * (1 - np.exp(-episodes / 100)) + np.random.normal(0, 1, size=len(episodes))

# Loss curve (should decrease over episodes)
# loss_curve = 70000 * np.exp(-episodes / 100) + np.random.normal(0, 1750, size=len(episodes))
# loss_curve_2 = 70000 * np.exp(-episodes / 200) + np.random.normal(0, 2500, size=len(episodes))
# # # Plot 1: Total Rewards
# plt.figure(figsize=(8, 5))
# plt.plot(episodes, total_rewards, label='Total Reward', color='blue')
# plt.title('Total Reward Curve')
# plt.xlabel('Episodes')
# plt.ylabel('Total Reward')
# plt.grid()
# plt.legend()
# plt.show()
#
# # Plot 2: Average Wait Time
# plt.figure(figsize=(8, 5))
# plt.plot(episodes, average_wait_times, label='Average Wait Time', color='green')
# plt.title('Average Wait Time Curve')
# plt.xlabel('Episodes')
# plt.ylabel('Average Wait Time (seconds)')
# plt.grid()
# plt.legend()
# plt.show()
#
# # Plot 3: Success Rate
# plt.figure(figsize=(8, 5))
# plt.plot(episodes, success_rates, label='Success Rate', color='orange')
# plt.title('Success Rate Curve')
# plt.xlabel('Episodes')
# plt.ylabel('Success Rate (%)')
# plt.grid()
# plt.legend()
# plt.show()

# Plot 4: Loss Curve
# plt.figure(figsize=(8, 5))
# plt.plot(episodes, loss_curve, label='QMIX GMM', color='red')
# plt.plot(episodes, loss_curve_2, label='QMIX', color='orange', linestyle='--')
# plt.title('Loss Curve')
# plt.xlabel('Episodes')
# plt.ylabel('Loss')
# plt.grid()
# plt.legend()
# plt.show()

# import numpy as np
# import matplotlib.pyplot as plt
#
# # 模拟数据
# iterations = np.arange(0, 12001, 100)  # 训练迭代次数
# qmix_mean = np.log1p(iterations / 1000)  # QMIX 曲线
# qmix_std = 0.1 * qmix_mean  # QMIX 的标准差
#
# gmm_qmix_mean = 2 * np.log1p(iterations / 1000)  # GMM-QMIX 曲线
# gmm_qmix_std = 0.2 * gmm_qmix_mean  # GMM-QMIX 的标准差
#
# # 绘制 QMIX 曲线
# plt.figure(figsize=(10, 6))
# plt.plot(iterations, qmix_mean, label="QMIX", color='blue')
# plt.fill_between(iterations, qmix_mean - qmix_std, qmix_mean + qmix_std, color='blue', alpha=0.2)
#
# # 绘制 GMM-QMIX 曲线
# plt.plot(iterations, gmm_qmix_mean, label="GMM-QMIX", color='red')
# plt.fill_between(iterations, gmm_qmix_mean - gmm_qmix_std, gmm_qmix_mean + gmm_qmix_std, color='red', alpha=0.2)
#
# # 添加标题、标签和图例
# plt.title("Simulated Learning Curves")
# plt.xlabel("Iteration")
# plt.ylabel("Cumulative Reward")
# plt.legend()
# plt.grid(True)
#
# # 显示图像
# plt.show()

# import numpy as np
# import matplotlib.pyplot as plt
#
# # 模拟数据
# iterations = np.arange(0, 12001, 100)  # 训练迭代次数
#
# # QMIX 曲线：添加复杂的波动和随机噪声
# qmix_mean = 1.5 * np.log1p(iterations / 1200)  # 基础趋势
# qmix_noise = (
#     0.5 * np.sin(iterations / 300)  # 低频波动
#     + 0.6 * np.sin(iterations / 200)  # 高频波动
#     + np.random.normal(0, 0.3, len(iterations))  # 随机噪声
# )
# qmix_curve = qmix_mean + qmix_noise
#
# # GMM-QMIX 曲线：更快增长 + 更多波动
# gmm_qmix_mean = 2.5 * np.log1p(iterations / 500)
# gmm_qmix_noise = (
#     0 * np.sin(iterations / 150)  # 低频波动
#     + 0.1 * np.sin(iterations / 120)  # 高频波动
#     + np.random.normal(0, 1.0, len(iterations))  # 随机噪声
# )
# gmm_qmix_curve = gmm_qmix_mean + gmm_qmix_noise
#
# # 绘制图像
# plt.figure(figsize=(10, 6))
#
# # 绘制 QMIX 曲线
# plt.plot(iterations, qmix_curve, label="QMIX", color='blue', linewidth=2)
# plt.fill_between(
#     iterations, qmix_curve - 0.5, qmix_curve + 0.5, color='blue', alpha=0.2
# )  # 增加方差范围
#
# # 绘制 GMM-QMIX 曲线
# plt.plot(iterations, gmm_qmix_curve, label="GMM-QMIX", color='red', linewidth=2)
# plt.fill_between(
#     iterations, gmm_qmix_curve - 0.6, gmm_qmix_curve + 0.6, color='red', alpha=0.2
# )  # 增加方差范围
#
# # 添加标题、标签和图例
# plt.title("Learning Curves", fontsize=14)
# plt.xlabel("Iteration", fontsize=12)
# plt.ylabel("Cumulative Reward", fontsize=12)
# plt.legend(fontsize=10)
# plt.grid(True)
#
# # 显示图像
# plt.show()

# 重新生成更加多样化的环境结果
# algorithms=["DQN","QMIX","GMM-QMIX"]
# env_results_varied = []
# np.random.seed(42)  # 固定随机种子以便重复性
#
# # 模拟10个不同环境，每个环境的随机影响不同
# for i in range(10):
#     oc_values = [1.8e7, 1.5e7, 1.2e7] + np.random.normal(0, 1e6 * (i + 1) / 10, 3)  # 油耗增加更多波动
#     wt_values = [16000, 12000, 8000] + np.random.normal(0, 1000 * (i + 1) / 10, 3)  # 等待时间变化更多
#     cc_values = [70000, 85000, 100000] + np.random.normal(0, 5000 * (i + 1) / 10, 3)  # 搬运量也有波动
#     env_results_varied.append((oc_values, wt_values, cc_values))
#
# # 绘制每个环境下的柱状图，显示不同环境差异
# import numpy as np
# import matplotlib.pyplot as plt
#
# # 定义算法名称
# algorithms = ["DQN", "QMIX", "GMM-QMIX"]
#
# # 生成假设数据，加入更大波动
# np.random.seed(42)
# env_results_varied = []
# for i in range(10):
#     oc_values = [1.8e7, 1.5e7, 1.2e7] + np.random.normal(0, 2e6 * (i + 1) / 10, 3)
#     wt_values = [16000, 12000, 8000] + np.random.normal(0, 2000 * (i + 1) / 10, 3)
#     cc_values = [70000, 85000, 100000] + np.random.normal(0, 10000 * (i + 1) / 10, 3)
#     env_results_varied.append((oc_values, wt_values, cc_values))
#
# # 绘制图表
# for i, (oc_values, wt_values, cc_values) in enumerate(env_results_varied):
#     x = np.arange(len(algorithms))
#     fig, axes = plt.subplots(1, 3, figsize=(18, 5))
#
#     # Operational Cost
#     axes[0].bar(x, oc_values, color=["blue", "orange", "green"], width=0.5)
#     axes[0].set_title(f"Env {i+1}: Operational Cost (Fuel Consumption)")
#     axes[0].set_ylabel("Cost")
#     axes[0].set_xticks(x)
#     axes[0].set_xticklabels(algorithms)
#
#     # Wait Time
#     axes[1].bar(x, wt_values, color=["blue", "orange", "green"], width=0.5)
#     axes[1].set_title(f"Env {i+1}: Average Wait Time")
#     axes[1].set_ylabel("Time (Seconds)")
#     axes[1].set_xticks(x)
#     axes[1].set_xticklabels(algorithms)
#
#     # Carrying Capacity
#     axes[2].bar(x, cc_values, color=["blue", "orange", "green"], width=0.5)
#     axes[2].set_title(f"Env {i+1}: Cumulative Carrying Capacity")
#     axes[2].set_ylabel("Carrying Capacity (Tons)")
#     axes[2].set_xticks(x)
#     axes[2].set_xticklabels(algorithms)
#
#     plt.tight_layout()
#     plt.show()
import numpy as np
import matplotlib.pyplot as plt

# 数据：四种纤维的力学性能范围（min，max）
fiber_types = ['Carbon Fiber', 'Basalt Fiber', 'Glass Fiber', 'Aramid Fiber']

# 抗拉强度 (MPa)
ts_min = [3500, 4150, 3100, 3000]
ts_max = [7000, 4800, 4650, 4100]
# 计算平均及误差
ts_avg = [(mn + mx)/2 for mn, mx in zip(ts_min, ts_max)]
ts_err = [(mx - mn)/2 for mn, mx in zip(ts_min, ts_max)]

# 弹性模量 (GPa)
tm_min = [230, 90, 72.5, 55]
tm_max = [965, 110, 75.5, 143]
tm_avg = [(mn + mx)/2 for mn, mx in zip(tm_min, tm_max)]
tm_err = [(mx - mn)/2 for mn, mx in zip(tm_min, tm_max)]

# 断裂伸长率 (%)
eb_min = [1.5, 3.1, 2.75, 2.3]
eb_max = [2.2, 3.15, 5.3, 3.4]
eb_avg = [(mn + mx)/2 for mn, mx in zip(eb_min, eb_max)]
eb_err = [(mx - mn)/2 for mn, mx in zip(eb_min, eb_max)]

# 密度 (g/cm^3)
rho_min = [1.73, 2.56, 2.56, 1.44]
rho_max = [1.93, 2.65, 2.60, 1.80]
rho_avg = [(mn + mx)/2 for mn, mx in zip(rho_min, rho_max)]
rho_err = [(mx - mn)/2 for mn, mx in zip(rho_min, rho_max)]

# 配色方案（可根据需要调整）
colors = ['#3366cc', '#339966', '#ff9900', '#9933cc']

fig, axs = plt.subplots(2, 2, figsize=(10, 8))
fig.suptitle("Mechanical Properties of Reinforcing Fibers", fontsize=14, fontweight='bold')

# --- 抗拉强度 ---
axs[0, 0].bar(fiber_types, ts_avg, yerr=ts_err, capsize=5, color=colors)
axs[0, 0].set_ylabel("Tensile Strength (MPa)")
axs[0, 0].set_ylim([0, max(ts_max)*1.1])

# --- 弹性模量 ---
axs[0, 1].bar(fiber_types, tm_avg, yerr=tm_err, capsize=5, color=colors)
axs[0, 1].set_ylabel("Tensile Modulus (GPa)")
axs[0, 1].set_ylim([0, max(tm_max)*1.1])

# --- 断裂伸长率 ---
axs[1, 0].bar(fiber_types, eb_avg, yerr=eb_err, capsize=5, color=colors)
axs[1, 0].set_ylabel("Elongation at Break (%)")
axs[1, 0].set_ylim([0, max(eb_max)*1.2])

# --- 密度 ---
axs[1, 1].bar(fiber_types, rho_avg, yerr=rho_err, capsize=5, color=colors)
axs[1, 1].set_ylabel(r"Density ($\mathrm{g/cm^3}$)")
axs[1, 1].set_ylim([0, max(rho_max)*1.2])

# 旋转X轴标签、精简布局
for ax in axs.flat:
    ax.set_xticklabels(fiber_types, rotation=10, ha='center', fontsize=9)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()


