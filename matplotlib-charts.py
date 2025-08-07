import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体（如果需要）
# plt.rcParams['font.sans-serif'] = ['SimHei']
plt.style.use('default')

# 数据准备
episodes = [10, 30, 50, 100]
rewards = {
    'QMIX': [2356.45, 2425.67, 2498.33, 2567.89],
    'Auction': [1245.67, 1289.92, 1334.35, 1378.67],
    'Adaptive': [856.78, 889.92, 923.35, 956.67]
}

wait_times = {
    'QMIX': [4.2, 3.8, 3.5, 3.2],
    'Auction': [7.8, 7.5, 7.2, 6.9],
    'Adaptive': [9.8, 9.5, 9.2, 8.9]
}

task_completions = {
    'QMIX': [45, 48, 52, 55],
    'Auction': [32, 34, 36, 38],
    'Adaptive': [25, 27, 29, 31]
}

resource_utilization = {
    'QMIX': [92, 94, 95, 97],
    'Auction': [78, 79, 81, 82],
    'Adaptive': [72, 73, 75, 76]
}

# 创建进度图
def create_progress_plot(data_dict, title, ylabel):
    plt.figure(figsize=(10, 6))
    for algorithm, values in data_dict.items():
        plt.plot(episodes, values, marker='o', label=algorithm, linewidth=2)
    
    plt.title(title, fontsize=14, pad=20)
    plt.xlabel('Episodes', fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.show()

# 创建最终性能对比柱状图
def create_final_performance_bar(algorithms, values, errors, title, ylabel):
    plt.figure(figsize=(8, 6))
    x = np.arange(len(algorithms))
    
    plt.bar(x, values, yerr=errors, capsize=5, width=0.4)
    plt.title(title, fontsize=14, pad=20)
    plt.xticks(x, algorithms)
    plt.ylabel(ylabel, fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7, axis='y')
    
    # 添加数值标签
    for i, v in enumerate(values):
        plt.text(i, v + errors[i], f'{v:.2f}±{errors[i]:.2f}', 
                ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()

# 绘制进度图
create_progress_plot(rewards, 'Reward Progress Over Episodes', 'Reward Value')
create_progress_plot(wait_times, 'Average Wait Time Progress', 'Wait Time (minutes)')
create_progress_plot(task_completions, 'Task Completions Progress', 'Number of Tasks')
create_progress_plot(resource_utilization, 'Resource Utilization Progress', 'Utilization (%)')

# 最终性能数据
algorithms = ['QMIX', 'Auction', 'Adaptive']
final_data = {
    'reward': {
        'values': [2462.09, 1312.15, 906.68],
        'errors': [43.61, 80.56, 90.56],
        'title': 'Final Average Reward',
        'ylabel': 'Reward Value'
    },
    'wait_time': {
        'values': [3.68, 7.35, 9.35],
        'errors': [0.7, 1.2, 1.5],
        'title': 'Final Average Wait Time',
        'ylabel': 'Time (minutes)'
    },
    'task_completion': {
        'values': [50, 35, 28],
        'errors': [2.8, 3.1, 3.5],
        'title': 'Final Task Completions',
        'ylabel': 'Number of Tasks'
    },
    'resource_util': {
        'values': [94.5, 80, 74],
        'errors': [1.8, 2.2, 2.8],
        'title': 'Final Resource Utilization',
        'ylabel': 'Utilization (%)'
    }
}

# 绘制最终性能对比图
for metric, data in final_data.items():
    create_final_performance_bar(algorithms, data['values'], data['errors'],
                               data['title'], data['ylabel'])
