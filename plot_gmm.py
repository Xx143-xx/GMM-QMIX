import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE


def plot_gmm_clusters(gmm_processor, use_tsne=True):
    # 确保GMM已经拟合过并且state_buffer中有足够样本
    if not gmm_processor.is_fitted or len(gmm_processor.state_buffer) == 0:
        print("GMM尚未拟合或没有收集到足够的状态样本。")
        return

    # 将收集的状态数据拼接成一个二维数组 (N, input_dim)
    state_batch = np.vstack(gmm_processor.state_buffer)

    # 计算每个状态样本属于各个高斯成分的概率分布，选取概率最大的作为类别
    cluster_probs = gmm_processor.gmm.predict_proba(state_batch)
    cluster_labels = np.argmax(cluster_probs, axis=1)

    # 降维到二维
    if use_tsne:
        tsne = TSNE(n_components=2, random_state=42)
        state_2d = tsne.fit_transform(state_batch)
    else:
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2)
        state_2d = pca.fit_transform(state_batch)

    # 绘制散点图
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(state_2d[:, 0], state_2d[:, 1], c=cluster_labels, cmap='viridis', alpha=0.7)
    plt.colorbar(scatter, ticks=[0, 1, 2], label="GMM Cluster")
    plt.title("GMM Clustering Visualization (3 Components)")
    plt.xlabel("Dim 1")
    plt.ylabel("Dim 2")
    plt.show()
