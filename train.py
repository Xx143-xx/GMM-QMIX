# train_fixed.py – compatible with Env_fixed.py & QMIX_fixed.py
# -----------------------------------------------------------------------------
# 2025‑04‑29  ‑  This script trains the patched QMIX agent.  Differences vs the
# original train.py:
#   •   uses **QMIX_fixed** (train_step no longer takes external arguments)
#   •   pushes transition into replay buffer then simply calls qmix.train_step()
#   •   re‑initialises hidden states each episode
# -----------------------------------------------------------------------------

import datetime
import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

from config import config
from ENV import MultiTruckProblem, ACTION_MAPPING  # your patched env
from QMIX import QMIX                            # patched QMIX


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------------------------------------------------------
# training loop
# -----------------------------------------------------------------------------

def train_qmix(env, qmix: QMIX, num_episodes: int, max_steps: int):
    epsilon_start, epsilon_end, epsilon_decay = 1.0, 0.05, 0.995
    epsilon = epsilon_start

    # stats
    reward_hist, loss_hist, wait_hist, succ_hist = [], [], [], []
    reward_window, window_size = [], 10

    gmm_update_freq, min_gmm_samples = 100, 1000

    for ep in range(1, num_episodes + 1):
        # ---- optional GMM fit check ----
        if ep % gmm_update_freq == 0 and not qmix.state_encoder.gmm_processor.is_fitted:
            if len(qmix.state_encoder.gmm_processor.state_buffer) >= min_gmm_samples:
                print("[GMM] Fitting...")
                qmix.state_encoder.gmm_processor._maybe_fit()

        obs = env.reset()
        qmix.init_eval_hidden()          # 1‑step greedy acting hidden state
        qmix.init_hidden(qmix.batch_size)  # training hidden state (size=batch)

        ep_reward, ep_wait, ep_succ, ep_losses = 0.0, 0.0, 0, []

        for step in range(max_steps):
            acts = qmix.select_actions(obs, epsilon)
            next_obs, rews, dones, succ = env.step(acts)

            # collect GMM samples early
            if not qmix.state_encoder.gmm_processor.is_fitted:
                for o in obs:
                    qmix.state_encoder.gmm_processor.collect_states(
                        torch.tensor(qmix.preprocess_observation(o)))

            # waiting time metric
            for ld in env.loadings:
                ep_wait += len(ld.queue)
            for ud in env.unloadings:
                ep_wait += len(ud.queue)

            ep_reward += np.sum(rews)
            ep_succ += succ

            # push transition & train
            qmix.replay_buffer.push((obs, acts, rews, next_obs, dones))
            loss_val = qmix.train_step()
            ep_losses.append(loss_val)

            obs = next_obs
            if all(dones):
                break

        # ---- episode end ----
        epsilon = max(epsilon_end, epsilon * epsilon_decay)

        reward_hist.append(ep_reward)
        loss_hist.append(np.mean(ep_losses) if ep_losses else 0.0)
        wait_hist.append(ep_wait / env.num_agents)
        succ_hist.append(ep_succ)

        reward_window.append(ep_reward)
        if len(reward_window) > window_size:
            reward_window.pop(0)

        print(f"Ep {ep:>4}/{num_episodes} | R: {ep_reward:>6.1f} | Loss: {loss_hist[-1]:.3f} "
              f"| Wait: {wait_hist[-1]:.1f} | Succ: {ep_succ} | eps {epsilon:.3f}")

        # checkpoint every 100 episodes
        if ep % 100 == 0:
            torch.save({'episode': ep, 'qmix': qmix.state_dict()},
                       f"checkpoint_ep{ep}.pth")

    # save stats
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    pd.DataFrame({
        'Episode': range(1, num_episodes + 1),
        'Reward': reward_hist,
        'Loss': loss_hist,
        'Wait': wait_hist,
        'Success': succ_hist
    }).to_excel(f"training_results_{ts}.xlsx", index=False)

    plot_curves(reward_hist, loss_hist, wait_hist, succ_hist)


def plot_curves(r, l, w, s):
    ep = range(1, len(r) + 1)
    plt.figure(); plt.plot(ep, r); plt.title('Reward'); plt.xlabel('Episode'); plt.ylabel('R'); plt.show()
    plt.figure(); plt.plot(ep, l); plt.title('Loss'); plt.xlabel('Episode'); plt.ylabel('Loss'); plt.show()
    plt.figure(); plt.plot(ep, w); plt.title('Avg Wait'); plt.xlabel('Episode'); plt.ylabel('Time'); plt.show()
    plt.figure(); plt.plot(ep, s); plt.title('Success'); plt.xlabel('Episode'); plt.ylabel('#'); plt.show()


# -----------------------------------------------------------------------------
# main entry
# -----------------------------------------------------------------------------

def main():
    num_agents = 10
    env = MultiTruckProblem(num_agents, config)

    rng = config.get('sensing_range', 3)
    local_sz = (2 * rng + 1) ** 2
    per_agent_dim = local_sz * 2 + 2 + 3  # position+load+fuel+flag
    state_dim = per_agent_dim * num_agents
    n_actions = len(ACTION_MAPPING)

    qmix = QMIX(num_agents, state_dim, per_agent_dim, n_actions,
                lr=5e-4, gamma=0.99, tau=0.005,
                buffer_capacity=20000, batch_size=32,
                device=str(device))

    train_qmix(env, qmix, num_episodes=500, max_steps=200)

    # optional: visualise GMM clusters on fresh samples
    # ---------- FIX: 把 10 辆车的 103 维特征拼成 1×1030 的全局状态 ----------
    obs_list = env.get_observations()

    global_state = np.concatenate([
        qmix.preprocess_observation(o) for o in obs_list
    ]).reshape(1, -1)  # 现在是 (1, 1030)

    if qmix.state_encoder.gmm_processor.is_fitted:
        cl = qmix.state_encoder.gmm_processor.gmm.predict(global_state)
        print(f"GMM cluster id for current global state: {cl[0]}")


if __name__ == "__main__":
    main()
def generate_tsne(env, qmix, n_samples=5000, save_to='tsne_global_gmm.png'):
    global_states = []
    env.reset()

    for _ in range(n_samples):
        obs_list = env.get_observations()                   # 10 个 obs
        flat = np.concatenate([                            # -> 1030 维
            qmix.preprocess_observation(o) for o in obs_list
        ])
        global_states.append(flat)

        rand_act = np.random.randint(0, env.n_actions, size=env.num_agents)
        env.step(rand_act)

    X = np.stack(global_states)                            # (N,1030)
    labels = qmix.state_encoder.gmm_processor.gmm.predict(X)

    Y = TSNE(n_components=3, perplexity=30, random_state=42).fit_transform(X)
    plt.scatter(Y[:, 0], Y[:, 1], c=labels, cmap='viridis', s=5)
    plt.title('t-SNE of Global State (1030-D) with GMM Clusters')
    plt.xlabel('TSNE-1'); plt.ylabel('TSNE-2')
    plt.tight_layout()
    plt.savefig(save_to, dpi=300)
    print(f'✅  t-SNE 图已保存到 {save_to}')
