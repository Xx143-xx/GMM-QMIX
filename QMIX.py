# QMIX_fixed.py – full version with replay buffer, batch training, GMM gating
# ------------------------------------------------------------------------
# This file replaces the original QMIX.py. Key differences:
#   • replay buffer + configurable batch_size
#   • mini‑batch training from buffer
#   • init_hidden & init_eval_hidden exposed for both training and acting
#   • GMM features gated – passthrough until fitted
#   • soft target updates every "target_update_interval" steps
# ------------------------------------------------------------------------

import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.mixture import GaussianMixture


def _valid_num_heads(dim: int) -> int:
    for n in (8, 4, 2, 1):
        if dim % n == 0:
            return n
    return 1


# ---------------------------------------------------------------------
#  GMM‑assisted state encoder
# ---------------------------------------------------------------------
class GMMStateProcessor(nn.Module):
    """Processes high‑dimensional state vectors with an online‑trained GMM.

    All vectors stored in *state_buffer* are forced to exactly *input_dim*
    dimensions by **truncating** longer vectors and **zero‑padding** shorter
    ones. This guarantees that `np.vstack(self.state_buffer)` forms a regular
    2‑D array, preventing the ValueError you observed (103 vs 1030 columns).
    """
    def __init__(self, input_dim: int, n_components: int = 2, buffer_size: int = 1000):
        super().__init__()
        self.input_dim = input_dim
        self.n_components = n_components
        self.buffer_size = buffer_size

        self.gmm = GaussianMixture(n_components=n_components,
                                   covariance_type='full', random_state=42)
        self.feature_net = nn.Linear(n_components, input_dim)
        self.is_fitted = False
        self.state_buffer: list[np.ndarray] = []

    # ----------------------------- helpers -----------------------------
    def _fix_dim(self, arr: np.ndarray) -> np.ndarray:
        """Slice or pad arr so that arr.shape[1] == self.input_dim."""
        if arr.shape[1] > self.input_dim:
            return arr[:, : self.input_dim]
        if arr.shape[1] < self.input_dim:
            pad = np.zeros((arr.shape[0], self.input_dim - arr.shape[1]), dtype=arr.dtype)
            return np.concatenate([arr, pad], axis=1)
        return arr

    # -------------------------------------------------------------------
    def collect_states(self, state_t: torch.Tensor):
        """Save *state_t* (Tensor) into the rolling buffer after dim‑guard."""
        state_np = state_t.detach().cpu().numpy()
        if state_np.ndim == 1:
            state_np = state_np.reshape(1, -1)
        state_np = self._fix_dim(state_np)

        if len(self.state_buffer) < self.buffer_size:
            self.state_buffer.append(state_np)
        else:
            idx = np.random.randint(0, self.buffer_size)
            self.state_buffer[idx] = state_np

    def _maybe_fit(self):
        if not self.is_fitted and len(self.state_buffer) >= self.buffer_size:
            states = np.vstack(self.state_buffer)       # now always rectangular
            try:
                self.gmm.fit(states)
                self.is_fitted = True
            except ValueError as e:
                print("GMM fit failed:", e)
                self.is_fitted = False

    # -------------------------------------------------------------------
    def forward(self, state: torch.Tensor):  # state shape: (B, *), already flat
        # flatten then fix dim on Torch side first
        bs = state.size(0)
        flat = state.view(bs, -1)
        if flat.size(1) != self.input_dim:
            flat = flat[:, : self.input_dim]

        # buffer & maybe train GMM (no grad)
        with torch.no_grad():
            self.collect_states(flat)
            self._maybe_fit()

        # if not fitted yet, just passthrough
        if not self.is_fitted:
            return flat

        probs = torch.tensor(self.gmm.predict_proba(flat.cpu().numpy()),
                             dtype=torch.float32, device=state.device)
        return self.feature_net(probs)



class EnhancedStateEncoder(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

        self.gmm_processor = GMMStateProcessor(input_dim)
        self.input_proj = nn.Linear(input_dim, input_dim)
        self.attn = nn.MultiheadAttention(input_dim, _valid_num_heads(input_dim))
        self.out = nn.Linear(input_dim, output_dim)

    def forward(self, x: torch.Tensor):
        z = self.gmm_processor(x)  # shape [bs, dim]
        if z.ndim == 2:
            z = z.unsqueeze(0)     # (1, bs, dim)
        z = self.input_proj(z)
        attn_out, _ = self.attn(z, z, z)
        return self.out(attn_out.squeeze(0))


# ---------------------------------------------------------------------
#  ReplayBuffer helper
# ---------------------------------------------------------------------
class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(self, transition):
        self.buffer.append(transition)

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        return map(np.array, zip(*batch))

    def __len__(self):
        return len(self.buffer)


# ---------------------------------------------------------------------
#  RNN agent & QMIX mixer
# ---------------------------------------------------------------------
class RNNAgent(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, act_dim: int):
        super().__init__()
        self.in_dim = in_dim
        self.rnn = nn.GRUCell(in_dim, hidden_dim)
        self.fc = nn.Linear(hidden_dim, act_dim)

    def forward(self, x: torch.Tensor, h: torch.Tensor):
        if x.size(-1) != self.in_dim:
            if x.size(-1) > self.in_dim:
                x = x[..., : self.in_dim]
            else:
                pad = torch.zeros(*x.shape[:-1], self.in_dim - x.size(-1), device=x.device)
                x = torch.cat([x, pad], dim=-1)
        h = self.rnn(x, h)
        return self.fc(h), h


class QMIXMixer(nn.Module):
    def __init__(self, n_agents: int, state_dim: int, embed_dim: int = 64):
        super().__init__()
        self.n_agents = n_agents
        self.embed_dim = embed_dim

        self.hyper_w1 = nn.Sequential(nn.Linear(state_dim, 2 * embed_dim), nn.ReLU(),
                                      nn.Linear(2 * embed_dim, n_agents * embed_dim))
        self.hyper_w2 = nn.Sequential(nn.Linear(state_dim, 2 * embed_dim), nn.ReLU(),
                                      nn.Linear(2 * embed_dim, embed_dim))
        self.hyper_b1 = nn.Sequential(nn.Linear(state_dim, embed_dim), nn.ReLU(),
                                      nn.Linear(embed_dim, embed_dim))
        self.hyper_b2 = nn.Sequential(nn.Linear(state_dim, embed_dim), nn.ReLU(),
                                      nn.Linear(embed_dim, embed_dim // 2), nn.ReLU(),
                                      nn.Linear(embed_dim // 2, 1))

    def forward(self, agent_qs: torch.Tensor, states: torch.Tensor):
        bs = agent_qs.size(0)
        states = states.view(bs, -1)
        agent_qs = agent_qs.view(bs, 1, self.n_agents)

        w1 = torch.abs(self.hyper_w1(states)).view(bs, self.n_agents, self.embed_dim)
        b1 = self.hyper_b1(states).view(bs, 1, self.embed_dim)
        hidden = torch.relu(torch.bmm(agent_qs, w1) + b1)

        w2 = torch.abs(self.hyper_w2(states)).view(bs, self.embed_dim, 1)
        b2 = self.hyper_b2(states).view(bs, 1, 1)
        q_tot = torch.bmm(hidden, w2) + b2
        return q_tot.view(bs, -1)


# ---------------------------------------------------------------------
#  Main QMIX class
# ---------------------------------------------------------------------
class QMIX(nn.Module):
    def __init__(self, n_agents: int, state_dim: int, per_agent_dim: int, n_actions: int,
                 lr: float = 1e-3, gamma: float = 0.99, tau: float = 0.005,
                 buffer_capacity: int = 20000, batch_size: int = 32,
                 target_update_interval: int = 200,
                 device: str = "cpu"):
        super().__init__()
        self.n_agents = n_agents
        self.state_dim = state_dim
        self.per_agent_dim = per_agent_dim
        self.action_dim = n_actions
        self.gamma = gamma
        self.tau = tau
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.target_update_interval = target_update_interval

        # components
        self.state_encoder = EnhancedStateEncoder(state_dim, state_dim).to(self.device)
        self.agents = nn.ModuleList([RNNAgent(per_agent_dim, 64, n_actions).to(self.device)
                                     for _ in range(n_agents)])
        self.target_agents = nn.ModuleList([RNNAgent(per_agent_dim, 64, n_actions).to(self.device)
                                            for _ in range(n_agents)])
        for tgt, src in zip(self.target_agents, self.agents):
            tgt.load_state_dict(src.state_dict())

        self.mixer = QMIXMixer(n_agents, state_dim).to(self.device)
        self.target_mixer = QMIXMixer(n_agents, state_dim).to(self.device)
        self.target_mixer.load_state_dict(self.mixer.state_dict())

        # optimiser
        self.params = list(self.state_encoder.parameters())
        for ag in self.agents:
            self.params += list(ag.parameters())
        self.params += list(self.mixer.parameters())
        self.optim = optim.Adam(self.params, lr=lr)
        self.criterion = nn.MSELoss()

        # replay buffer
        self.replay_buffer = ReplayBuffer(buffer_capacity)

        # hidden states containers
        self.train_h: list[torch.Tensor] | None = None
        self.tgt_h: list[torch.Tensor] | None = None
        self.eval_h: list[torch.Tensor] | None = None

        self.update_counter = 0  # for target network update interval

    # ---------- hidden state helpers ----------
    def init_hidden(self, batch: int):
        self.train_h = [torch.zeros(batch, 64, device=self.device) for _ in range(self.n_agents)]
        self.tgt_h = [torch.zeros(batch, 64, device=self.device) for _ in range(self.n_agents)]

    def init_eval_hidden(self, batch: int = 1):
        self.eval_h = [torch.zeros(batch, 64, device=self.device) for _ in range(self.n_agents)]

    # ---------- action selection ----------
    @torch.no_grad()
    def select_actions(self, observations, epsilon: float):
        if self.eval_h is None or self.eval_h[0].size(0) != 1:
            self.init_eval_hidden()

        acts = np.zeros(self.n_agents, dtype=int)
        for i in range(self.n_agents):
            if random.random() < epsilon:
                acts[i] = random.randrange(self.action_dim)
            else:
                s = torch.tensor(self.preprocess_observation(observations[i]),
                                 dtype=torch.float32, device=self.device).unsqueeze(0)
                q, h = self.agents[i](s, self.eval_h[i])
                self.eval_h[i] = h
                acts[i] = q.argmax().item()
        return acts

    # ---------- training step ----------
    def train_step(self):
        if len(self.replay_buffer) < self.batch_size:
            return 0.0

        # sample
        obs, acts, rews, next_obs, dones = self.replay_buffer.sample(self.batch_size)
        rews = torch.tensor(rews, dtype=torch.float32, device=self.device)
        dones = torch.tensor(dones, dtype=torch.bool, device=self.device)

        # preprocess batch‑wise per agent
        cur_batch = []
        nxt_batch = []
        for i in range(self.n_agents):
            cur = torch.stack([torch.tensor(self.preprocess_observation(o[i]), dtype=torch.float32)
                               for o in obs]).to(self.device)
            nxt = torch.stack([torch.tensor(self.preprocess_observation(o[i]), dtype=torch.float32)
                               for o in next_obs]).to(self.device)
            cur_batch.append(cur)
            nxt_batch.append(nxt)

        # ensure hidden state dims
        if self.train_h is None or self.train_h[0].size(0) != self.batch_size:
            self.init_hidden(self.batch_size)

        # current Q
        q_list = []
        new_train_h = []
        for i, agent in enumerate(self.agents):
            q, h = agent(cur_batch[i], self.train_h[i].detach())
            new_train_h.append(h)
            q_list.append(q)
        self.train_h = new_train_h
        agent_qs = torch.stack(q_list, dim=1)  # [B, N, A]

        actions_tensor = torch.tensor(acts, dtype=torch.long, device=self.device).unsqueeze(-1)
        chosen_q = agent_qs.gather(2, actions_tensor).squeeze(-1)  # [B, N]

        # target Q
        with torch.no_grad():
            tgt_q_list = []
            new_tgt_h = []
            for i, agent in enumerate(self.target_agents):
                q, h = agent(nxt_batch[i], self.tgt_h[i])
                new_tgt_h.append(h)
                tgt_q_list.append(q)
            self.tgt_h = new_tgt_h
            tgt_agent_qs = torch.stack(tgt_q_list, dim=1)
            max_tgt_q = tgt_agent_qs.max(dim=2)[0]  # [B, N]

        # mix
        global_state = torch.cat(cur_batch, dim=1)
        next_state = torch.cat(nxt_batch, dim=1)

        q_tot = self.mixer(chosen_q, self.state_encoder(global_state))
        tgt_q_tot = self.target_mixer(max_tgt_q, self.state_encoder(next_state))

        targets = rews.sum(dim=1, keepdim=True) + (1 - dones.any(dim=1, keepdim=True).float()) * self.gamma * tgt_q_tot
        loss = self.criterion(q_tot, targets.detach())

        self.optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, 10)
        self.optim.step()

        # soft update occasionally
        self.update_counter += 1
        if self.update_counter % self.target_update_interval == 0:
            self._soft_update_targets()

        return loss.item()

    def _soft_update_targets(self):
        with torch.no_grad():
            for tgt, src in zip(self.target_agents, self.agents):
                for tp, p in zip(tgt.parameters(), src.parameters()):
                    tp.data.mul_(1 - self.tau).add_(p.data * self.tau)
            for tp, p in zip(self.target_mixer.parameters(), self.mixer.parameters()):
                tp.data.mul_(1 - self.tau).add_(p.data * self.tau)

    # ---------- util ----------
    def preprocess_observation(self, obs):
        try:
            local_map = np.asarray(obs["local_map"], dtype=np.float32).flatten()
            terrain = np.asarray(obs["local_terrain"]).flatten()
            terrain_vals = np.array([hash(str(t)) % 10 for t in terrain], dtype=np.float32)
            position = np.asarray(obs["position"], dtype=np.float32)
            load = np.float32(obs.get("load", 0))
            fuel = np.float32(obs.get("fuel", 0))
            is_loading = np.float32(1.0 if obs.get("is_loading", False) else 0.0)
            feat = np.concatenate([local_map, terrain_vals, position, [load, fuel, is_loading]])
            return feat.astype(np.float32)
        except Exception as e:
            print("preprocess error", e)
            return np.zeros(self.per_agent_dim, dtype=np.float32)
