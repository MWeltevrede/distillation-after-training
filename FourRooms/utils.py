import gymnasium as gym
from four_room.env import FourRoomsEnv
from four_room.wrappers import gym_wrapper
gym.register('MiniGrid-FourRooms-v1', FourRoomsEnv)

import torch as th
from torch.utils.data import Dataset
from torch.distributions import Categorical
from torch.nn.functional import nll_loss, log_softmax
import dill
import pandas as pd

from stable_baselines3 import ExploreGoPPO

from arch import CNN

class Policy(th.nn.Module):
    def __init__(self, action_space, observation_space, features_dim, net_arch, init='kaiming'):
        super().__init__()
        self.feature_extractor = CNN(observation_space=observation_space, features_dim=features_dim, init_function=init)

        self.policy = []
        in_dim = features_dim
        for dim in net_arch:
            self.policy.append(th.nn.Linear(in_dim, dim))
            self.policy.append(th.nn.ReLU())
            in_dim = dim
        self.policy = th.nn.Sequential(*self.policy)
        self.linear = th.nn.Linear(in_dim, action_space.n)
        # with th.no_grad():
        #     self.linear.weight *= 1/100
        #     if self.linear.bias is not None:
        #         self.linear.bias *= 1/100

    def forward(self, x):
        x = self.feature_extractor(x)
        x = self.policy(x)
        x = self.linear(x)
        return x
    
    def last_hidden_layer(self, x):
        x = self.feature_extractor(x)
        x = self.policy(x)
        return x

def load_data(file_names, data_types):
    data = []
    for t in data_types:
        tmp_data = []
        for fn in file_names:
            with open(f'data/{fn}_{t}.pl', 'rb') as file:
                tmp_data.append(pd.DataFrame(dill.load(file)))
        tmp_data = pd.concat(tmp_data, axis=0)
        data.append(tmp_data)

    return data

def evaluate_teacher(filename, config, env):
    model = ExploreGoPPO.load(filename, env=env)

    teacher_performance = evaluate_agent(model.policy, config, sb_policy=True)
    del model

    return teacher_performance
    
def evaluate_agent(agent, config, sb_policy=False):
    env = gym_wrapper(gym.make('MiniGrid-FourRooms-v1', 
                                render_mode='rgb_array', 
                                agent_pos=config['agent positions'],
                                goal_pos=config['goal positions'],
                                doors_pos=config['topologies'],
                                agent_dir=config['agent directions'], size=19), original_obs=True)

    device = th.device('cuda')
    wins = 0

    for _ in range(len(config['topologies'])):
        obs, _ = env.reset()
        terminated = False
        truncated = False
        while not (terminated or truncated):
            state = th.as_tensor(obs, device=device).unsqueeze(0)
            with th.no_grad():
                # argmax over logits
                if sb_policy:
                    action, _, _ = agent(state, deterministic=True)
                    action.cpu().numpy()
                else:
                    action = agent(state).max(dim=-1)[1].cpu().numpy()
            obs, reward, terminated, truncated, info = env.step(action)

            if terminated:
                wins += 1
    return wins / len(config['topologies'])

def train(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    model.train()
    for batch, (X, y) in enumerate(dataloader):
        X, y = X, y

        # Compute prediction error
        pred = model(X)
        loss = loss_fn(pred, y)

        # Backpropagation
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    loss, current = loss.item(), (batch + 1) * len(X)
    return loss 

def train_bc(dataloader, model, optimizer):
    model.train()
    for batch, (X, y) in enumerate(dataloader):
        X, y = X, y

        # Compute prediction error
        pred = model(X)
        dist = Categorical(logits=pred)
        log_probs = log_softmax(dist.logits, dim=-1)
        loss = nll_loss(log_probs, y)

        # Backpropagation
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    loss, current = loss.item(), (batch + 1) * len(X)
    return loss 

class TorchDataset(Dataset):
    def __init__(self, X, Y):
        self.X = X
        self.Y = Y
        self.size = X.shape[0]

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]
    
class AggregateEnsemble(th.nn.Module):
        def __init__(self, agents):
            super().__init__()
            self.agents = agents

        def forward(self, x):
            mean_output = th.stack([a(x) for a in self.agents], dim=0).mean(dim=0)
            return mean_output
