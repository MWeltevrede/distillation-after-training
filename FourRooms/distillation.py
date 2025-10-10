import gymnasium as gym
from four_room.env import FourRoomsEnv
from four_room.wrappers import gym_wrapper
gym.register('MiniGrid-FourRooms-v1', FourRoomsEnv)

import torch as th
from torch.utils.data import DataLoader
import dill
import numpy as np
import time
import os
import argparse

from utils import Policy, train, TorchDataset

parser = argparse.ArgumentParser()
parser.add_argument("--seeds", nargs='+', type=int, default=0, help="Provide the seeds for the agents to be trained")
parser.add_argument("--buffer", type=str, choices=['teacher', 'explore_go', 'mixed'])
parser.add_argument("--ensemble_size", type=int, default=10)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--batch_size", type=int, default=64)
parser.add_argument("--epochs", type=int, default=100)
parser.add_argument("--init", type=str, default='kaiming')

args = parser.parse_args()

batch_size = args.batch_size
lr = args.lr
epochs = args.epochs
device = th.device('cuda')
ensemble_size = args.ensemble_size

with open(f'config/train.pl', 'rb') as file:
	train_config = dill.load(file)
with open(f'config/validation.pl', 'rb') as file:
	validation_config = dill.load(file)  

for seed in args.seeds:
	save_name = f'{args.buffer}_distillation'

	with open(f'models/dataset_{args.buffer}_s{seed}.pl', 'rb') as file:
		dataset = dill.load(file)
		dataset['observations'] = dataset['observations'].astype(np.float32)

	os.makedirs(f'models/ensemble_{save_name}_s{seed}', exist_ok=True)

	train_dataset = TorchDataset(th.as_tensor(dataset['observations'], device=device), th.softmax(th.as_tensor(dataset['log_probs'], device=device), dim=-1))
	train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

	env = gym_wrapper(gym.make('MiniGrid-FourRooms-v1', 
				render_mode='rgb_array', 
				agent_pos=train_config['agent positions'],
				goal_pos=train_config['goal positions'],
				doors_pos=train_config['topologies'],
				agent_dir=train_config['agent directions'], size=19), original_obs=True)

	for e_i in range(ensemble_size):
		t0 = time.time()
		# create a model
		model = Policy(env.action_space, env.observation_space, 512, [256], init=args.init) 
		model.to(device=device)

		optimizer = th.optim.Adam(model.parameters(), lr=lr)
		criterion = th.nn.MSELoss()

		for t in range(epochs):
			train_loss = train(train_dataloader, model, criterion, optimizer)
			if t % 10 == 0:
				print(f'Epoch {t} in {time.time() - t0}s')
		print(f"Done in {time.time() - t0}s!")
		th.save(model.state_dict(), f'models/ensemble_{save_name}_s{seed}/model_{e_i}.pt')

	del model
	del dataset