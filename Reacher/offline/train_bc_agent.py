# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import time
import json
import dill
import csv

import torch
from torch.utils.data import DataLoader
import numpy as np

import wandb
from offline.agents.bc_n import BehavioralCloningEnsemble
from offline.arguments import parser
from offline.dataloader import OfflineDataset
from offline.test_bc_agent import eval_agent
from utils.filewriter import FileWriter
from utils.utils import set_seed

from gym.envs.registration import register
import gym
register(
	 id="ReacherCMDP-v0",
	 entry_point="reacher_env:ReacherCMDP",
)

args = parser.parse_args()
print(args)

# CUDA for PyTorch
use_cuda = torch.cuda.is_available()
device = torch.device("cuda:0" if use_cuda else "cpu")
torch.backends.cudnn.benchmark = True

set_seed(args.seed)

if args.xpid is None:
	args.xpid = "lr-%s" % time.strftime("%Y%m%d-%H%M%S")

# Setup wandb and offline logging
with open("wandb_info.txt") as file:
	lines = [line.rstrip() for line in file]
	# os.environ["WANDB_BASE_URL"] = lines[0]
	os.environ["WANDB_API_KEY"] = lines[1]
	os.environ["WANDB_START_METHOD"] = "thread"
	wandb_group = args.xpid[:-2][:126]  # '-'.join(args.xpid.split('-')[:-2])[:120]
	wandb_project = "EnsembleDistillation"
	wandb.init(project=wandb_project, entity=lines[2], config=args, name=args.xpid, group=wandb_group, tags=[args.env_name, *args.wandb_tags])

log_dir = os.path.expandvars(os.path.expanduser(os.path.join(args.save_path, args.env_name)))
filewriter = FileWriter(xpid=args.xpid, xp_args=args.__dict__, rootdir=log_dir)
filewriter.final_test_eval_fieldnames = ["final_test_ret", "final_train_ret", "final_val_ret", "final_total_variation"]
filewriter._finaltestwriter = csv.DictWriter(filewriter._finaltestfile, fieldnames=filewriter.final_test_eval_fieldnames)
filewriter._finaltestwriter.writeheader()


def log_stats(stats):
	filewriter.log(stats)
	wandb.log(stats)

set_id = -1
rotational_inv_taskset = None
if args.env_name == "reacher_base_c2":
	# C2 Rotations
	train_tasks = [(45,-45,0), (45,-45,180)]
	# Random testing rotations
	test_tasks = [(45,-45,-9), (45,-45,13), (45,-45,71), (45,-45,102), (45,-45,158), (45,-45,199), (45,-45,247), (45,-45,335)]
	with open('datasets/rot_invariance_c4.pl', 'rb') as file:
		rotational_inv_taskset = dill.load(file)
elif args.env_name == "reacher_base_c4":
	# C4 Rotations
	train_tasks = [(45,-45,0), (45,-45,90), (45,-45,180), (45,-45,270)]
	# Random testing rotations
	test_tasks = [(45,-45,-9), (45,-45,13), (45,-45,71), (45,-45,102), (45,-45,158), (45,-45,199), (45,-45,247), (45,-45,335)]
	with open('datasets/rot_invariance_c4.pl', 'rb') as file:
		rotational_inv_taskset = dill.load(file)
elif args.env_name == "reacher_base_c8":
	# C8 Rotations
	train_tasks = [(45,-45,0), (45,-45,45), (45,-45,90), (45,-45,135), (45,-45,180), (45,-45,225), (45,-45,270), (45,-45,315)]
	# Random testing rotations
	test_tasks = [(45,-45,-9), (45,-45,13), (45,-45,71), (45,-45,102), (45,-45,158), (45,-45,199), (45,-45,247), (45,-45,335)]
	with open('datasets/rot_invariance_c4.pl', 'rb') as file:
		rotational_inv_taskset = dill.load(file)
else:
	set_id = int(args.xpid.split('_')[-1])
	with open(f'datasets/task_sets_{set_id}.json', 'r') as file:
		tasks_dict = json.load(file)
	with open('datasets/rot_invariance_base.pl', 'rb') as file:
		rotational_inv_taskset = dill.load(file)
	
	
	if "da" in args.env_name:
		train_tasks = tasks_dict['base + da']
	elif "random" in args.env_name:
		train_tasks = tasks_dict['base + random']
	else:
		train_tasks = tasks_dict['base']
	test_tasks = []

# Load dataset
pin_dataloader_memory = True
extra_config = None
if not set_id == -1:
	dataset = OfflineDataset(
		capacity=args.dataset_size, episodes_dir_path=os.path.join(args.dataset, args.env_name + f'_{set_id}')
	)
else:
	dataset = OfflineDataset(
		capacity=args.dataset_size, episodes_dir_path=os.path.join(args.dataset, args.env_name)
	)
dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, pin_memory=pin_dataloader_memory) #, num_workers=8)

print("Dataset Loaded!")

## create env
env_kwargs = {}
env = gym.make('ReacherCMDP-v0', tasks=train_tasks)

curr_epochs = 0
last_logged_update_count_at_restart = -1

# Initialize agent
agent = BehavioralCloningEnsemble(env.observation_space, env.action_space, args.lr, ensemble_size=args.ensemble_size, hidden_size=args.hidden_size, channels=args.channels, activation=args.activation)
agent.set_device(device)
print("Model Created!")

# Train agent
for epoch in range(curr_epochs, args.epochs):
	agent.train()
	epoch_loss = 0
	epoch_start_time = time.time()
	for observations, actions, rewards, next_observations, dones in dataloader:
		if len(actions.shape) == 1:
			actions = actions.unsqueeze(dim=1)
		if len(rewards.shape) == 1:
			rewards = rewards.unsqueeze(dim=1)
		if len(dones.shape) == 1:
			dones = dones.unsqueeze(dim=1)
		observations, actions, rewards, next_observations, dones = (
			observations.to(device),
			actions.to(device),
			rewards.to(device),
			next_observations.to(device),
			dones.to(device),
		)
		stats_dict = agent.train_step(
			observations.float(), actions, rewards.float(), next_observations.float(), dones.float()
		)
		epoch_loss += stats_dict["loss"]
	epoch_end_time = time.time()

	# evaluate the agent
	if epoch % args.eval_freq == 0:
		inf_start_time = time.time()
		test_mean_perf, test_mean_len = eval_agent(
			agent,
			device,
			test_tasks,
			eval_eps=args.eval_eps,
			env_kwargs=env_kwargs
		)
		train_mean_perf, train_mean_len = eval_agent(
			agent,
			device,
			train_tasks,
			eval_eps=args.eval_eps,
			env_kwargs=env_kwargs
		)
		inf_end_time = time.time()

		print(
			f"Epoch: {epoch + 1} | Loss: {epoch_loss / len(dataloader)} | Time: {epoch_end_time - epoch_start_time} \
				| Train Returns (mean): {train_mean_perf} | Test Returns (mean): {test_mean_perf}"
		)

		print(epoch+1)
		if (epoch+1) > last_logged_update_count_at_restart:
			stats_dict.update(
				{
					"epoch": epoch + 1,
					"train_loss": epoch_loss / len(dataloader),
					"epoch_time": epoch_end_time - epoch_start_time,
					"inf_time": inf_end_time - inf_start_time,
					"train_rets_mean": train_mean_perf,
					"train_len_mean": train_mean_len,
					"test_rets_mean": test_mean_perf,
					"test_len_mean": test_mean_len
				}
			)
			log_stats(stats_dict)

	# Save agent and number of epochs
	if (epoch+1) % args.ckpt_freq == 0:
		curr_epochs = epoch + 1
		agent.save(num_epochs=curr_epochs, path=os.path.join(args.save_path, args.env_name, args.xpid, "model.pt"))
		agent.save(num_epochs=curr_epochs, path=os.path.join(args.save_path, args.env_name, args.xpid, f"model_{epoch}.pt"))
				
test_mean_perf, test_mean_len = eval_agent(agent, device, test_tasks, eval_eps=args.eval_eps, env_kwargs=env_kwargs)
train_mean_perf, train_mean_len = eval_agent(agent, device, train_tasks, eval_eps=args.eval_eps, env_kwargs=env_kwargs)

# Evaluate rotational invariance
if "reacher_base_c" in args.env_name:
	obs = []
	env = gym.make('ReacherCMDP-v0', tasks=rotational_inv_taskset)
	for _ in range(len(rotational_inv_taskset)):
		obs.append(env.reset())
	obs = np.array(obs)
	obs = torch.as_tensor(obs, device=device)
	with torch.no_grad():
		output = agent.eval_step(obs, eps=0)
	total_variation = np.trace(np.cov(output, rowvar=False))
else:
	total_variation = []
	for tasksets in rotational_inv_taskset:
		obs = []
		env = gym.make('ReacherCMDP-v0', tasks=tasksets)
		for _ in range(len(tasksets)):
			obs.append(env.reset())
		obs = np.array(obs)
		obs = torch.as_tensor(obs, device=device)
		with torch.no_grad():
			output = agent.eval_step(obs, eps=0)
		total_variation.append(np.trace(np.cov(output, rowvar=False)))
	total_variation = np.mean(total_variation)

wandb.log({"final_total_variation": total_variation, "final_test_ret": test_mean_perf, "final_test_len": test_mean_len, "final_train_ret": train_mean_perf, "final_train_len": train_mean_len}, step=(epoch + 1))
filewriter.log_final_test_eval({
		'final_test_ret': test_mean_perf,
		'final_train_ret': train_mean_perf,
		'final_total_variation': total_variation
	})

agent.save(num_epochs=args.epochs, path=os.path.join(args.save_path, args.env_name, args.xpid, "final_model.pt"))
