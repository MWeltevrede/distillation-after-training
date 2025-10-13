# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn

import gym

def eval_agent(
	agent: nn.Module,
	device,
	tasks,
	eval_eps=0.001,
	env_kwargs={},
):
	env = gym.make('ReacherCMDP-v0', tasks=tasks, **env_kwargs)

	num_episodes = 100 if len(tasks) == 0 else len(tasks)
	eval_episode_rewards = []
	eval_episode_len = []
	agent.eval()
	for _ in range(num_episodes):
		obs = env.reset()
		done = False
		episode_reward = 0
		episode_len = 0
		while not done:
			obs = torch.from_numpy(obs).float().to(device)
			if len(obs.shape) == 1:
				# add batch dimension
				obs = obs.unsqueeze(0)
			action = agent.eval_step(obs, eps=eval_eps)
			# using numpy, if action is of shape [1,1] then convert it to [1]
			if len(action.shape) == 2:
				action = action[0]
			obs, reward, done, _ = env.step(action)
			episode_len += 1
			episode_reward += reward
		eval_episode_rewards.append(episode_reward)
		eval_episode_len.append(episode_len)
	mean_eval_episode_reward = sum(eval_episode_rewards) / len(eval_episode_rewards)
	mean_eval_episode_len = sum(eval_episode_len) / len(eval_episode_len)
	return mean_eval_episode_reward, mean_eval_episode_len
