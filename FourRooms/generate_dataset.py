import gymnasium as gym
from four_room.env import FourRoomsEnv
from four_room.wrappers import gym_wrapper

import torch as th
import dill
import numpy as np
import time

gym.register('MiniGrid-FourRooms-v1', FourRoomsEnv)

from stable_baselines3 import ExploreGoPPO

dataset_size = 500_000
max_pure_expl_step = 50

#for seed in range(0, 20):
for seed in range(0, 1):
	#file_name = "<path-to-PPO+Explore-Go-teacher>"
	file_name = "/home/max/Documents/webdrive/work_in_progress/fr_logs/PPO/50_42/rl_model_8000000_steps"

	with open(f'config/train.pl', 'rb') as file:
		test_config = dill.load(file)
	num_test_configurations = len(test_config['topologies'])

	env = gym_wrapper(gym.make('MiniGrid-FourRooms-v1', 
									render_mode='rgb_array', 
									agent_pos=test_config['agent positions'],
									goal_pos=test_config['goal positions'],
									doors_pos=test_config['topologies'],
									agent_dir=test_config['agent directions'], size=19), original_obs=True)

	model = ExploreGoPPO.load(file_name, env=env)

	###
	### Explore-Go dataset
	###
	t0 = time.time()
	dataset = {
		'observations': [],
		'log_probs': [],
	}
	steps_collected = 0
	obs, _ = env.reset()
	episode_step = 0
	pure_steps_this_ep = np.random.randint(0, max_pure_expl_step+1)
	while steps_collected < dataset_size:
			# retrieve your action here
			# action = env.action_space.sample() # for example, just sample a random action
			state = th.as_tensor(obs, device='cuda').unsqueeze(0)
			if episode_step < pure_steps_this_ep:
				action, _, _ = model.pure_agent.policy(state)
			else:
				action, _, _ = model.policy(state, deterministic=False)

			next_obs, reward, terminated, truncated, info = env.step(action)
			done = terminated or truncated

			if episode_step >= pure_steps_this_ep:
				dataset['observations'].append(obs)

				features = model.policy.extract_features(state)
				if model.policy.share_features_extractor:
					latent_pi, latent_vf = model.policy.mlp_extractor(features)
				else:
					pi_features, vf_features = features
					latent_pi = model.policy.mlp_extractor.forward_actor(pi_features)
					latent_vf = model.policy.mlp_extractor.forward_critic(vf_features)
				# Evaluate the values for the given observations
				distribution = model.policy._get_action_dist_from_latent(latent_pi)
				dataset['log_probs'].append(distribution.log_prob(th.arange(env.action_space.n, device=state.device)).detach().cpu().numpy())
				steps_collected += 1

			obs = next_obs
			episode_step += 1
			if done:
				obs, _ = env.reset()
				episode_step = 0
				pure_steps_this_ep = np.random.randint(0, max_pure_expl_step)

	dataset['observations'] = np.array(dataset['observations']).astype(np.uint8)
	dataset['log_probs'] = np.array(dataset['log_probs'])

	print(f"Finished Explore-Go dataset in {time.time() - t0}s")

	with open(f'models/dataset_explore_go_s{seed}.pl', 'wb') as file:
		dill.dump(dataset, file)


	###
	### Teacher dataset
	###

	t0 = time.time()
	dataset = {
		'observations': [],
		'log_probs': [],
	}
	num_collected = 0
	obs, _ = env.reset()
	collected_limit = dataset_size
	while num_collected < collected_limit:
		# retrieve your action here
		# action = env.action_space.sample() # for example, just sample a random action
		state = th.as_tensor(obs, device='cuda').unsqueeze(0)
		action, _, _ = model.policy(state, deterministic=False)

		next_obs, reward, terminated, truncated, info = env.step(action)
		done = terminated or truncated

		dataset['observations'].append(obs)

		features = model.policy.extract_features(state)
		if model.policy.share_features_extractor:
			latent_pi, latent_vf = model.policy.mlp_extractor(features)
		else:
			pi_features, vf_features = features
			latent_pi = model.policy.mlp_extractor.forward_actor(pi_features)
			latent_vf = model.policy.mlp_extractor.forward_critic(vf_features)
		# Evaluate the values for the given observations
		distribution = model.policy._get_action_dist_from_latent(latent_pi)
		dataset['log_probs'].append(distribution.log_prob(th.arange(env.action_space.n, device=state.device)).detach().cpu().numpy())
		num_collected += 1

		obs = next_obs
		if done:
			obs, _ = env.reset()

	dataset['observations'] = np.array(dataset['observations']).astype(np.uint8)
	dataset['log_probs'] = np.array(dataset['log_probs'])

	print(f"Finished optimal dataset in {time.time() - t0}s")
	print(f"Optimal dataset has {dataset['observations'].shape[0]} steps")


	fname = 'models/dataset_teacher'
	with open(f'{fname}_s{seed}.pl', 'wb') as file:
		dill.dump(dataset, file)



	###
	### Combined Pure Exploration + Original Dataset
	###
	t0 = time.time()
	dataset = {
		'observations': [],
		'log_probs': [],
	}
	steps_collected = 0
	obs, _ = env.reset()
	while steps_collected < (dataset_size // 2):
			# retrieve your action here
			# action = env.action_space.sample() # for example, just sample a random action
			state = th.as_tensor(obs, device='cuda').unsqueeze(0)
			action, _, _ = model.pure_agent.policy(state)

			next_obs, reward, terminated, truncated, info = env.step(action)
			done = terminated or truncated

			dataset['observations'].append(obs)

			features = model.policy.extract_features(state)
			if model.policy.share_features_extractor:
				latent_pi, latent_vf = model.policy.mlp_extractor(features)
			else:
				pi_features, vf_features = features
				latent_pi = model.policy.mlp_extractor.forward_actor(pi_features)
				latent_vf = model.policy.mlp_extractor.forward_critic(vf_features)
			# Evaluate the values for the given observations
			distribution = model.policy._get_action_dist_from_latent(latent_pi)
			dataset['log_probs'].append(distribution.log_prob(th.arange(env.action_space.n, device=state.device)).detach().cpu().numpy())
			steps_collected += 1

			obs = next_obs
			if done:
				obs, _ = env.reset()


	num_collected = 0
	obs, _ = env.reset()
	collected_limit = dataset_size // 2
	while num_collected < collected_limit:
		# retrieve your action here
		# action = env.action_space.sample() # for example, just sample a random action
		state = th.as_tensor(obs, device='cuda').unsqueeze(0)
		action, _, _ = model.policy(state, deterministic=False)

		next_obs, reward, terminated, truncated, info = env.step(action)
		done = terminated or truncated

		dataset['observations'].append(obs)

		features = model.policy.extract_features(state)
		if model.policy.share_features_extractor:
			latent_pi, latent_vf = model.policy.mlp_extractor(features)
		else:
			pi_features, vf_features = features
			latent_pi = model.policy.mlp_extractor.forward_actor(pi_features)
			latent_vf = model.policy.mlp_extractor.forward_critic(vf_features)
		# Evaluate the values for the given observations
		distribution = model.policy._get_action_dist_from_latent(latent_pi)
		dataset['log_probs'].append(distribution.log_prob(th.arange(env.action_space.n, device=state.device)).detach().cpu().numpy())
		num_collected += 1

		obs = next_obs
		if done:
			obs, _ = env.reset()

	dataset['observations'] = np.array(dataset['observations']).astype(np.uint8)
	dataset['log_probs'] = np.array(dataset['log_probs'])

	print(f"Finished dataset in {time.time() - t0}s")
	print(f"Dataset has {dataset['observations'].shape[0]} steps")


	fname = 'models/dataset_mixed'
	with open(f'{fname}_s{seed}.pl', 'wb') as file:
		dill.dump(dataset, file)



	###
	### Combined Pure Exploration + Original Dataset for BC
	###
	t0 = time.time()
	dataset = {
		'observations': [],
		'actions': [],
	}
	steps_collected = 0
	obs, _ = env.reset()
	while steps_collected < (dataset_size // 2):
			# retrieve your action here
			# action = env.action_space.sample() # for example, just sample a random action
			state = th.as_tensor(obs, device='cuda').unsqueeze(0)
			action, _, _ = model.pure_agent.policy(state)

			next_obs, reward, terminated, truncated, info = env.step(action)
			done = terminated or truncated

			dataset['observations'].append(obs)
			dataset['actions'].append(action.item())
			steps_collected += 1

			obs = next_obs
			if done:
				obs, _ = env.reset()


	num_collected = 0
	obs, _ = env.reset()
	collected_limit = dataset_size // 2
	while num_collected < collected_limit:
		# retrieve your action here
		# action = env.action_space.sample() # for example, just sample a random action
		state = th.as_tensor(obs, device='cuda').unsqueeze(0)
		action, _, _ = model.policy(state, deterministic=False)

		next_obs, reward, terminated, truncated, info = env.step(action)
		done = terminated or truncated

		dataset['observations'].append(obs)
		dataset['actions'].append(action.item())
		num_collected += 1

		obs = next_obs
		if done:
			obs, _ = env.reset()

	dataset['observations'] = np.array(dataset['observations']).astype(np.uint8)
	dataset['actions'] = np.array(dataset['actions'])

	print(f"Finished dataset in {time.time() - t0}s")
	print(f"Dataset has {dataset['observations'].shape[0]} steps")


	fname = 'models/dataset_mixed_BC'
	with open(f'{fname}_s{seed}.pl', 'wb') as file:
		dill.dump(dataset, file)
