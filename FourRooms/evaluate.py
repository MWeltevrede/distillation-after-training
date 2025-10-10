import os
import torch as th

import dill

from utils import AggregateEnsemble, evaluate_agent, Policy

import gymnasium as gym
from four_room.env import FourRoomsEnv
from four_room.wrappers import gym_wrapper
gym.register('MiniGrid-FourRooms-v1', FourRoomsEnv)

seeds = [0]
data_types = ['teacher_distillation', 'mixed_distillation', 'explore_go_distillation', 'teacher_BC', 'mixed_BC', 'explore_go_BC']

with open(f'config/train.pl', 'rb') as file:
    train_config = dill.load(file)   
with open(f'config/test.pl', 'rb') as file:
    test_config = dill.load(file)    


for data_type in data_types:
	env = gym_wrapper(gym.make('MiniGrid-FourRooms-v1', 
					render_mode='rgb_array', 
					agent_pos=train_config['agent positions'],
					goal_pos=train_config['goal positions'],
					doors_pos=train_config['topologies'],
					agent_dir=train_config['agent directions'], size=19), original_obs=True)

	seed_data = []
	test_performance_list = []
	train_performance_list = []
	method_type = []
	for seed in seeds:
		dir_name = f'ensemble_{data_type}_s{seed}'

		agent_ensemble = []
		directory = os.fsencode('models/' + dir_name)
		for file in os.listdir(directory):
			filename = os.fsdecode(file)
			model = Policy(env.action_space, env.observation_space, 512, [256], init='kaiming') 
			model.to(device=th.device('cuda'))
			cp = th.load('models/' + dir_name + '/' + filename)
			model.load_state_dict(cp)

			train_performance = evaluate_agent(model, train_config)
			test_performance = evaluate_agent(model, test_config)
			seed_data.append(seed)
			train_performance_list.append(train_performance)
			test_performance_list.append(test_performance)
			method_type.append('Single')

			agent_ensemble.append(model)


		ensemble = AggregateEnsemble(agent_ensemble)
		train_performance = evaluate_agent(ensemble, train_config)
		test_performance = evaluate_agent(ensemble, test_config)
		seed_data.append(seed)
		train_performance_list.append(train_performance)
		test_performance_list.append(test_performance)
		method_type.append('Ensemble')

		del agent_ensemble

	data = {'version': seed_data, 'test': test_performance_list, 'train': train_performance_list, 'method': method_type}

	with open(f'data/{data_type}.pl', 'wb') as file:
		dill.dump(data, file)



