import gymnasium as gym
from four_room.env import FourRoomsEnv
from four_room.wrappers import gym_wrapper
gym.register('MiniGrid-FourRooms-v1', FourRoomsEnv)

import dill

from utils import evaluate_teacher

seeds = [0]

for context_set in ['train', 'validation', 'test']:
	with open(f'config/{context_set}.pl', 'rb') as file:
		config = dill.load(file)    

	seed_data = []
	performance = []
	for seed in seeds:
		env = gym_wrapper(gym.make('MiniGrid-FourRooms-v1', 
							render_mode='rgb_array', 
							agent_pos=config['agent positions'],
							goal_pos=config['goal positions'],
							doors_pos=config['topologies'],
							agent_dir=config['agent directions'], size=19), original_obs=True)

		#teacher_file = "<path-to-teacher>"
		teacher_file = "/home/max/Documents/webdrive/work_in_progress/fr_logs/PPO/50_42/rl_model_8000000_steps"
		teacher_performance = evaluate_teacher(teacher_file, config, env)
		seed_data.append(seed)
		performance.append(teacher_performance)

	data = {'version': seed_data, 'winrate': performance}

	with open(f'data/ppo_{context_set}.pl', 'wb') as file:
		dill.dump(data, file)
