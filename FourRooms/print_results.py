import numpy as np
import dill
import pandas as pd
from utils import load_data
from scipy.stats import bootstrap

seeds = [0]
data_types = ['teacher_distillation', 'mixed_distillation', 'explore_go_distillation', 'teacher_BC', 'mixed_BC', 'explore_go_BC']

train, test = load_data(['ppo'], ['train', 'test'])

CI_test = bootstrap((np.array(test['winrate']),), np.mean, confidence_level=0.95).confidence_interval
CI_train = bootstrap((np.array(train['winrate']),), np.mean, confidence_level=0.95).confidence_interval
print(f'Original, train: {train["winrate"].mean()} +- {train["winrate"].std()}, CI: [{CI_train.low}, {CI_train.high}],         test: {test["winrate"].mean()} +- {test["winrate"].std()}, CI: [{CI_test.low}, {CI_test.high}]')


for data_type in data_types:
	print('----------------------------------------------------------------------------------')
	print(data_type + ":")
	print('----------------------------------------------------------------------------------')
	with open(f"data/{data_type}.pl", 'rb') as file:
		data = dill.load(file)

	df = pd.DataFrame(data)
	df_single = df[df['method'] == "Single"]
	CI_train = bootstrap((np.array(df_single['train']),), np.mean, confidence_level=0.95).confidence_interval
	CI_test = bootstrap((np.array(df_single['test']),), np.mean, confidence_level=0.95).confidence_interval
	print(f"N=1, train: {df_single['train'].mean()} +- {df_single['train'].std()}, CI: [{CI_train.low}, {CI_train.high}],        test: {df_single['test'].mean()} +- {df_single['test'].std()}, CI: [{CI_test.low}, {CI_test.high}]")

	df_ensemble = df[df['method'] == "Ensemble"]
	CI_train = bootstrap((np.array(df_ensemble['train']),), np.mean, confidence_level=0.95).confidence_interval
	CI_test = bootstrap((np.array(df_ensemble['test']),), np.mean, confidence_level=0.95).confidence_interval
	print(f"N=10, train: {df_ensemble['train'].mean()} +- {df_ensemble['train'].std()}, CI: [{CI_train.low}, {CI_train.high}],         test: {df_ensemble['test'].mean()} +- {df_ensemble['test'].std()}, CI: [{CI_test.low}, {CI_test.high}]")

