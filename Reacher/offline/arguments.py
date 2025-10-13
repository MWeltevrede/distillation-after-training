# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import argparse
from utils.utils import str2bool

parser = argparse.ArgumentParser(description="Train offline agents")
parser.add_argument("--dataset", type=str, default="datasets", help="Path to dataset")
parser.add_argument("--dataset_size", type=int, default=1000, help="Size of dataset")
parser.add_argument("--wandb_tags", type=str, nargs='+', default='Reacher', help="wandb tags")

# Model
parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
parser.add_argument("--batch_size", type=int, default=6, help="Batch size")
parser.add_argument("--epochs", type=int, default=500, help="Number of epochs")
parser.add_argument("--hidden_size", type=int, default=32, help="Size of hidden layers")
parser.add_argument("--save_path", type=str, default="models/", help="Path to save model")
parser.add_argument("--deterministic", type=str2bool, default=False, help="Sample actions deterministically")
parser.add_argument("--xpid", type=str, default='reacher', help="experiment name")
parser.add_argument("--eval_eps", type=float, default=0, help="epsilon for evaluation")
parser.add_argument("--channels", nargs='+', type=int, default=64, help="the hidden layer sizes of the fully connected network")
parser.add_argument("--activation", type=str, default='relu', help="What activation function to use in the neural network")
parser.add_argument("--ensemble_size", type=int, default=1, help="size of the ensemble")

# Environment
parser.add_argument("--env_name", type=str, default="reacher_base_c4", help="Name of environment")
parser.add_argument("--seed", type=int, default=0, help="experiment seed")
parser.add_argument("--eval_freq", type=int, default=20, help="frequency for eval")
parser.add_argument("--ckpt_freq", type=int, default=500, help="frequency for checkpointing")

