import os
import math
import pickle
import json
import itertools
import random as rnd
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from collections import namedtuple, deque

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_paths import (
    DISCRETE_MEMORY_SAVE_PATH as MEMORY_SAVE_PATH,
    DISCRETE_POLICY_NET_PATH as POLICY_NET_PATH,
    DISCRETE_STEPS_DONE_PATH as STEPS_DONE_PATH,
    DISCRETE_TARGET_NET_PATH as TARGET_NET_PATH,
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else
    "mps" if torch.backends.mps.is_available() else
    "cpu"
)

Transition = namedtuple('Transition', ('state', 'action', 'next_state', 'reward'))

class ReplayMemory(object):
    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        return rnd.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)
    
    def save(self, filename):
        with open(filename, 'wb') as f:
            pickle.dump(self.memory, f)

    def load(self, filename):
        with open(filename, 'rb') as f:
            self.memory = pickle.load(f)

class DQN(nn.Module):
    def __init__(self, state_size, action_dim):
        super(DQN, self).__init__()
        self.layer1 = nn.Linear(state_size, 128)
        self.layer2 = nn.Linear(128, 128)
        self.layer3 = nn.Linear(128, action_dim)

    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        return self.layer3(x)

# BATCH_SIZE is the number of transitions sampled from the replay buffer
# GAMMA is the discount factor as mentioned in the previous section
# EPS_START is the starting value of epsilon
# EPS_END is the final value of epsilon
# EPS_DECAY controls the rate of exponential decay of epsilon, higher means a slower decay
# TAU is the update rate of the target network
# LR is the learning rate of the ``AdamW`` optimizer
BATCH_SIZE = 64
GAMMA = 0.99
EPS_START = 0.9
EPS_END = 0.05
EPS_DECAY = 1000
TAU = 0.005
LR = 1e-4

# Initialize environment variables
state_size = 4  # current yaw difference, current pitch difference, 
                # distance from arrow to target,
                # distance from arrow to bot,
                # -----y difference between the landed arrow and the target-----

yaw_changes = [0]
pitch_changes = [-15, -10, -7, -5, -3, -2, -1, -0.5, 0, 0.5, 1, 2, 3, 5, 7, 10, 15]
# yaw choices * pitch choices
action_space = list(itertools.product(yaw_changes, pitch_changes))
action_dim = len(action_space)

# Create the network
policy_net = DQN(state_size, action_dim).to(device)
target_net = DQN(state_size, action_dim).to(device)

target_net.load_state_dict(policy_net.state_dict())

optimizer = optim.AdamW(policy_net.parameters(), lr=LR, amsgrad=True)
memory = ReplayMemory(10000)

steps_done = 0

def select_action(state):
    global steps_done
    sample = rnd.random()
    eps_threshold = EPS_END + (EPS_START - EPS_END) * math.exp(-1. * steps_done / EPS_DECAY)
    steps_done += 1
    if sample > eps_threshold:
        with torch.no_grad():
            # t.max(1) will return the largest column value of each row.
            # second column on max result is index of where max element was
            # found, so we pick action with the larger expected reward.
            #action_index = torch.multinomial(F.softmax(policy_net(state), dim=1), num_samples=1).item()
            action_index = policy_net(state).max(1)[1].view(1, 1).item()
            yaw_change, pitch_change = action_space[action_index]
            #print(f"{steps_done}: Using Policy Index {action_index}")# Y: {yaw_change}, P: {pitch_change}")
            return torch.tensor([yaw_change, pitch_change], device=device, dtype=torch.long)
    else:
        yaw_change, pitch_change = rnd.choice(action_space)
        #print(f"{steps_done}: Using Random Action")# Y: {yaw_change}, P: {pitch_change}")
        return torch.tensor([yaw_change, pitch_change], device=device, dtype=torch.long)

def optimize_model():
    if len(memory) < BATCH_SIZE:
        return
    transitions = memory.sample(BATCH_SIZE)
    # Transpose the batch (see https://stackoverflow.com/a/19343/3343043 for
    # detailed explanation). This converts batch-array of Transitions
    # to Transition of batch-arrays.
    batch = Transition(*zip(*transitions))

    # Compute a mask of non-final states and concatenate the batch elements
    # (a final state would've been the one after which simulation ended)
    non_final_mask = torch.tensor(tuple(map(lambda s: s is not None,
                                    batch.next_state)), device=device, dtype=torch.bool)
    non_final_next_states = torch.cat([s for s in batch.next_state if s is not None])
    state_batch = torch.cat(batch.state)
    action_batch = torch.cat([torch.tensor([action_space.index(tuple(action.numpy()))]) 
                              for action in batch.action]).view(-1, 1).to(device)
    reward_batch = torch.tensor(batch.reward, device=device, dtype=torch.float32)

    # Compute Q(s_t, a) - the model computes Q(s_t), then we select the
    # columns of actions taken. These are the actions which would've been taken
    # for each batch state according to policy_net
    state_action_values = policy_net(state_batch).gather(1, action_batch)

    # Compute V(s_{t+1}) for all next states.
    # Expected values of actions for non_final_next_states are computed based
    # on the "older" target_net; selecting their best reward with max(1).values
    # This is merged based on the mask, such that we'll have either the expected
    # state value or 0 in case the state was final.
    next_state_values = torch.zeros(BATCH_SIZE, device=device)
    with torch.no_grad():
        next_state_values[non_final_mask] = target_net(non_final_next_states).max(1).values
    # Compute the expected Q values
    expected_state_action_values = (next_state_values * GAMMA) + reward_batch

    # Compute Huber loss
    criterion = nn.SmoothL1Loss()
    loss = criterion(state_action_values, expected_state_action_values.unsqueeze(1))

    # Optimize the model
    optimizer.zero_grad()
    loss.backward()
    # In-place gradient clipping
    torch.nn.utils.clip_grad_value_(policy_net.parameters(), 100)
    optimizer.step()

def save_rl_info():
    global memory
    global steps_done
    torch.save(policy_net.state_dict(), POLICY_NET_PATH)
    torch.save(target_net.state_dict(), TARGET_NET_PATH)
    memory.save(MEMORY_SAVE_PATH)
    info = {"steps_done": steps_done}
    with open(STEPS_DONE_PATH, 'w') as f:
        json.dump(info, f)

def load_rl_info():
    global memory
    global steps_done
    if os.path.exists(POLICY_NET_PATH):
        policy_net.load_state_dict(torch.load(POLICY_NET_PATH))
        print("Loaded in previous policy net data")
    else:
        print("No previous policy data exists")
    if os.path.exists(TARGET_NET_PATH):
        target_net.load_state_dict(torch.load(TARGET_NET_PATH))
        print("Loaded in previous target net data")
    else:
        print("No previous target data exists")
    if os.path.exists(MEMORY_SAVE_PATH):
        memory.load(MEMORY_SAVE_PATH)
        print("Loaded in previous memory data")
        print(f"Memory has a length of: {len(memory)}")
    else:
        print("No previous memory data exists")
    if os.path.exists(STEPS_DONE_PATH) and os.path.getsize(STEPS_DONE_PATH) > 0:
        with open(STEPS_DONE_PATH, 'r') as f:
            info = json.load(f)
            steps_done = info["steps_done"]
        print(f"Resuming with {steps_done} steps done")
    else:
        print("No previous steps done info")
