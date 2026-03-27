import math
import random
import pickle
import numpy as np
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from collections import namedtuple, deque

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_paths import MEMORY_SAVE_PATH, POLICY_NET_PATH, TARGET_NET_PATH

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
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)
    
    def save(self, filename):
        with open(filename, 'wb') as f:
            pickle.dump(self.memory, f)

    def load(self, filename):
        with open(filename, 'rb') as f:
            self.memory = pickle.load(f)
    
class DQN(nn.Module):
    def __init__(self, action_size):
        super(DQN, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=5, stride=2)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, stride=2)
        self.bn2 = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, 32, kernel_size=5, stride=2)
        self.bn3 = nn.BatchNorm2d(32)

        def conv2d_size_out(size, kernel_size=5, stride=2):
            return (size - (kernel_size - 1) - 1) // stride + 1

        convw = conv2d_size_out(conv2d_size_out(conv2d_size_out(256)))
        convh = conv2d_size_out(conv2d_size_out(conv2d_size_out(256)))
        self.linear_input_size = convw * convh * 32
        self.head = nn.Linear(self.linear_input_size, action_size)

        self.fc1 = nn.Linear(self.linear_input_size, self.linear_input_size)

    def forward(self, x):
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        x = torch.relu(self.bn3(self.conv3(x)))
        x = x.view(-1, self.linear_input_size)
        x = torch.relu(self.fc1(x))
        return torch.atan(self.head(x))*(180/math.pi)

BATCH_SIZE = 128
GAMMA = 0.99
EPS_START = 0.0
EPS_END = 0.05
EPS_DECAY = 1000
TAU = 0.001
LR = 1e-4

TARGET_UPDATE = 24

# Initialize environment variables
action_size = 2  # Change in yaw and pitch

# Create the network
policy_net = DQN(action_size)
target_net = DQN(action_size)

target_net.load_state_dict(policy_net.state_dict())
target_net.eval()

#optimizer = optim.AdamW(policy_net.parameters(), lr=LR, amsgrad=True)
optimizer = optim.AdamW(list(policy_net.parameters()) + list(target_net.parameters()), lr=LR, amsgrad=True)
memory = ReplayMemory(10000)

steps_done = 0

MAX_YAW_INCREMENT = 90
MAX_PITCH_INCREMENT = 90

def select_action(state, current_pitch):
    global steps_done
    eps_threshold = EPS_END + (EPS_START - EPS_END) * math.exp(-1. * steps_done / EPS_DECAY)
    steps_done += 1
    action = None
    if random.random() > eps_threshold:
        with torch.no_grad():
            print(f"{steps_done}: Using Policy")
            action_values = policy_net(state).cpu().numpy()
            print(action_values)
            action_values = np.clip(action_values.squeeze(), [-MAX_YAW_INCREMENT, -MAX_PITCH_INCREMENT], [MAX_YAW_INCREMENT, MAX_PITCH_INCREMENT])
            action = torch.tensor(action_values, device=device)
            #return torch.tensor(action_values, device=device)
    else:
        print(f"{steps_done}: Using Random Values")
        yaw_increment = np.random.uniform(-MAX_YAW_INCREMENT, MAX_YAW_INCREMENT)
        pitch_increment = np.random.uniform(-MAX_PITCH_INCREMENT, MAX_PITCH_INCREMENT)
        if pitch_increment < 0 and current_pitch < -80:
            pitch_increment = -1 * pitch_increment
        elif pitch_increment > 0 and current_pitch > 80:
            pitch_increment = -1 * pitch_increment
        action = torch.tensor([yaw_increment, pitch_increment], dtype=torch.float32).to(device)
        #action = np.array([yaw_increment, pitch_increment])
        #return np.array([yaw_increment, pitch_increment])
    
    #action = torch.tensor(action, dtype=torch.float32).to(device)
    #print(action)
    return action.clone().detach().to(device)

def optimize_model():
    global memory
    if len(memory) < BATCH_SIZE:
        return
    transitions = memory.sample(BATCH_SIZE)
    # Transpose the batch (see https://stackoverflow.com/a/19343/3343043 for
    # detailed explanation). This converts batch-array of Transitions
    # to Transition of batch-arrays.
    batch = Transition(*zip(*transitions))

    # Compute a mask of non-final states and concatenate the batch elements
    # (a final state would've been the one after which simulation ended)
    non_final_mask = torch.tensor(tuple(map(lambda s: s is not None, batch.next_state)), device=device, dtype=torch.bool)
    non_final_next_states = torch.cat([s for s in batch.next_state if s is not None])
    
    state_batch = torch.cat(batch.state)
    action_batch = torch.stack(batch.action)
    reward_batch = torch.cat(batch.reward)

    # Compute the state_action_values directly as continuous action values

    #state_action_values = policy_net(state_batch)
    #state_action_values = action_batch
    state_action_values = policy_net(state_batch)
    #state_action_values = policy_net(state_batch).gather(1, action_batch.unsqueeze(-1))
    
    # Compute V(s_{t+1}) for all next states
    next_state_values = torch.zeros(BATCH_SIZE, device=device)
    with torch.no_grad():
        next_state_values[non_final_mask] = target_net(non_final_next_states).max(1).values

    #next_state_values = torch.zeros(BATCH_SIZE, device=device)
    #with torch.no_grad():
    #    next_state_values[non_final_mask] = target_net(non_final_next_states).max(1)[0]

    # Compute the expected Q values
    expected_state_action_values = (next_state_values * GAMMA) + reward_batch

    # Repeat the expected_state_action_values to match the shape of state_action_values
    expected_state_action_values = expected_state_action_values.unsqueeze(1).repeat(1, 2)

    # Compute loss
    criterion = nn.MSELoss()
    loss = criterion(state_action_values, expected_state_action_values)

    # Optimize the model
    optimizer.zero_grad()
    loss.backward()
    # In-place gradient clipping
    torch.nn.utils.clip_grad_value_(policy_net.parameters(), 90) # changed to 10 from 100
    optimizer.step()

    #if steps_done % TARGET_UPDATE == 0:
    #    print("Loading policy state dict into target net")
    #    target_net.load_state_dict(policy_net.state_dict())

def save_model_and_memory():
    global memory
    print("Saving data...")
    torch.save(policy_net.state_dict(), POLICY_NET_PATH)
    torch.save(target_net.state_dict(), TARGET_NET_PATH)
    memory.save(MEMORY_SAVE_PATH)
