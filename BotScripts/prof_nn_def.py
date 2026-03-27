"""
Author: Min Wang
This file defines the components for RL. Key functions:

select_action(state)

NN_action(state)

act_gen(action)

singleact6(bot1,act1)

optimize_model()

reward1(bot1,bot2)
"""


#import gymnasium as gym
import math
import random
import matplotlib
import matplotlib.pyplot as plt
from collections import namedtuple, deque
from itertools import count

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from rlutil import *

# if GPU is to be used
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

Transition = namedtuple('Transition',
                        ('state', 'action', 'next_state', 'reward'))

# define input resolution
xres=200
yres=100

class ReplayMemory(object):

    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):
        """Save a transition"""
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)
    
class DQN(nn.Module):

    def __init__(self, n_observations, n_actions):
        super(DQN, self).__init__()
        #super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        
        #self.fc1 = nn.Linear(16 * 5 * 5, 120)
        #self.fc2 = nn.Linear(120, 84)
        #self.fc3 = nn.Linear(84, 10)
        
        self.layer1 = nn.Linear(16544, 128)
        self.layer2 = nn.Linear(128, 128)
        self.layer3 = nn.Linear(128, n_actions)

    # Called with either one element to determine next action, or a batch
    # during optimization. Returns tensor([[left0exp,right0exp]...]).
    def forward(self, x):
        x=x.view(-1,100,200,3)
        x=x.permute(0,3,1, 2)
        
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        #print(x.shape)
        x = torch.flatten(x, 1)
        #print(x.size())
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
BATCH_SIZE = 10
GAMMA = 0.99
EPS_START = 0.9
EPS_END = 0.05
EPS_DECAY = 1000
TAU = 0.005
LR = 1e-4

# Get number of actions from gym action space
n_actions = 7 # later decode it 0--5: moving directions; 6--7: left/right turn
# Get the number of state observations
#state, info = env.reset()
n_observations = yres * xres * 3 # pov size

policy_net = DQN(n_observations, n_actions).to(device)
target_net = DQN(n_observations, n_actions).to(device)


xx_values = find_and_extract_xx()

if xx_values:
    trdi = max(xx_values)
    
else:
    trdi=0
###########################################
if trdi==0:
    target_net.load_state_dict(policy_net.state_dict())
else:
    #policy_net = DQN(n_observations, n_actions).to(device)
    policy_net.load_state_dict(torch.load('RL_cpn'+str(trdi)+'.pt'))
    policy_net.eval()
    #target_net = DQN(n_observations, n_actions).to(device)
    target_net.load_state_dict(torch.load('RL_ctn'+str(trdi)+'.pt'))
    target_net.eval()

optimizer = optim.AdamW(policy_net.parameters(), lr=LR, amsgrad=True)
memory = ReplayMemory(10000)


steps_done = 0

episode_durations = []

def optimize_model():
    #print(len(memory))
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
    non_final_next_states = torch.cat([s for s in batch.next_state
                                                if s is not None])
    state_batch = torch.cat(batch.state)

    action_batch = torch.tensor(batch.action).view(-1,1) #torch.cat(batch.action)
    reward_batch = torch.cat(batch.reward)
    
    #print(state_batch.size())
    #print(action_batch.size())
    #print(reward_batch.size())
    # Compute Q(s_t, a) - the model computes Q(s_t), then we select the
    # columns of actions taken. These are the actions which would've been taken
    # for each batch state according to policy_net
    state_action_values = policy_net(state_batch).gather(1, action_batch)

    # Compute V(s_{t+1}) for all next states.
    # Expected values of actions for non_final_next_states are computed based
    # on the "older" target_net; selecting their best reward with max(1)[0].
    # This is merged based on the mask, such that we'll have either the expected
    # state value or 0 in case the state was final.
    next_state_values = torch.zeros(BATCH_SIZE, device=device)
    #print(next_state_values.size())
    with torch.no_grad():
        next_state_values[non_final_mask] = target_net(non_final_next_states).max(1)[0]
    #print(next_state_values.size(),reward_batch.size())
    # Compute the expected Q values
    expected_state_action_values = (next_state_values * GAMMA) + reward_batch

    # Compute Huber loss
    criterion = nn.SmoothL1Loss()
    #print(state_action_values)
    #print(expected_state_action_values.unsqueeze(1))
    
    loss = criterion(state_action_values, expected_state_action_values.unsqueeze(1))

    # Optimize the model
    optimizer.zero_grad()
    loss.backward()
    # In-place gradient clipping
    torch.nn.utils.clip_grad_value_(policy_net.parameters(), 100)
    optimizer.step()
    
    
# define the bot actions


def healbot(bot):
    napp=0
    appidx=0
    # search apple
    for i, slot in enumerate(bot.inventory.slots):
        
        if (slot is not None) and (slot.name=='apple'):
            napp=napp+slot.count
            appidx=slot.slot
    if napp==0:
        bot.chat('/give '+bot.username+' apple 5')
    # search apple again
    #appidx=0
    for i, slot in enumerate(bot.inventory.slots):
        if (slot is not None) and (slot.name=='apple'):
            #napp=napp+slot.count
            appidx=slot.slot
    #print(appidx)
    #bot2.chat('/give yzy2 apple')
    sleep(.1)
    #bot2.moveSlotItem(36, 35)
    bot.equip(260, 'hand') 
    #print('after giving:', bot2.inventory.items())
    bot.updateHeldItem()
    sleep(.1)
    #print(bot2.inventory.items())
    #bot2.activateItem()
    sleep(.1)
    #print(bot2.inventory.items())
    if bot.food<20:
        bot.consume()
        sleep(.1)
    
    
def resetbots(bot1,bot2):
    #bot1.chat('/heal '+bot1.username)
    #bot1.chat('/gamemode 1')
    bot1.chat('/gamemode 0')
    bot2.chat('/gamemode 0')
    #print(bot2.health,bot2.food,bot2.foodSaturation)

    
    while bot1.health<20:
        healbot(bot1)
    

    while bot2.health<20:
        healbot(bot2)
        """
        bot2.chat('healing yzy2')
        bot2.chat(bot2.health)
        bot2.chat(bot2.food)
        bot2.chat(bot2.foodSaturation)
        #print(bot2.inventory.items())

        #bot2.chat('/give yzy2 apple')
        sleep(.1)
        #bot2.moveSlotItem(36, 35)
        bot2.equip(260, 'hand') 
        #print('after giving:', bot2.inventory.items())
        bot2.updateHeldItem()
        sleep(.1)
        #print(bot2.inventory.items())
        #bot2.activateItem()
        sleep(.1)
        #print(bot2.inventory.items())
        if bot2.food<20:
            bot2.consume()
            sleep(.1)
        #bot2.simpleClick.rightMouse (36)
        """
    #print(bot2.heldItem,bot2.inventory.items(),bot2.health,bot2.food,bot2.foodSaturation)
    
    bot1.look(0,0)
    bot1.chat('/tp -2002 4 -2002')
    
    bot2x=-2028-np.random.randint(-10,0)
    bot2z=-2028-np.random.randint(-10,0)
    bot2loc='/tp '+str(bot2x)+' 4 '+str(bot2z)
    bot2.chat(bot2loc)   
    
    bot1.chat('/time set day')
    bot1.chat('/weather clear 99999')
    bot1.clearControlStates()
    bot2.clearControlStates()
    sleep(1)
    bot1.chat(bot1.username+': Ready.')
    bot2.chat(bot2.username+': Ready.')
    bot1.chat(bot1.health)
    #print(bot1.entity.position.x)
    bot2.chat(bot2.health)



def singleact6(bot,act):
    # act is a vector of length 6 that defines actions: move, jump, sprint, sneak, turn, attack
    # act[0] -- direction
    movedirection={4:'forward', 1:'back', 2:'left', 3:'right'}
    if act[0]>0:
        mvalue=movedirection[int(act[0])]
        bot.setControlState(mvalue, True)
    # act[1]--'jump' 
    if act[1]>0:
        bot.setControlState('jump', True)
    # act[2]--'sprint'
    if act[2]>0:
        bot.setControlState('sprint', True)
    # act[3]--'sneak'
    if act[3]>0:
        bot.setControlState('sneak', True)
    # act[4] -- turn    
    if act[4]!=0: 
        #bot.setControlState('jump', True)
        bot.look(bot.entity.yaw+act[4], 0)
        sleep(.05)
    if act[5]>0:
        bot.attack(bot.nearestEntity())
    return bot


    
def agent2(bot,pov):
    act2=[0,0,0,0,0,0]
    act2[0]=np.random.randint(0,5)
    act2[1]=np.random.randint(0,2)
    act2[2]=np.random.randint(0,2)
    act2[3]=np.random.randint(0,2)
    act2[4]=np.random.uniform(-np.pi/2,np.pi/2)
    act2[5]=np.random.randint(0,2)
    return act2



def select_action(state):
    global steps_done
    sample = random.random()
    eps_threshold = EPS_END + (EPS_START - EPS_END) * \
        math.exp(-1. * steps_done / EPS_DECAY)
    steps_done += 1
    if sample > eps_threshold:
        with torch.no_grad():
            # t.max(1) will return the largest column value of each row.
            # second column on max result is index of where max element was
            # found, so we pick action with the larger expected reward.
            #print(policy_net(state))
            return policy_net(state).max(1)[1].view(1, 1)
            #return torch.argmax(policy_net(state))
    else:
        # return random action
        return torch.tensor(np.random.randint(0,7), device=device, dtype=torch.long)

# variant of select_action(). For test only    
def NN_action(state):
    
    return policy_net(state).max(1)[1].view(1, 1)
    
    

# Translate action (NN output) to act1. MAKE SURE the action format is consistent with select_action()   
def act_gen(action):
    act1=[0,0,0,0,0,0]
    if action<5:
        act1[0]=int(action)
    elif action==5:
                
        act1[4]=-np.pi/8
    else:
        act1[4]=np.pi/8
    return act1

def reward1(bot1,bot2):
    x=bot1.entity.position.x-bot2.entity.position.x
    y=bot1.entity.position.y-bot2.entity.position.y
    z=bot1.entity.position.z-bot2.entity.position.z
    
    angle1=(bot1.entity.yaw)% (2*np.pi)
    
    l=(x**2+y**2+z**2)**(.5)
    #print(type(100*l))
    angle2=(-np.pi/2-np.arctan2(-z,-x))%(2*np.pi)
    #angle2=(np.arctan2(-z,-x))%(2*np.pi)
    #print(type(100*l+100*np.abs(angle1-angle2)**(-1)))
    anglerr=1/(1+(4/np.pi*(angle1-angle2))**(3)) 
    return float(-10*l+50*anglerr )    