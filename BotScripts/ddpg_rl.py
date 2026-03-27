import os
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from tensorflow.python.keras.layers import Dense, Conv2D, Flatten, Dropout
from tensorflow.python.keras.models import Model

# Deep Deterministic Policy Gradients

START_X_RES = 256
START_Y_RES = 128
X_RES = 64
Y_RES = 64

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_paths import BOW_RL_DIR as SAVE_PATH, DDPG_RECORD_PATH as RECORD_PATH

BUFFER_CAPACITY = 2000
MIN_SIZE_BUFFER = 64
BATCH_SIZE = 64

class ReplayBuffer:
    def __init__(self, state_shape, action_shape,
                 buffer_capacity=BUFFER_CAPACITY, 
                 min_size_buffer=MIN_SIZE_BUFFER, 
                 batch_size=BATCH_SIZE):
        self.buffer_capacity = buffer_capacity
        self.min_size_buffer = min_size_buffer
        self.batch_size = batch_size
        self.buffer_counter = 0
        self.num_episodes = 0
        
        self.state_shape = state_shape
        self.action_shape = action_shape
        
        self.states = np.zeros((self.buffer_capacity, *self.state_shape), dtype=np.float32)
        self.actions = np.zeros((self.buffer_capacity, *self.action_shape), dtype=np.float32)
        self.rewards = np.zeros(self.buffer_capacity, dtype=np.float32)
        self.next_states = np.zeros((self.buffer_capacity, *self.state_shape), dtype=np.float32)
        self.dones = np.zeros(self.buffer_capacity)

    def __len__(self):
        return self.buffer_counter

    def check_buffer_size(self):
        return self.buffer_counter >= self.batch_size and self.buffer_counter >= self.min_size_buffer

    def update_num_episodes(self):
        self.num_episodes += 1

    def add_record(self, state, action, reward, next_state, done):
        index = self.buffer_counter % self.buffer_capacity
        self.states[index] = state
        self.actions[index] = action
        self.rewards[index] = reward
        self.next_states[index] = next_state
        self.dones[index] = done
        
        self.buffer_counter += 1

    def sample(self):
        max_buffer = min(self.buffer_counter, self.buffer_capacity)
        batch_indices = np.random.choice(max_buffer, self.batch_size, replace=False)

        return (
            self.states[batch_indices],
            self.actions[batch_indices],
            self.rewards[batch_indices],
            self.next_states[batch_indices],
            self.dones[batch_indices]
        )
    
    def save(self, folder_name):
        if not os.path.isdir(folder_name):
            os.mkdir(folder_name)
        np.save(folder_name + '/states.npy', self.states)
        np.save(folder_name + '/actions.npy', self.actions)
        np.save(folder_name + '/rewards.npy', self.rewards)
        np.save(folder_name + '/next_states.npy', self.next_states)
        np.save(folder_name + '/dones.npy', self.dones)
        
        dict_info = {"buffer_counter": self.buffer_counter, "num_episodes": self.num_episodes}
        
        with open(folder_name + '/dict_info.json', 'w') as f:
            json.dump(dict_info, f)
    
    def load(self, folder_name):
        self.states = np.load(folder_name + '/states.npy')
        self.actions = np.load(folder_name + '/actions.npy')
        self.rewards = np.load(folder_name + '/rewards.npy')
        self.next_states = np.load(folder_name + '/next_states.npy')
        self.dones = np.load(folder_name + '/dones.npy')
        
        with open(folder_name + '/dict_info.json', 'r') as f:
            dict_info = json.load(f)
        self.buffer_counter = dict_info["buffer_counter"]
        self.num_episodes = dict_info["num_episodes"]

CRITIC_HIDDEN_0 = 400
CRITIC_HIDDEN_1 = 300
INIT_MINVAL = -0.15
INIT_MAXVAL = 0.15

class Actor(tf.keras.Model):
    def __init__(self, action_dim, action_bound, 
                 hidden_0=CRITIC_HIDDEN_0, 
                 hidden_1=CRITIC_HIDDEN_1, 
                 init_minval=INIT_MINVAL, 
                 init_maxval=INIT_MAXVAL):
        super(Actor, self).__init__()
        self.conv1 = Conv2D(32, (3, 3), activation='relu', input_shape=(X_RES, Y_RES, 3))
        self.conv2 = Conv2D(64, (3, 3), activation='relu')
        self.conv3 = Conv2D(64, (3, 3), activation='relu')
        self.flatten = Flatten()
        self.d1 = Dense(hidden_0, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.01))
        self.dropout1 = Dropout(0.1)
        self.d2 = Dense(hidden_1, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.01))
        self.dropout2 = Dropout(0.1)
        self.out = Dense(action_dim, activation='tanh', 
                         kernel_initializer=tf.keras.initializers.RandomUniform(
                             minval=init_minval, 
                             maxval=init_maxval))
        self.action_bound = action_bound

    def call(self, state):
        x = self.conv1(state)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.flatten(x)
        x = self.d1(x)
        x = self.dropout1(x)
        x = self.d2(x)
        x = self.dropout2(x)
        return self.out(x) * self.action_bound

class Critic(tf.keras.Model):
    def __init__(self):
        super(Critic, self).__init__()
        self.conv1 = Conv2D(32, (3, 3), activation='relu', input_shape=(X_RES, Y_RES, 3))
        self.conv2 = Conv2D(64, (3, 3), activation='relu')
        self.conv3 = Conv2D(64, (3, 3), activation='relu')
        self.flatten = Flatten()
        self.d1 = Dense(400, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.01))
        self.dropout1 = Dropout(0.2)
        self.d2 = Dense(300, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.01))
        self.dropout2 = Dropout(0.2)
        self.out = Dense(1)

    def call(self, state, action):
        state_x = self.conv1(state)
        state_x = self.conv2(state_x)
        state_x = self.conv3(state_x)
        state_x = self.flatten(state_x)
        state_x = self.d1(state_x)
        state_x = self.dropout1(state_x)
        state_action_x = tf.concat([state_x, action], axis=1)
        state_action_x = self.d2(state_action_x)
        state_action_x = self.dropout2(state_action_x)
        return self.out(state_action_x)

GAMMA = 0.99
TAU = 0.005
THETA = 0.15
DT = 0.05

class Agent:
    def __init__(self, state_dim, action_dim, action_bound, save_path=SAVE_PATH):
        self.state_dim = state_dim[0]*state_dim[1]*state_dim[2]
        self.action_dim = action_dim[0]
        self.action_bound = action_bound
        self.save_path = save_path
        
        self.actor = Actor(self.action_dim, self.action_bound)
        self.critic = Critic()
        self.target_actor = Actor(self.action_dim, self.action_bound)
        self.target_critic = Critic()
        
        self.actor.compile(optimizer=tf.keras.optimizers.Adam(0.001))
        self.critic.compile(optimizer=tf.keras.optimizers.Adam(0.002))
        
        self.target_actor.set_weights(self.actor.get_weights())
        self.target_critic.set_weights(self.critic.get_weights())
        
        self.replay_buffer = ReplayBuffer(state_dim, action_dim)
        self.gamma = GAMMA
        self.tau = TAU

        self.noise = np.zeros(self.action_dim)
    
    def update_target(self, target_weights, weights, tau):
        for (a, b) in zip(target_weights, weights):
            a.assign(b * tau + a * (1 - tau))

    def update_target_networks(self, tau):
        self.update_target(self.target_actor.weights, self.actor.weights, tau)
        self.update_target(self.target_critic.weights, self.critic.weights, tau)

    def _ornstein_uhlenbeck_process(self, x, theta=THETA, mu=0, dt=DT, std=0.2):
        return x + theta * (mu-x) * dt + std * np.sqrt(dt) * np.random.normal(size=self.action_dim)
    
    def get_action(self, observation, noise, evaluation=False):
        state = tf.convert_to_tensor([observation], dtype=tf.float32)
        actions = self.actor(state)
        if not evaluation:
            self.noise = self._ornstein_uhlenbeck_process(noise)
            actions += self.noise
            self.noise = self._ornstein_uhlenbeck_process(self.noise)
        actions = tf.clip_by_value(actions, -self.action_bound, self.action_bound)
        return actions[0]

    def learn(self):
        if not self.replay_buffer.check_buffer_size():
            return
        
        states, actions, rewards, next_states, dones = self.replay_buffer.sample()
        states = tf.convert_to_tensor(states, dtype=tf.float32)
        next_states = tf.convert_to_tensor(next_states, dtype=tf.float32)
        actions = tf.convert_to_tensor(actions, dtype=tf.float32)
        dones = tf.convert_to_tensor(dones, dtype=tf.float32)
        
        with tf.GradientTape() as tape:
            target_actions = self.target_actor(next_states)
            target_critic_value = self.target_critic(next_states, target_actions)
            target = rewards + self.gamma * target_critic_value * (1 - dones)
            critic_value = self.critic(states, actions)
            critic_loss = tf.keras.losses.MSE(target, critic_value)
        critic_grad = tape.gradient(critic_loss, self.critic.trainable_variables)
        print(f"Grad: {critic_grad}, Loss: {critic_loss}, Vars: {self.critic.trainable_variables}")
        self.critic.optimizer.apply_gradients(zip(critic_grad, self.critic.trainable_variables))
        
        with tf.GradientTape() as tape:
            policy_actions = self.actor(states)
            actor_loss = -self.critic(states, policy_actions)
            actor_loss = tf.math.reduce_mean(actor_loss)
        actor_grad = tape.gradient(actor_loss, self.actor.trainable_variables)
        print(f"Grad: {actor_grad}, Loss: {actor_loss}, Vars: {self.actor.trainable_variables}")
        self.actor.optimizer.apply_gradients(zip(actor_grad, self.actor.trainable_variables))

        self.update_target_networks(self.tau)

    def save(self):
        self.actor.save_weights(f'{self.save_path}/actor.weights.h5')
        self.critic.save_weights(f'{self.save_path}/critic.weights.h5')
        self.target_actor.save_weights(f'{self.save_path}/target_actor.weights.h5')
        self.target_critic.save_weights(f'{self.save_path}/target_critic.weights.h5')
        self.replay_buffer.save(RECORD_PATH)

    def load(self):
        try:
            self.actor.load_weights(f'{self.save_path}/actor.weights.h5')
            self.critic.load_weights(f'{self.save_path}/critic.weights.h5')
            self.target_actor.load_weights(f'{self.save_path}/target_actor.weights.h5')
            self.target_critic.load_weights(f'{self.save_path}/target_critic.weights.h5')
            self.replay_buffer.load(RECORD_PATH)
        except Exception as e:
            print(e)
    
