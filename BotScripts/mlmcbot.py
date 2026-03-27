from javascript import require

import os, time, threading, asyncio, math
import sys
from pathlib import Path
import random as rnd
import numpy as np
import cv2 as cv
import csv

import torchvision.transforms as transforms

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bot_runtime import create_run_bot, launch_default_bot_group
from utils import *
from rl import *

mineflayer = require('mineflayer')

#region Bot
# Bot Constants
HOST = '127.0.0.1'
PORT = 25565
MC_VERSION = '1.12'

def create_bot(botname, ip=HOST, port=PORT, version=MC_VERSION):
    from javascript import require
    mineflayer = require('mineflayer')

    bot = mineflayer.createBot({
        'host': ip,
        'port': port,
        'username': botname,
        'version': version,
        'hideErrors': False
    })
    return bot

class mlmcbot():
    def __init__(self, botname, sentient=True, ip=HOST, port=PORT, version=MC_VERSION):
        self.bot = create_bot(
            botname = botname,
            ip = ip,
            port = port,
            version = version)
        
        self.sentient = sentient
        
        if self.sentient:
            # All commands and checks for player will refer to this name:
            self.target_player_name = 'rl_target'

            # Reusable variables
            self.directions = ['north', 'south', 'east', 'west']

            # Bot control bools
            self.should_record = False
            self.should_look = False
            self.should_scan = False
            self.should_fall_test = False
            self.should_detect = False
            self.is_detecting = False
            self.should_aim = False
            self.is_aiming = False
            self.should_range_test = False
            self.range_testing = False

            # Data lists
            self.ncc_list = []
            self.pwc_list = []
            self.avg_corr_list = []
            self.fall_heights = []
            self.fall_times = []
            self.detection_list = []
            self.pitches = []
            self.height_difference = []
            self.distances = []
            self.rewards = []

            self.arrx = 0
            self.arry = 0
            self.arrz = 0
            self.arrow_pos = self.arrx, self.arry, self.arrz
            self.arrow_hit = False
            self.cur_required_yaw = 0
            self.cur_required_pitch = 0
            self.p_x = 0
            self.p_y = 0
            self.p_z = 0
            self.p_pos = self.p_x, self.p_y, self.p_z
            self.player_id = 0
            self.p_entity = self.bot.entity
            self.p_yaw = 0
            self.p_pitch = 0
        
            # List of output paths to be overwritten
            self.output_paths_to_be_overtwritten = []

            self.corrs_out = CORRELATION_DATA_FILEPATH
            self.output_paths_to_be_overtwritten.append(self.corrs_out)
            
            self.grav_out = GRAV_DATA_FILEPATH
            self.output_paths_to_be_overtwritten.append(self.corrs_out)
            
            for filepath in self.output_paths_to_be_overtwritten:
                delete_existing_dir(filepath)
            
            # Folder paths
            self.detect_folder_out = DETECTION_POVS_DIR

            # Save paths
            self.video_out = VIDEO_OUTPUT_PATH
            self.image_out = IMAGE_OUTPUT_PATH
            self.detect_out = DETECTION_DATA_FILEPATH
            self.detect_pov_out = DETECTION_POV_OUTPUT_PATH
            self.out_test = DETECTION_TEST_DATA_FILEPATH
            self.pov_out_test = DETECTION_POV_TEST_OUTPUT_PATH
            self.bow_shot_calculation_test_out = BOW_SHOT_DATA_FILEPATH
            self.rewards_out = RL_REWARDS_PATH
        else:
            self.target_player_name = 'tester'

        # MC world-specific info:
        self.gravtest_pos = 256, 2, 134
        self.platform_pos = 278, 81, 141
        self.range_pos = 45, 123, -303
        self.cylinder_pos = -97, 7, 26
        self.glass_wall_pos = -700, 98, -1992
        self.hill_test_area = -530, 88, -2340

        # Initialize mineflayer plugins/modules
        from javascript import require, once
        self.mcData = require('minecraft-data')(self.bot.version)     
        # reference for using mcData:
        # https://github.com/PrismarineJS/node-minecraft-data/blob/master/doc/api.md

        # Begin registering events
        self.setup_event_handlers()
        # target player for the non-sentient bot
        
        self.X = 0

        # Create new viewport
        vport = 3000
        while is_port_in_use(vport):
            vport += 1
        self.vport = vport

        # Create instance of prismarine viewer using vport#
        mineflayerViewer = require('prismarine-viewer').mineflayer
        self.viewer = mineflayerViewer(self.bot,{'port':vport,'firstPerson':True})

        # Create headless firefox window of the prismarine viewer
        self.pov = open_browser(self.vport)

        self.chat(f"Go to http://localhost:{vport} to see my first person view")
        self.chat("I have full functionality")
        print("Bot has fully loaded")

        if self.sentient:
            print(f"{self.bot.username} is sentient.")
        else:
            print(f"{self.bot.username} is not sentient.")
            x, y, z = self.hill_test_area
            self.chat(f"/tp {x} {y} {z}")
            time.sleep(.5)
            self.chat("/spawnpoint")
            self.look_ahead()
            self.look_east()

        once(self.bot, 'login')

#region Events
    def setup_event_handlers(self):
        self.bot.once('login', self.on_login_handler)
        self.bot.on('spawn', self.on_spawn_handler)
        self.bot.on('death', self.on_death_handler)
        self.bot.on('chat', self.on_chat_handler)
        self.bot.on('physicsTick', self.on_physics_tick_handler)

    # Event handlers
    def on_login_handler(self, *args):
        print(f"\n{self.bot.username} has logged in")
        self.change_gamemode(1)

    def on_spawn_handler(self, *args):
        pass

    def on_death_handler(self, *args):
        self.clearControlStates()

    def on_physics_tick_handler(self, *args):
        self.X += 1
        if self.sentient:
            p = 0
            entities = self.bot.entities
            if entities:
                try:
                    arrow_id = self.mcData.entitiesByName['arrow'].id
                    for entity_id in entities:
                        entity = entities[entity_id]
                        if entity and entity.type and entity.entityType == arrow_id:
                            self.arrx = entity.position.x
                            self.arry = entity.position.y
                            self.arrz = entity.position.z
                            self.arrow_pos = self.arrx, self.arry, self.arrz
                            #if self.X % 20 == 0:
                                #print(f"Arrow {entity_id} position: ({self.arrx}, {self.arry}, {self.arrz})")
                        if entity and entity.type and entity.type == 'player' and p == 0:
                            x = entity.position.x
                            y = entity.position.y
                            z = entity.position.z
                            bx, by, bz = self.get_bot_position()
                            if not x == bx or not y == by or not z == bz:
                                self.p_x = x
                                self.p_y = y
                                self.p_z = z
                                self.p_pos = self.p_x, self.p_y, self.p_z
                                self.player_id = entity_id
                                self.p_entity = entity
                                self.p_yaw = entity.yaw
                                self.p_pitch = entity.pitch
                                p = 1
                                #if self.X % 100 == 0:
                                    #print(f"Player {entity_id} position: ({self.p_x}, {self.p_y}, {self.p_z})")
                except Exception as e:
                    print(f"Exception encountered: {e}")
            else:
                print("Entities is None or not accessible")
        else:
            if self.bot.health and self.bot.health < 20 and self.X % 20:
                self.chat("ouch")

    def on_chat_handler(self, this, sender, message, *args):
        if sender == self.bot.username:
            return # Don't handle the bots own messages
        # Chat commands
        if self.sentient:
            # Info Retrieval:
            if message == 'ouch':
                self.arrow_hit = True
            # Movement:
            elif message == 'forward':
                self.setControlState('forward', True)
            elif message == 'back':
                self.setControlState('back', True)
                self.setControlState('forward', False)
            elif message == 'right':
                self.setControlState('right', True)
                self.setControlState('left', False)
            elif message == 'left':
                self.setControlState('left', True)
                self.setControlState('right', False)
            elif message == 'sprint':
                self.setControlState('sprint', True)
            elif message == 'jump':
                self.setControlState('jump', True)
            elif message == '1jump':
                threading.Thread(target = self.jump_once).start()
            elif message == 'hjump':
                threading.Thread(target = self.jump_high).start()
            elif message == 'jumpb':
                self.chat(f"/effect {self.bot.username} jump_boost 999999 3")
            elif message == 'speedb':
                self.chat(f"/effect {self.bot.username} speed 999999 10")
            elif message == 'clear':
                self.clear_effects()
            elif message == 's' :
                self.clearControlStates()
            # Looking:
            elif message == 'look':
                self.should_look = False
                threading.Thread(target=self.continuously_look_at_nearest_entity).start()
            elif message == 'face near':
                self.should_look = False
                self.turn_to_nearest_entity()
            elif message == 'face player' or 'face' in message and 'me' in message:
                self.should_look = False
                self.turn_to_nearest_player()
            elif message == 'face same way':
                self.should_look = False
                self.face_same_direction_as_player()
            elif message == 'end look':
                self.should_look = False
            elif message == 'look down':
                self.look_down()
            elif message == 'look ahead':
                self.look_ahead()
            elif message == 'look n':
                self.look_north()
            elif message == 'look s':
                self.look_south()
            elif message == 'look e':
                self.look_east()
            elif message == 'look w':
                self.look_west()
            elif 'set pitch' in message:
                parts = message.split(' ')
                if len(parts) == 3 and parts[2].strip().isdigit():
                    self.look_from_pitch_degrees(int(parts[2].strip()))
                elif len(parts) == 4 and parts[3].strip().isdigit():
                    self.look_from_pitch_degrees(-1*int(parts[3].strip()))
            # Yaw is set on a 360 degree basis, with any # % 360 == 0 being due north
            # turning to the right from north starts going down from 360
            # turning to the left from north starts going up from 0
            elif 'set yaw' in message:
                parts = message.split(' ')
                if len(parts) == 3 and parts[2].strip().isdigit():
                    self.look_from_yaw_degrees(float(parts[2].strip()))
                elif len(parts) == 4 and parts[3].strip().isdigit():
                    self.look_from_yaw_degrees(-1*float(parts[3].strip()))
            elif 'add pitch' in message:
                parts = message.split(' ')
                if len(parts) == 3 and parts[2].strip().isdigit():
                    new_pitch = float(parts[2].strip()) + math.degrees(self.bot.entity.pitch)
                    self.look_from_pitch_degrees(new_pitch)
                if len(parts) == 4 and parts[3].strip().isdigit():
                    new_pitch = math.degrees(self.bot.entity.pitch) - float(parts[3].strip())
                    self.look_from_pitch_degrees(new_pitch)
            elif 'add yaw' in message:
                parts = message.split(' ')
                if len(parts) == 3 and parts[2].strip().isdigit():
                    new_yaw = (float(parts[2].strip()) + self.get_yaw_360())%360
                    self.look_from_yaw_degrees(new_yaw)
                elif len(parts) == 4 and parts[3].strip().isdigit():
                    new_yaw = (self.get_yaw_360() - float(parts[3].strip()))%360
                    self.look_from_yaw_degrees(new_yaw)
            elif message == '180':
                self.turn_around()
            # Actions:
            elif message == 'undo':
                self.undo()
            elif message == 'shoot':
                threading.Thread(target=self.shoot_bow).start()
            elif message == 'aim':
                threading.Thread(target=self.shoot_bow, args=(True,)).start()
            elif message == 'release':
                self.should_aim = False
            elif message == 'swap':
                threading.Thread(target=self.swap_hands()).start()
            elif message == 'dump':
                threading.Thread(target=self.clear_inventory).start()
            elif message == 'swap places':
                self.swap_places()
            # Collection:
            elif message == 'short rec':
                threading.Thread(target=self.record, args=(150,)).start()
            elif message == 'cont rec':
                threading.Thread(target=self.record_indeterminant, args=(7,)).start()
            elif message == 'end rec':
                self.chat("Recording ended.")
                self.should_record = False
            elif 'take' in message and 'pics' in message:
                num_pics = 10
                parts = message.split(' ')
                if len(parts) == 3 and parts[2].strip().isdigit():
                    num_pics = int(parts[2].strip())
                elif len(parts) == 3 and parts[1].strip().isdigit():
                    num_pics = int(parts[1].strip())
                threading.Thread(target=self.take_player_pics, args=(num_pics, PLAYER_TRAIN_IMAGE_PATH,)).start()
            # Testing:
            elif message == 'scan test':
                threading.Thread(target=self.scan_test).start()
            elif message == 'end scan':
                self.chat("Terminating scan.")
                self.should_scan = False
            elif message == 'fall test':
                threading.Thread(target=self.grav_test).start()
            elif message == 'end fall':
                self.chat("Terminating test.")
                self.should_fall_test = False
            elif message == 'detect test':
                threading.Thread(target=self.barrier_detection_test, args=(self.platform_pos, 'east')).start()
            elif message == 'detect test random indet':
                x = rnd.randrange(-20000, 20000, 1)
                z = rnd.randrange(-20000, 20000, 1)
                spawnpoint = (x, 150, z)
                d = rnd.choice(self.directions)
                threading.Thread(target=self.barrier_detection_test, args=(spawnpoint, d, False, True, True, True)).start()
            elif message == 'detect test random indet: test':
                x = rnd.randrange(-20000, 20000, 1)
                z = rnd.randrange(-20000, 20000, 1)
                spawnpoint = (x, 150, z)
                d = rnd.choice(self.directions)
                threading.Thread(target=self.barrier_detection_test, args=(spawnpoint, d, True, True, True, False)).start()
            elif message == 'detect test here':
                self.chat(f"/tp {self.bot.username} {self.target_player_name}")
                time.sleep(1)
                spawnpoint = self.get_bot_position()
                d = rnd.choice(self.directions)
                threading.Thread(target=self.barrier_detection_test, args=(spawnpoint, d, False, True, False, True)).start()
            elif message == 'detect test here: test':
                self.chat(f"/tp {self.bot.username} {self.target_player_name}")
                time.sleep(1)
                spawnpoint = self.get_bot_position()
                d = rnd.choice(self.directions)
                threading.Thread(target=self.barrier_detection_test, args=(spawnpoint, d, True, True, False, False)).start()
            elif message == 'end detect':
                self.chat("Terminating test.")
                self.should_detect = False
            elif message == 'range test':
                threading.Thread(target=self.bow_shot_calculation_test).start()
            elif 'range test' in message:
                parts = message.split(' ')
                if len(parts) == 3 and parts[2].strip().isdigit():
                    threading.Thread(target=self.bow_shot_calculation_test, args=(int(parts[2].strip()),)).start()
            elif message == 'end range':
                self.should_range_test = False
            elif message == 'angle test':
                self.turn_to_nearest_player()
                time.sleep(.5)
                self.cur_required_yaw, self.cur_required_pitch = self.get_usable_bot_yaw_pitch_degrees()

                new_yaw = rnd.randrange(0, 360, 1)
                new_pitch = rnd.randrange(-90, 90, 1)
                self.look_from_yaw_degrees(new_yaw)
                self.look_from_pitch_degrees(new_pitch)
                yaw, pitch = self.get_usable_bot_yaw_pitch_degrees()

                print(f"\nCurrent Yaw: {yaw}, Current Pitch: {pitch}")
                print(f"Required yaw and pitch: {self.cur_required_yaw}, {self.cur_required_pitch}")
                print(self.angular_reward(new_yaw, self.p_pos))
            # Information:
            elif message == 'coords':
                position = self.bot.entity.position
                self.chat(f"I'm here: {position.x}, {position.y}, {position.z}")
            elif message == 'bot angle':
                yaw, pitch = self.get_bot_yaw_pitch_degrees()
                self.chat(f"Yaw: {yaw} Pitch: {pitch}")
            elif message == 'mc yaw':
                self.chat(f"Yaw: {self.get_usable_yaw()}")
            elif '360' in message and 'yaw' in message:
                self.chat(f"Yaw in 360 degrees: {self.get_yaw_360()}")
            elif message == 'yaw2face':
                yaw = self.get_required_yaw(self.p_pos)
                self.chat(f"Yaw: {yaw}")
        # Utility:
        if message == 'respawn':
            self.force_respawn()
        elif message == 'end':
            self.end()
#endregion

#region RL
    def reset_environment(self):
        env_x, env_y, env_z = self.hill_test_area
        self.chat(f"/tp {self.target_player_name} {env_x} {env_y} {env_z}")
        time.sleep(.25)
        self.chat(f"/effect {self.target_player_name} instant_health 2")
        self.chat(f"/effect {self.target_player_name} saturation 2 255")
        self.tp_to_target_player()
        time.sleep(1)
        self.chat("/tp ~ 150 ~")
        time.sleep(.25)
        tx, ty, tz = self.p_pos
        tp_x = rnd.randrange(10, 25)
        tp_x = tx + tp_x
        tp_z = rnd.randrange(-10, 10)
        tp_z = tz + tp_z
        
        self.chat(f"/tp {tp_x} {100} {tp_z}")
        time.sleep(.5)

        while not self.bot.entity.onGround:
            time.sleep(.25)

        self.turn_to_nearest_player()
        time.sleep(.75)
        self.cur_required_yaw, self.cur_required_pitch = self.get_usable_bot_yaw_pitch_degrees()
        self.arrow_hit = False
        time.sleep(.1)

        yaw_offset = random_outer_ring(5, 10)
        self.look_from_yaw_degrees(self.cur_required_yaw + yaw_offset)
        pitch_offset = random_outer_ring(5, 10)
        self.look_from_pitch_degrees(self.cur_required_pitch + pitch_offset)

        time.sleep(.25)
        state = get_pov(self.pov)
        return state

    def shoot_at_target(self, yaw, pitch):
        self.should_look = False
        time.sleep(.1)
        look = threading.Thread(target=self.look, args=(math.radians(yaw), math.radians(pitch),))
        look.start()
        look.join()
        shoot = threading.Thread(target=self.shoot_bow, args=(False, 1.75))
        shoot.start()
        shoot.join()
        try:
            prev_y = self.arry
            time.sleep(1.1)
            cur_y = self.arry

            X = 0
            while True:
                prev_y = cur_y
                time.sleep(1.1)
                cur_y = self.arry
                # Checking for impact
                if self.arrow_hit:
                    print("HIT!")
                    self.arrow_hit = False
                    return -1, -1, -1, True
                if is_within_range(prev_y, cur_y, .0001):
                    X += 1
                else:
                    X = 0
                if X > 0: 
                    break
            time.sleep(.1)
            x, y, z = self.arrx, self.arry, self.arrz
            time.sleep(.1)

            self.delete_arrows()
        except Exception as e:
            print(f"Whoops: {e}")
        # Checking for impact
        if self.arrow_hit:
            print("HIT!")
            self.arrow_hit = False
            return -1, -1, -1, True
        return x, y, z, False

    def angular_reward(self, new_yaw, new_pitch):
        required_yaw = self.cur_required_yaw
        required_pitch = self.cur_required_pitch
        yaw_difference = required_yaw - new_yaw if abs(required_yaw - new_yaw) < 180 else abs(required_yaw - new_yaw) - 360
        pitch_difference = required_pitch - new_pitch
        if abs(yaw_difference) > 60 or abs(pitch_difference) > 60:
            return -5*((abs(yaw_difference) + abs(pitch_difference))/10)
        reward = 10/(abs(yaw_difference)+.01) + 5/(abs(pitch_difference)+.01)
        return reward

    def accuracy_reward(self, arrow_to_target, bot_to_target):
        if arrow_to_target > bot_to_target-5: 
            return 0
        reward = (1/(arrow_to_target+.1))**2
        return reward
    
    def calculate_reward(self, hit, arrow_to_target, bot_to_target, yaw, pitch, steps_left):
        reward = 5*self.angular_reward(yaw, pitch)
        if hit:
            reward += steps_left*500
            arrow_to_target = 0
        reward += 100*self.accuracy_reward(arrow_to_target, bot_to_target)
        return -1 * reward

    def step(self, action, steps_left):
        self.delete_items()
        done = False
        yaw, pitch = self.get_usable_bot_yaw_pitch_degrees()
        new_yaw, new_pitch = action[0]+yaw, action[1]+pitch
        new_yaw = new_yaw%360
        new_pitch = max(-90, min(90, new_pitch))

        x, y, z, hit = self.shoot_at_target(new_yaw, new_pitch)
        px, py, pz = self.p_pos
        bx, by, bz = self.get_bot_position()
        arrow_to_target = distance_3D(x, y, z, px, py+1.5, pz)
        bot_to_target = distance_3D(x, y, z, bx, by, bz)
        
        reward = self.calculate_reward(hit, arrow_to_target, bot_to_target, new_yaw, new_pitch, steps_left)
        next_state = get_pov(self.pov)
        if hit:
            done = True
            print("Ending Episode Early")
        self.arrow_hit = False
        return reward, next_state, done

    # Change control state: incremental as control, 
    # 1 degree, ####3 degree, 5 degree, 15 degree, 30 degree####

    # State: current yaw and pitch state

    # copy original optimize model function
    # start at 0, state is pitches and yaws
    
    # use vectors to express actions and state
    # reward is what I have

    def train(self, num_episodes, num_steps=12):
        i = 0
        self.rewards = []
        
        MEAN = [0.5, 0.5, 0.5]
        STD = [0.5, 0.5, 0.5]

        transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD)
        ])

        global memory
        for _ in range(num_episodes):
            state = self.reset_environment()
            state = Image.fromarray(state)
            state = transform(state).unsqueeze(0).to(device)
            total_reward = 0
            for _ in range(num_steps):
                i += 1
                steps_left = num_steps-(i)
                cur_yaw, cur_pitch = self.get_usable_bot_yaw_pitch_degrees()
                action = select_action(state, cur_pitch)
                reward, next_state, done = self.step(action, steps_left)
                total_reward += reward # Minus Equals Remember 
                next_state = Image.fromarray(next_state)
                next_state = transform(next_state).unsqueeze(0).to(device) if not done else None

                reward = torch.tensor([reward], dtype=torch.float32).to(device)

                memory.push(state, action, next_state, reward)
                
                state = next_state
                if done:
                    break

                # Soft update weights
                target_net_state_dict = target_net.state_dict()
                policy_net_state_dict = policy_net.state_dict()
                for key in policy_net_state_dict:
                    target_net_state_dict[key] = policy_net_state_dict[key]*TAU + target_net_state_dict[key]*(1-TAU)
                target_net.load_state_dict(target_net_state_dict)

            print(f"Total reward after {i} steps:  {total_reward:.1f}")
            i = 0
            self.rewards.append(total_reward)
            optimize_model()
            time.sleep(.1)
            if not self.should_range_test:
                break
            
            save_model_and_memory()
            self.save_rewards()
            self.rewards = []

        print("Training completed.")
        for r in self.rewards:
            print(r)

    def bow_shot_calculation_test(self, num_episodes=20):
        global memory
        if not hasattr(self, 'pov'):
            self.chat("Please wait for the viewer to load")
            print("Please wait for the viewer to load")
        elif self.range_testing == True:
            self.chat("Please wait for the current test to end")
            print("Please wait for the current test to end")
        else:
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
            self.range_testing = True
            self.should_look = False
            self.delete_arrows()
            self.delete_items()
            self.change_gamemode(1)

            self.chat("Range test initiated")
            self.should_range_test = True

            self.chat(f"/gamemode 0 {self.target_player_name}")
            self.train(num_episodes)
            self.chat(f"/gamemode 1 {self.target_player_name}")

            self.range_testing = False
#endregion

#region Functions
    # Tests
    def scan_test(self):
        if not hasattr(self, 'pov'):
            self.chat("Please wait for the viewer to load")
            print("Please wait for the viewer to load")
        else:
            self.chat("Scanning...")
            self.set_spawn_point(278, 81, 141)
            self.reset_orientation('down', 'east')
            self.setControlState('forward', True)
            self.setControlState('sprint', True)
            
            i = 0
            x = 0
            X = 0

            imglist = []
            self.ncc_list = []
            self.pwc_list = []
            self.avg_corr_list = []
            
            self.should_scan = True
            while self.should_scan and i < 200:
                time.sleep(.00525)
                add_pov_screenshot(imglist, self.pov)
                if not i == 0:
                    p = i-1
                    self.ncc_list.append(self.compute_ncc(imglist[p], imglist[i]))
                    pwc_value = self.compute_pwc(imglist[p], imglist[i])
                    self.pwc_list.append(max(0, pwc_value))
                    self.avg_corr_list.append((self.ncc_list[p] + self.pwc_list[p]) / 2)
                    
                    if self.avg_corr_list[p] >= .97:
                        x += 1
                        X += 1
                    else:
                        x = 0
                    
                    if x == 1:
                        threading.Thread(target = self.jump_once).start()
                        x += 1

                    elif x >= 3 and X >= 3:
                        threading.Thread(target = self.jump_high).start() 
                        x = 0
                        X = 0
                
                i += 1
                if self.bot.entity.position.x > 310.75:
                    self.should_scan = False
            self.clearControlStates()
            self.chat(f"Scan finished. Saving scan data to: {self.corrs_out}")
            self.save_correlation_data()
            imgs_to_video(imglist, self.video_out)

    def grav_test(self):
        self.set_spawn_point(256, 2, 134)
        self.change_gamemode(1)

        self.fall_heights = []
        self.fall_times = []

        self.should_fall_test = True
        self.chat("Beginning data collection tests")
        for _ in range(20):
            if self.should_fall_test:
                fall = threading.Thread(target = self.tp_up_random)
                fall.start()
                fall.join()
                time.sleep(1)
            else:
                break

        self.should_fall_test = False
        self.save_gravity_test_data()
        time.sleep(1)
        self.chat(f"Test finished. Saving data to: {self.grav_out}")
        self.change_gamemode(0)

    def barrier_detection_test(self, spawnpoint, direction, test=False, indeterminant=False, tp_player=False, jump_high=False, speed_boost=False, walkrange=35, num_of_frames=300):
        if not hasattr(self, 'pov'):
            self.chat("Please wait for the viewer to load")
            print("Please wait for the viewer to load")
        elif self.is_detecting == True:
            self.chat("Please wait for the current test to end")
            print("Please wait for the current test to end")
        else:
            self.is_detecting = True
            self.chat("Barrier Detection Test initiated")
            spawn_x, spawn_y, spawn_z = spawnpoint
            self.set_spawn_point(spawn_x, spawn_y, spawn_z)
            self.reset_orientation('down', direction)
            self.change_gamemode(1)

            if tp_player:
                self.chat(f"/tp {self.target_player_name} {self.bot.username}")

            while not self.bot.entity.onGround:
                if self.is_bot_underwater_or_in_lava():
                    self.chat("Shouldn't conduct test underwater or in lava...")
                    self.change_gamemode(0)
                    self.is_detecting = False
                    return
                time.sleep(.1)
            time.sleep(.25)
            if self.is_bot_underwater_or_in_lava():
                self.chat("Shouldn't conduct test underwater or in lava...")
                self.change_gamemode(0)
                self.is_detecting = False
                return

            self.setControlState('forward', True)
            self.setControlState('sprint', True)
            if speed_boost:
                self.chat(f"/effect {self.bot.username} speed 999999 5")
            if jump_high:
                self.chat(f"/effect {self.bot.username} jump_boost 999999 3")
            
            i = 0
            j = 0
            s = 0
            S = 2

            imglist = []
            self.detection_list = []

            pov_out_path = self.pov_out_test if test else self.detect_pov_out

            # Position in last frame
            x_, z_ = self.get_bot_position(y=False) 
            # Position X number of frames ago
            x___, z___ = self.get_bot_position(y=False) 
            X = 10

            # Extra 0's to keep the image and detection lists equal
            self.detection_list.append(0)

            self.should_detect = True
            while self.should_detect and (i < num_of_frames or indeterminant):
                time.sleep(.005)
                add_pov_screenshot(imglist, self.pov, 128, 64)

                x, z = self.get_bot_position(y=False) 

                r = .0005
                if i > 0:
                    if is_within_range(x, x_, r) and is_within_range(z, z_, r):
                        s += 1
                        if s >= S:
                            if self.bot.entity.onGround:
                                threading.Thread(target = self.jump_once).start()
                            self.chat(f"Probably stuck... (barrier frame: {j-S}, stuck frame: {i})")
                            self.detection_list.append(1)
                            for k in range(S):
                                self.detection_list[j-k] = 1
                        else:
                            self.detection_list.append(0)
                    else:
                        s = 0
                        self.detection_list.append(0)
                    
                    print(f"Frame #: {i}, Value from pos: {self.detection_list[j]}")
                    j += 1
                x_, z_ = x, z

                # Checks if too stuck every X frames
                if i % X == 0 and not i == 0:
                    if is_within_range(x, x___, r) and is_within_range(z, z___, r):
                        self.should_detect = False
                        self.chat("I was pretty stuck!")
                        print("Bot was too stuck")
                        self.should_detect = False
                    else:
                        x___, z___ = x, z
                i += 1

                if self.is_bot_underwater_or_in_lava():
                    self.chat("I'm in water or lava!")
                    print("Bot was in water or lava")
                    self.should_detect = False

                if not indeterminant:
                    if i > num_of_frames:
                        self.chat("Recording duration reached")
                        self.should_detect = False
                    elif direction == 'north':
                        if z < spawn_z - walkrange:
                            self.chat("I've reached my destination")
                            self.should_detect = False
                    elif direction == 'south':
                        if x > spawn_z + walkrange:
                            self.chat("I've reached my destination")
                            self.should_detect = False
                    elif direction == 'east':
                        if x > spawn_x + walkrange:
                            self.chat("I've reached my destination")
                            self.should_detect = False
                    elif direction == 'west':
                        if x < spawn_x - walkrange:
                            self.chat("I've reached my destination")
                            self.should_detect = False

            self.clear_effects()
            self.clearControlStates()

            print(f"Length of imglist: {len(imglist)}  Length of value list: {len(self.detection_list)}")
            time.sleep(2)
            if not len(imglist) == len(self.detection_list):
                print("Lists are not the same length... something went wrong")
                return

            self.change_gamemode(0)
            self.save_detection_data(test=test)
            imgs_to_video(imglist, self.video_out, label=True, list=self.detection_list)

            ensure_dir_exists(self.detect_folder_out)
            for i in range(len(imglist)):
                save_img(imglist[i], pov_out_path, i, self.detection_list[i],
                    framenum=False, 
                    label=False, 
                    grayscale=True, 
                    transpose=False, 
                    display=False, 
                    scalar=1
                    )
            
            self.is_detecting = False

    # Data Gathering
    def take_player_pics(self, num_pics, filepath):
        if not hasattr(self, 'pov'):
            self.chat("Please wait for the viewer to load")
            print("Please wait for the viewer to load")
        else:
            self.tp_to_target_player()
            time.sleep(.25)
            x, y, z = self.get_bot_position()
            self.chat(f"/tp {x + 5} {y + 50} {z + 5}")
            time.sleep(.25)
            for i in range(num_pics):
                self.tp_rand_near_player(-20, 20, -20, 20, 80, True)
                time.sleep(.5)
                self.turn_to_nearest_player()
                time.sleep(.5)
                save_pov(self.pov, filepath)
                print(f"Saved picture {i+1}")

    # Data
    def compute_ncc(self, img1, img2):
        # Compute normalized cross-correlation
        result = cv.matchTemplate(img1, img2, cv.TM_CCORR_NORMED)
        _, max_val, _, _ = cv.minMaxLoc(result)
        return max_val
    
    def compute_pwc(self, img1, img2):
        # Flatten the images to 1D arrays
        img1_flat = img1.flatten()
        img2_flat = img2.flatten()

        # Compute Pearson's correlation coefficient
        correlation = np.corrcoef(img1_flat, img2_flat)[0, 1]
        return correlation
    
    def save_correlation_data(self):
        with open(self.corrs_out, 'w') as f:
            for i, (ncc, pwc, avg) in enumerate(zip(self.ncc_list, self.pwc_list, self.avg_corr_list)):
                f.write(f'{i},{ncc},{pwc},{avg}\n')
    
    def save_gravity_test_data(self):
        with open(self.grav_out, 'w') as f:
            for i, (height, time) in enumerate(zip(self.fall_heights, self.fall_times)):
                f.write(f'{i},{height},{time}\n')

    def save_detection_data(self, test=False):
        start_index = 0
        path = self.detect_out
        if test:
            path = self.out_test
        try:
            with open(path, 'r') as f:
                lines = f.readlines()
                if lines:
                    last_line = lines[-1]
                    last_index = int(last_line.split(',')[0])
                    start_index = last_index + 1
        except FileNotFoundError:
            pass

        with open(path, 'a') as f:
            for i, value in enumerate(self.detection_list):
                f.write(f'{start_index + i},{value}\n')

    def save_bow_shot_data(self):
        start_index = 0
        path = self.bow_shot_calculation_test_out

        header = ['index', 'pitch', 'height_difference', 'distance']

        try:
            with open(path, 'r', newline='') as f:
                reader = csv.reader(f)
                lines = list(reader)
                if lines and len(lines) > 1:
                    last_line = lines[-1]
                    last_index = int(last_line[0])
                    start_index = last_index + 1
        except FileNotFoundError:
            pass

        with open(path, 'a', newline='') as f:
            writer = csv.writer(f)

            if start_index == 0:
                writer.writerow(header)

            for i in range(len(self.pitches)):
                writer.writerow([
                    start_index + i,
                    self.pitches[i],
                    self.height_difference[i],
                    self.distances[i]
                ])

    def save_rewards(self):
        start_index = 0
        try:
            with open(self.rewards_out, 'r') as f:
                reader = csv.reader(f)
                lines = list(reader)
                if lines:
                    last_line = lines[-1]
                    last_index = int(last_line[0])
                    start_index = last_index + 1
        except FileNotFoundError:
            pass

        with open(self.rewards_out, 'a', newline='') as f:
            writer = csv.writer(f)
            for i, value in enumerate(self.rewards):
                if isinstance(value, torch.Tensor):
                    writer.writerow([start_index + i, value.item()])
                else:
                    writer.writerow([start_index + i, value])

    # Recording
    def record_indeterminant(self):
        if not hasattr(self, 'pov'):
                self.chat("Please wait for the viewer to load")
                print("Please wait for the viewer to load")
        else:
            self.chat("Recording now...")
            imglist = []
            self.should_record = True    
            while self.should_record:
                add_pov_screenshot(imglist, self.pov)
                time.sleep(.00075)

            imgs_to_video(imglist, self.video_out)

    def record(self, num_of_frames):
        if not hasattr(self, 'pov'):
                self.chat("Please wait for the viewer to load")
                print("Please wait for the viewer to load")
        else:
            self.chat("Recording now...")
            imglist = []
            i = 0
            for _ in range(num_of_frames):
                add_pov_screenshot(imglist, self.pov)

            imgs_to_video(imglist, self.video_out)
            self.chat("Recording finished.")

    # Bot positional control
    def set_spawn_point(self, x, y, z):
        self.chat(f"/spawnpoint {self.bot.username} {x} {y} {z}")

    def force_respawn(self):
        self.chat(f'/kill {self.bot.username}')

    def reset_orientation(self, lookDirection, direction):
        self.force_respawn()
        self.should_look = False
        time.sleep(.5)

        if lookDirection == 'down':
            self.look_down()
        else:
            self.look_ahead()
        time.sleep(.1)

        if direction == 'north':
            self.look_north()
        elif direction == 'west':
            self.look_west()
        elif direction == 'south':
            self.look_south()
        elif direction == 'east':
            self.look_east()
        time.sleep(.1)

    def tp_up_random(self, grav_test=True, min_h=12, max_h=256):
        self.force_respawn()
        time.sleep(.1)

        h = rnd.randrange(min_h, max_h, 1)
        self.fill_one_block_same_x_z(h)
        time.sleep(.25)
        self.ascend()
        time.sleep(.75)

        if grav_test:
            block_pos_x = self.bot.entity.position.x
            block_pos_z = self.bot.entity.position.z
            time.sleep(1)

            self.look_north()
            self.look_down_at_feet()
            time.sleep(.5)
            self.setControlState('forward', True)
            while not self.bot.entity.position.y < h:
                time.sleep(.0001)
            start_time = time.time()
            self.clearControlStates()
            self.chat(f"Falling from a y positon of {h} blocks")
            self.chat(f"/fill {block_pos_x} {h} {block_pos_z} {block_pos_x} {h} {block_pos_z} air")

            i = 0
            while not self.bot.entity.position.y == 2:
                time.sleep(.000001)
                i += 1
                if i % 400 == 0:
                    self.chat("falling...")
            end_time = time.time()

            d = end_time - start_time
            s = h - 2

            self.chat(f"~~~ Fall Distance: {s}, Duration: {d:.4f} ~~~")
            print(f"Fall Distance: {s}, Duration: {d:.4f}")

            self.fall_heights.append(s)
            self.fall_times.append(d)

    # Bot action functions
    def jump_once(self):
        buffer = 0
        while not self.bot.entity.onGround:
            time.sleep(.01)
            buffer += 1
            if buffer > 50: 
                self.chat(f"jump buffer {buffer}")
                return
        self.setControlState('jump', True)
        self.setControlState('jump', False)

    def jump_high(self):
        buffer = 0
        while not self.bot.entity.onGround:
            time.sleep(.01)
            buffer += 1
            if buffer > 50: 
                self.chat(f"high jump buffer {buffer}")
                return
        self.chat(f'/effect {self.bot.username} jump_boost 1 2')
        self.setControlState('jump', True)
        self.setControlState('jump', False)

    def look_from_pitch_degrees(self, pitch_degree):
        self.look(self.bot.entity.yaw, math.radians(pitch_degree), True)

    def look_from_yaw_degrees(self, yaw_degree):
        self.look(math.radians(yaw_degree), self.bot.entity.pitch, True)

    def look_down(self):
        self.look(self.bot.entity.yaw, math.radians(-50), True)

    def look_down_at_feet(self):
        self.look(self.bot.entity.yaw, math.radians(-88.5), True)

    def look_straight_down(self):
        self.bot.lookAt(self.bot.entity.position, True)

    def look_ahead(self):
        self.look(self.bot.entity.yaw, 0, True)

    def look_north(self):
        self.look(0, self.bot.entity.pitch, True)

    def look_south(self):
        self.look(math.radians(180), self.bot.entity.pitch, True)

    def look_east(self):
        self.look(math.radians(-90), self.bot.entity.pitch, True)

    def look_west(self):
        self.look(math.radians(90), self.bot.entity.pitch, True)

    def turn_around(self):
        yaw = self.bot.entity.yaw
        pitch = self.bot.entity.pitch
        self.look(yaw + math.pi, pitch, True)

    def continuously_look_at_nearest_entity(self):
        self.should_look = True
        i = 0
        while self.should_look:
            i += 1
            nearest_entity = self.bot.nearestEntity()
            if nearest_entity:
                try:
                    y = 0
                    entity_type = nearest_entity.type 
                    entity_name = nearest_entity.name
                    if entity_type and entity_name:
                        if entity_type == 'player':
                            y = 1.5
                            self.bot.lookAt(nearest_entity.position.offset(0, y, 0), True)
                        else:
                            self.bot.lookAt(nearest_entity.position, True)
                        if i % 250 == 0:
                            print(f"looking at {entity_name}, type: {entity_type}")
                except Exception as e:
                    self.chat(f"Something weird happened: {e}")
                    print(f"Something weird happened: {e}")
            time.sleep(0.01)

    def turn_to_nearest_entity(self):
        nearest_entity = self.bot.nearestEntity()
        if nearest_entity:
            try:
                y = 0
                entity_type = nearest_entity.type 
                entity_name = nearest_entity.name
                if entity_type and entity_name:
                    if entity_type == 'player':
                        y = 1.5
                        self.bot.lookAt(nearest_entity.position.offset(0, y, 0), True)
                    else:
                        self.bot.lookAt(nearest_entity.position, True)
            except Exception as e:
                self.chat(f"Something weird happened: {e}")
                print(f"Something weird happened: {e}")

    def turn_to_nearest_player(self):
        self.bot.lookAt(self.p_entity.position.offset(0, 1.5, 0), True)

    def face_same_direction_as_player(self):
        self.bot.look(self.p_yaw, self.p_pitch, True)

    def shoot_bow(self, indet=False, draw_time=1.5):
        mainHand, offHand = self.check_for_item_in_hands('bow')
        if mainHand or offHand:
            self.should_aim = True
            self.is_aiming = True
            if mainHand:
                self.bot.activateItem()
            else:
                self.bot.activateItem(True)
            if indet:
                while self.should_aim:
                    time.sleep(.01)
            else: 
                time.sleep(draw_time)
            self.should_aim = False
            self.is_aiming = False
            self.bot.deactivateItem()
        else:
            print("No bow to shoot with")

    def swap_hands(self):
        mainhand_item = self.bot.heldItem
        offhand_item = self.bot.inventory.slots[45] 

        if mainhand_item and offhand_item:
            self.bot.equip(mainhand_item, 'off-hand')
            self.bot.equip(offhand_item, 'hand')
        elif mainhand_item:
            self.bot.equip(mainhand_item, 'off-hand')
        elif offhand_item:
            self.bot.equip(offhand_item, 'hand')
        else:
            print("No items to swap.")

    def clear_inventory(self):
        for slot in range(0, 46):
            item = self.bot.inventory.slots[slot]
            if item:
                self.bot.tossStack(item)

    # Info functions
    def get_bot_position(self, x=True, y=True, z=True):
        return tuple(v for v, include in [(self.bot.entity.position.x, x), (self.bot.entity.position.y, y), (self.bot.entity.position.z, z)] if include)
    
    def get_bot_yaw_pitch_degrees(self, yaw=True, pitch=True):
        return tuple(v for v, include in 
                     [(math.degrees(self.bot.entity.yaw)+180, yaw), 
                      (math.degrees(self.bot.entity.pitch), pitch)] 
                      if include)
    
    def get_usable_bot_yaw_pitch_degrees(self):
        return self.get_yaw_360(), math.degrees(self.bot.entity.pitch)
    
    def get_yaw_360(self):
        yaw = math.degrees(self.bot.entity.yaw)%360
        return yaw

    def is_bot_underwater_or_in_lava(self):
        feet_position = self.bot.entity.position
        head_position = self.bot.entity.position.offset(0, 1, 0)
        
        feet_block = self.bot.blockAt(feet_position)
        head_block = self.bot.blockAt(head_position)

        if feet_block.name in ['water', 'flowing_water', 'lava', 'flowing_lava'] or head_block.name in ['water', 'flowing_water', 'lava', 'flowing_lava']:
            return True
        return False

    def check_for_item_in_hands(self, name):
        mainHand = False
        offHand = False
        item_id = self.mcData.itemsByName[name].id
        if not item_id:
            print(f"No item exists with name: {name}")
            return
        mainhand_item_id = self.bot.heldItem
        offhand_item_id = self.bot.inventory.slots[45]

        if mainhand_item_id and mainhand_item_id.type == item_id:
            mainHand = True
            return mainHand, offHand
        elif offhand_item_id and offhand_item_id.type == item_id:
            offHand = True
            return mainHand, offHand
        else:
            print(f"No {name} found in either hand.")
            return mainHand, offHand

    # Command functions
    def change_gamemode(self, mode):
        self.chat(f"/gamemode {mode}")

    def clear_effects(self):
        self.chat(f"/effect {self.bot.username} clear")
    
    def fill_one_block(self, x, y, z, block='bedrock'):
        self.chat(f"/fill {x} {y} {z} {x} {y} {z} {block}")

    def fill_one_block_same_x_z(self, y, block='bedrock'):
        self.chat(f"/fill ~ {y} ~ ~ {y} ~ {block}")

    def create_hollow_cylinder(self, radius=5, height_above=1, height_below=0, base=False):
        x, y, z = self.get_bot_position()
        if height_below > 0:
            time.sleep(.5)
            self.fill_one_block_same_x_z(y-height_below-1)
            time.sleep(.1)
            self.chat(f"/tp {x} {y-height_below} {z}")
            time.sleep(.25)
        self.chat(f"//hcyl bedrock {radius} {height_above+height_below}")
        self.chat(f"//cyl bedrock {radius}")
        time.sleep(.25)
        self.chat(f"/tp {x} {y} {z}")

    def undo(self):
        self.chat("//undo")

    def undo_range(self):
        self.undo()
        self.chat(f"/fill {self.myx} {7} {self.myz} {self.myx} {255} {self.myz} air")
        self.fill_one_block(self.tarx, self.tary-2, self.tarz, 'air')
        self.fill_one_block(self.tarx, self.tary-1, self.tarz, 'air')
        self.fill_one_block(self.tarx, self.tary, self.tarz, 'air')

    def ascend(self):
        self.chat("/ascend")

    def tp_to_target_player(self):
        self.chat(f"/tp {self.target_player_name}")

    def tp_rand_near_player(self, min_x, max_x, min_z, max_z, y, wait_for_ground=True):
        tx, ty, tz = self.p_pos
        tp_x = rnd.randrange(min_x, max_x)
        tp_x = tx + tp_x
        tp_z = rnd.randrange(min_z, max_z)
        tp_z = tz + tp_z
        
        self.chat(f"/tp {tp_x} {y} {tp_z}")

        if wait_for_ground:
            time.sleep(.5)
            while not self.bot.entity.onGround:
                time.sleep(.25)

    def swap_places(self):
        x, y, z = self.get_bot_position()
        self.chat(f"/tp {self.target_player_name}")
        self.chat(f"/tp {self.target_player_name} {x} {y} {z}")

    def delete_arrows(self):
        self.chat("/kill @e[type=arrow]")

    def delete_items(self):
        self.chat("/kill @e[type=item]")

    def delete_all_entities(self):
        self.chat("/kill @e")

    # Core functions
    def clearControlStates(self):
        self.bot.clearControlStates()
        
    def setControlState(self, *args):
        self.bot.setControlState(*args)
        
    def chat(self, *args):
        self.bot.chat(*args)

    def look(self, *args):
        self.bot.look(*args)
        
    def attack(self, *args):
        self.bot.attack(*args)    

    def end(self):
        self.pov.quit()
        self.bot.end()
#endregion

run_bot = create_run_bot(mlmcbot)
#endregion

if __name__ == "__main__":
    archer, dummy = launch_default_bot_group(
        run_bot,
        [
            {"name": "tester", "sentient": True},
            {"name": "rl_target", "sentient": False},
        ],
        startup_delay=3,
        startup_message="Starting up!",
    )
