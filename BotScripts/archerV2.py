from javascript import require

import time, threading, asyncio, math
import sys
from pathlib import Path
import random as rnd

from queue import Queue

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bot_runtime import create_run_bot, launch_default_bot_group
from utils import *
from discrete_rl_V2 import *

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

# RL Constants
YAW_OFFSET_LOW = 10
YAW_OFFSET_HIGH = 15
PITCH_OFFSET_LOW = 15
PITCH_OFFSET_HIGH = 20
YAW_THRESHOLD = 15
PITCH_THRESHOLD = 50
X_MIN = 15
X_MAX = 80
Z_MIN = -20
Z_MAX = 20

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
            self.target_player_name = 'target'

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

            # RL Range testing vars
            self.cur_req_yaw = 0
            self.cur_req_pitch = 0
           
            self.arrow_hit = False
            self.porcupine = False
            
            # Target Objects Info
            self.p_entity = None
            self.p_x = 0
            self.p_y = 0
            self.p_z = 0
            self.p_pos = self.p_x, self.p_y, self.p_z
            self.player_id = 0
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
            
            # Save paths
            self.detect_folder_out = DETECTION_POVS_DIR
            self.video_out = VIDEO_OUTPUT_PATH
            self.image_out = IMAGE_OUTPUT_PATH
            self.detect_out = DETECTION_DATA_FILEPATH
            self.detect_pov_out = DETECTION_POV_OUTPUT_PATH
            self.out_test = DETECTION_TEST_DATA_FILEPATH
            self.pov_out_test = DETECTION_POV_TEST_OUTPUT_PATH
            self.bow_shot_calculation_test_out = BOW_SHOT_DATA_FILEPATH
            self.rewards_out = DISCRETE_REWARDS_PATH
        else:
            # target player for the non-sentient bot
            self.target_player_name = 'archer'

        # Arrow vars
        self.arrow_pos_json = ARROW_POS_JSON_PATH
        self.arrow = None
        self.arrx = 0
        self.arry = 0
        self.arrz = 0
        self.arrow_pos = self.arrx, self.arry, self.arrz
        self.wait_for_arrow = False
        self.read_arrow_pos = False

        self.cur_health = 20.0
        self.X = 0

        # MC world-specific info:
        self.grav_coords = 256, 2, 134
        self.platform_coords = 278, 81, 141
        self.range_coords = 45, 123, -303
        self.cyl_coords = -97, 7, 26
        #self.mountain_coords = -640, 72, -2275
        self.plains_coords = -746, 73, -2455
        self.flat_range_coords = -289, 75, 112,
        # Initialize mineflayer plugins/modules
        from javascript import require, once
        self.mcData = require('minecraft-data')(self.bot.version)     
        # reference for using mcData:
        # https://github.com/PrismarineJS/node-minecraft-data/blob/master/doc/api.md

        # Begin registering events
        self.setup_event_handlers()
        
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
            x, y, z = self.flat_range_coords
            self.chat(f"/tp {x} {y} {z}")
            time.sleep(.5)
            self.chat("/spawnpoint")

        while True:
            try:
                once(self.bot, 'login')
            except Exception as e:
                print(e)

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
        self.cur_health = 20

    def on_death_handler(self, *args):
        self.clearControlStates()
        if not self.sentient:
            self.chat("ouch")
            self.chat("porcupine")

    def on_physics_tick_handler(self, *args):
        self.X += 1
        if self.X % 2.5 == 0:
            arrow_count = 0
            closest_dist = 9999999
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
                            self.arrow = entity
                            arrow_count += 1
                        elif entity and entity.type and entity.type == 'player' and self.sentient:
                            x = entity.position.x
                            y = entity.position.y
                            z = entity.position.z
                            bx, by, bz = self.get_bot_position()
                            dist_to_player = distance_3D(x, y, z, bx, by, bz)
                            if (not x == bx or not y == by or not z == bz)\
                                and dist_to_player < closest_dist:
                                closest_dist = dist_to_player
                                self.p_x = x
                                self.p_y = y
                                self.p_z = z
                                self.p_pos = self.p_x, self.p_y, self.p_z
                                self.player_id = entity_id
                                self.p_entity = entity
                                self.p_yaw = entity.yaw
                                self.p_pitch = entity.pitch
                    if arrow_count == 0:
                        self.arrow = None    
                except Exception as e:
                    print(f"Exception encountered: {e}")
            else:
                print("Entities is None or not accessible")
        else:
            if self.bot.health and self.cur_health and self.bot.health < self.cur_health:
                self.chat("ouch")
                self.cur_health = self.bot.health
                self.chat(f"I have {float(self.cur_health/2)} hearts")
            if self.bot.health and self.cur_health and self.bot.health > self.cur_health:
                self.cur_health = self.bot.health
                self.chat(f"I healed and now have {float(self.cur_health/2)} hearts")

    def on_chat_handler(self, this, sender, message, *args):
        if sender == self.bot.username:
            return # Don't handle the bots own messages
        # Chat commands
        if self.sentient:
            # Info Retrieval:
            if message == 'ouch':
                self.arrow_hit = True
            if message == 'porcupine':
                self.porcupine = True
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
            elif message == 'range test':
                threading.Thread(target=self.bow_shot_calculation_test, args=(1, True,)).start()
            elif 'range test' in message:
                parts = message.split(' ')
                if len(parts) == 3 and parts[2].strip().isdigit():
                    threading.Thread(target=self.bow_shot_calculation_test, args=(int(parts[2].strip()),)).start()
            elif message == 'end range':
                self.should_range_test = False
            elif message == 'angle test':
                self.turn_to_nearest_player()
                time.sleep(.5)
                self.cur_req_yaw, self.cur_req_pitch = self.get_usable_bot_yaw_pitch_degrees()

                new_yaw = rnd.randrange(0, 360, 1)
                new_pitch = rnd.randrange(-90, 90, 1)
                self.look_from_yaw_degrees(new_yaw)
                self.look_from_pitch_degrees(new_pitch)
                yaw, pitch = self.get_usable_bot_yaw_pitch_degrees()

                print(f"\nCurrent Yaw: {yaw}, Current Pitch: {pitch}")
                print(f"Required yaw and pitch: {self.cur_req_yaw}, {self.cur_req_pitch}")
                print(self.angular_reward(new_yaw, self.p_pos))
            elif message == 'dot test':
                self.turn_to_nearest_player()
                time.sleep(.5)
                self.cur_req_yaw, self.cur_req_pitch = self.get_usable_bot_yaw_pitch_degrees()
                yaw_offset = random_outer_ring(0, 180)
                self.look_from_yaw_degrees(self.cur_req_yaw + yaw_offset)
                pitch_offset = random_outer_ring(0, 90)
                self.look_from_pitch_degrees(self.cur_req_pitch + pitch_offset)
                time.sleep(.25)
                cur_yaw, cur_pitch = self.get_usable_bot_yaw_pitch_degrees()
                state = self.get_state(cur_yaw=cur_yaw, cur_pitch=cur_pitch)
                print(self.cur_req_yaw, self.cur_req_pitch)
                print(state)
            elif message == 'hit test':
                threading.Thread(target=self.hit_test).start()
            # Information:
            elif message == 'coords':
                position = self.bot.entity.position
                self.chat(f"I'm here: {position.x}, {position.y}, {position.z}")
            elif message == 'mc yaw':
                self.chat(f"Yaw: {self.get_usable_yaw()}")
            elif '360' in message and 'yaw' in message:
                self.chat(f"Yaw in 360 degrees: {self.get_yaw_360()}")
            elif message == 'Its gone':
                self.wait_for_arrow = False
            elif message == 'flying...':
                self.wait_for_arrow = True
            elif message == 'saved arrow pos to json':
                self.wait_for_arrow = False
                self.read_arrow_pos = True
        else: # Commands for non-sentient bots
            if message == 'testing':
                self.jump_high()
            elif message == 'ready to start another range test':
                self.chat("range test")
            elif message == 'I cant see the arrow':
                if self.arrow == None:
                    self.chat("Its gone")
                else:
                    cur_y = self.arry
                    X = 0
                    while X < 1:
                        self.chat("flying...")
                        prev_y = cur_y
                        time.sleep(1.05)
                        cur_y = self.arry
                        if is_within_range(prev_y, cur_y, .00001) or not self.arrow:
                            X += 1
                    self.save_arrow_coordinates(self.arrow_pos)
                    self.chat("saved arrow pos to json")
        if message == 'face player' or 'face' in message and 'me' in message:
            self.turn_to_nearest_entity()
        elif message == 'hjump':
            threading.Thread(target = self.jump_high).start()
        # Utility:
        elif message == 'respawn':
            self.force_respawn()
        elif message == 'end':
            self.end()
#endregion
    def save_arrow_coordinates(self, coords):
        if not (isinstance(coords, tuple) and len(coords) == 3 and all(isinstance(i, float) for i in coords)):
            raise ValueError("Input must be a tuple of three floats.")
        
        data = {
            'Arrow_x': coords[0],
            'Arrow_y': coords[1],
            'Arrow_z': coords[2]
        }
        
        with open(self.arrow_pos_json, 'w') as json_file:
            json.dump(data, json_file, indent=4)

    def read_arrow_coordinates(self):
        with open(self.arrow_pos_json, 'r') as json_file:
            data = json.load(json_file)

        coords = (
            float(data['Arrow_x']),
            float(data['Arrow_y']),
            float(data['Arrow_z'])
        )
        return coords


    def hit_test(self):
        self.chat(f"/gamemode 0 {self.target_player_name}")
        print("~~~~~~~")
        self.delete_items()
        self.porcupine = False
        self.arrow_hit = False
        self.turn_to_nearest_player()
        self.cur_req_yaw, self.cur_req_pitch = self.get_usable_bot_yaw_pitch_degrees()
        queue = Queue()
        shoot = threading.Thread(target=self.shoot_at_target, args=(self.cur_req_yaw, self.cur_req_pitch,))
        shoot.start()
        shoot.join()
        hit = queue.get()
        print(hit, self.porcupine)
        self.chat(f"/gamemode 1 {self.target_player_name}")
#region RL
    def get_state(self, cur_yaw, cur_pitch, hit, reset):
        bx, by, bz = self.get_bot_position()
        px, py, pz = self.p_pos

        if reset:
            y_diff = by-py
        else:
            y_diff = self.arry-(py+1.6)      
  
        if hit:
            arrow_to_target = 0
            bot_to_arrow = distance_3D(bx, by, bz, px, py, pz)
        else:
            x, y, z = self.arrow_pos
            arrow_to_target = distance_3D(px, py+1.6, pz, x, y, z)
            bot_to_arrow = distance_3D(bx, by+1.6, bz, x, y, z)

        cur_yaw_diff = cur_yaw - self.cur_req_yaw
        if cur_yaw_diff > 180:
            cur_yaw_diff -= 360
        elif cur_yaw_diff < -180:
            cur_yaw_diff += 360

        cur_pitch_diff = cur_pitch - self.cur_req_pitch

        return cur_yaw_diff, cur_pitch_diff, arrow_to_target, bot_to_arrow#, y_diff

    def angular_reward(self, new_yaw, new_pitch):
        required_yaw = self.cur_req_yaw
        required_pitch = self.cur_req_pitch
        yaw_difference = required_yaw - new_yaw if abs(required_yaw - new_yaw) < 180 else abs(required_yaw - new_yaw) - 360
        pitch_difference = required_pitch - new_pitch
        reward = 0
        #if abs(yaw_difference) > YAW_THRESHOLD: 
        #    reward -= abs(yaw_difference)/5 
        #else:
        #    reward += 25/(abs(yaw_difference)+1)
        
        if abs(pitch_difference) > PITCH_THRESHOLD: 
            reward -= abs(pitch_difference)/5 
        else:
            reward += 35/(abs(pitch_difference)+1)
        
        return reward

    def accuracy_reward(self):
        px, py, pz = self.p_pos
        x, y, z = self.arrow_pos
        arrow_to_target_hzntl = distance_2D(x, z, px, pz)
        return 15/(arrow_to_target_hzntl+1)

    def calculate_reward(self, hit, yaw, pitch):
        reward = 0

        if hit:
            reward += 200
        else:
            reward += self.angular_reward(yaw, pitch)
            reward += self.accuracy_reward()

        return reward

    def reset_required_angles(self):
        yaw, cur_pitch = self.get_usable_bot_yaw_pitch_degrees()
        self.turn_to_nearest_player()
        time.sleep(.5)
        self.cur_req_yaw, self.cur_req_pitch = self.get_usable_bot_yaw_pitch_degrees()
        time.sleep(.25)
        self.look_from_pitch_degrees(cur_pitch)
        self.look_from_yaw_degrees(yaw)

    def reset_environment(self):
        self.arrow_hit = False
        self.porcupine = False
        env_x, env_y, env_z = self.flat_range_coords
        self.chat(f"/tp {self.target_player_name} {env_x} {env_y} {env_z}")
        time.sleep(.25)
        self.tp_to_target_player()
        self.setControlState('forward', True)
        self.chat("1jump")
        self.chat(f"/effect {self.target_player_name} instant_health 1 250")
        self.chat(f"/effect {self.target_player_name} saturation 2 255")
        self.chat("/tp ~ 150 ~")
        time.sleep(.5)
        self.clearControlStates()
        tx, ty, tz = self.p_pos
        tp_x = rnd.randrange(X_MIN, X_MAX)
        tp_x = tx + tp_x
        tp_z = rnd.randrange(Z_MIN, Z_MAX)
        tp_z = tz + tp_z
        
        self.chat(f"/tp {tp_x} {110} {tp_z}")
        time.sleep(.25)

        while not self.bot.entity.onGround:
            time.sleep(.25)

        self.chat("face me")
        self.turn_to_nearest_player()
        time.sleep(.75)
        self.cur_req_yaw, self.cur_req_pitch = self.get_usable_bot_yaw_pitch_degrees()
        time.sleep(.25)

        #yaw_offset = random_outer_ring(YAW_OFFSET_LOW, YAW_OFFSET_HIGH)
        #self.look_from_yaw_degrees(self.cur_req_yaw + yaw_offset)
        pitch_offset = random_outer_ring(PITCH_OFFSET_LOW, PITCH_OFFSET_HIGH)
        self.look_from_pitch_degrees(self.cur_req_pitch + pitch_offset)
        time.sleep(.25)

        cur_yaw, cur_pitch = self.get_usable_bot_yaw_pitch_degrees()
        x, y, z = self.get_bot_position()
        self.delete_arrows()
        self.arrow_pos = x, y+1.6, z
        state = self.get_state(cur_yaw, cur_pitch, False, True)
        return state

    def check_for_impact(self):
        return True if self.arrow_hit else False

    def shoot_at_target(self, yaw, pitch):
        self.should_look = False
        time.sleep(.1)
        look = threading.Thread(target=self.look, args=(math.radians(yaw), math.radians(pitch),))
        look.start()
        look.join()
        shoot = threading.Thread(target=self.shoot_bow, args=(False, 1.05))
        shoot.start()
        shoot.join()
        hit = False
        try:
            cur_y = self.arry
            time.sleep(1.05)
            X = 0
            while X < 1:
                prev_y = cur_y
                time.sleep(1.05)
                cur_y = self.arry
                hit = self.check_for_impact()
                if hit:
                    return hit
                if is_within_range(prev_y, cur_y, .00001) or not self.arrow:
                    X += 1

            if not self.arrow:
                self.chat("I cant see the arrow")
            time.sleep(.1)

            while self.wait_for_arrow:
                time.sleep(1.06)

            if self.read_arrow_pos:
                self.arrow_pos = self.read_arrow_coordinates()
                self.arrx, self.arry, self.arrz = self.arrow_pos
            time.sleep(.75)
        except Exception as e:
            print(e)
        if not hit:
            hit = self.check_for_impact()
        self.delete_arrows()
        return hit

    def step(self, action):
        self.delete_items()
        self.arrow_hit = False
        self.porcupine = False
        done = False
        yaw, pitch = self.get_usable_bot_yaw_pitch_degrees()
        new_yaw, new_pitch = action[0]+yaw, action[1]+pitch
        new_yaw = new_yaw%360
        new_pitch = max(-90, min(90, new_pitch))

        hit = self.shoot_at_target(new_yaw, new_pitch)
        if hit:
            while not self.p_entity.onGround:
                time.sleep(.25)
            self.reset_required_angles()
            print("- Hit -")
            done = True

        reward = self.calculate_reward(hit, new_yaw, new_pitch)

        next_state = self.get_state(new_yaw, new_pitch, hit, False)
        return reward, next_state, done

    def train(self, num_episodes, num_steps=12):
        steps_performed = 0
        global memory
        for episode in range(num_episodes):
            ex = False
            ep_reward = 0

            try:
                state = self.reset_environment()
            except Exception as e:
                print(e)
                ex = True

            state = torch.tensor([state], dtype=torch.float32).to(device)
            for _ in range(num_steps):
                steps_performed += 1
                action = select_action(state)

                try:
                    reward, next_state, done = self.step(action)
                except Exception as e:
                    print(e)
                    ex = True

                if not ex:
                    next_state = torch.tensor([next_state], dtype=torch.float32).to(device)
                    ep_reward += reward
                    memory.push(state, action, next_state, reward)

                    # Soft update of the target network's weights
                    # θ′ ← τ θ + (1 −τ )θ′
                    target_net_state_dict = target_net.state_dict()
                    policy_net_state_dict = policy_net.state_dict()
                    for key in policy_net_state_dict:
                        target_net_state_dict[key] = policy_net_state_dict[key]*TAU + target_net_state_dict[key]*(1-TAU)
                    target_net.load_state_dict(target_net_state_dict)

                    if done:
                        break

                    state = next_state
            if not ex:
                # Perform one step of the optimization (on the policy network)
                optimize_model()
                print(f"Steps Completed: {steps_performed}")
                print(f"Reward for episode {episode+1}:  {ep_reward:.1f}")
                time.sleep(.1)
                print("saving info...")
                self.save_reward(float(ep_reward))
                save_rl_info()
                print("saved.")
            else:
                print("Exception occured during episode")
            if not self.should_range_test:
                break
        print("Training completed.")

    def bow_shot_calculation_test(self, num_episodes=20, indefinite=False):
        if not hasattr(self, 'pov'):
            self.chat("Please wait for the viewer to load")
            print("Please wait for the viewer to load")
        elif self.range_testing == True:
            self.chat("Please wait for the current test to end")
            print("Please wait for the current test to end")
        else:
            load_rl_info()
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
            if indefinite:
                time.sleep(1)
                self.chat("ready to start another range test")
#endregion

#region Functions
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
                self.tp_rand_near_player(-20, 20, -20, 20, 115, True)
                time.sleep(.5)
                self.turn_to_nearest_player()
                time.sleep(.5)
                save_pov(self.pov, filepath)
                print(f"Saved picture {i+1}")

    def save_reward(self, reward):
        with open(self.rewards_out, 'a', newline='') as csvfile:
            csvfile.write(str(reward) + '\n')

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
        try:
            self.bot.lookAt(self.p_entity.position.offset(0, 1.5, 0), True)
        except Exception as e:
            print(e)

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
    archer, target = launch_default_bot_group(
        run_bot,
        [
            {"name": "archer", "sentient": True},
            {"name": "target", "sentient": False},
        ],
        startup_delay=3,
    )
