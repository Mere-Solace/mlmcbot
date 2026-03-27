import os, socket, time, math
import sys
from pathlib import Path
import random as rnd
import numpy as np
import cv2 as cv
import pandas as pd
import seaborn as sns

from cv2 import resize
from io import BytesIO

import matplotlib.pyplot as plt
import matplotlib.pyplot as plt

from selenium import webdriver
from selenium.webdriver.firefox.options import Options

from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_paths import *

def transpose(matrix):
    transpose = np.transpose(matrix)
    return transpose

def fetch_image(filepath, convertColor=True):
    img = cv.imread(filepath)
    if img is None:
        print(f"Error: Unable to load image at {filepath}")
        return
    if convertColor:
        img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
    return img

def display_image(image, scale_factor=5):
    height, width = image.shape[:2]
    aspect_ratio = width / height
    figsize = (scale_factor * aspect_ratio, scale_factor) 
    fig, ax = plt.subplots(figsize = figsize)
    fig.subplots_adjust(left = 0, right = 1, top = 1, bottom = 0)

    ax.imshow(image, cmap = 'gray')
    ax.axis('off')

    plt.show()

def image_to_grayscale(image):
    grayscale_image = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    return grayscale_image

def normalize_image(grayscale_image):
    normalized_image = np.float32(grayscale_image) / 255.0
    return normalized_image

def generate_masks(normalized_image):
    mask1 = normalized_image < 0.3
    mask2 = (normalized_image >= 0.3) & (normalized_image < 0.7)
    mask3 = normalized_image >= 0.7
    return mask1, mask2, mask3

# Auxiliary Functions
def generate_unique_filename(filepath, startnum=0, parenthesis=True):
    base_path = os.path.dirname(filepath)
    base_name, extension = os.path.splitext(os.path.basename(filepath))

    counter = startnum
    if startnum == 0:
        unique_name = f'{base_name}{counter}{extension}'
        counter += 1
    else:
        unique_name = f'{base_name}{extension}'
    while os.path.exists(os.path.join(base_path, unique_name)):
        if parenthesis:
            unique_name = f'{base_name}({counter}){extension}'
        else:
            unique_name = f'{base_name}{counter}{extension}'
        counter += 1
    return os.path.join(base_path, unique_name)

# Display Constants
FONT                        = cv.FONT_HERSHEY_SIMPLEX
FRAME_NUMBER_POSITION       = (5,12)
LABEL_VALUE_POSITION        = (5,40)
FONT_COLOR                  = (255,150,50)
LABEL_FONT_COLOR            = (51,255,51)
FONT_SCALE                  = .5
LABEL_FONT_SCALE            = .75
THICKNESS                   = 1
LINE_TYPE                   = 2
EMPTY                       = []
# Generates avi from list of images and saves to vname
# Choose codec according to format needed
def imgs_to_video(obslist, filepath, label=False, list=EMPTY, fps=8, codec='mp4v'):
    ratio = obslist[0].shape[0]/obslist[0].shape[1]
    r = obslist[0].shape[0]
    c = int(round(r/ratio,0))

    out_path = generate_unique_filename(filepath, 1)

    fourcc = cv.VideoWriter_fourcc(*codec)
    video = cv.VideoWriter(out_path, fourcc, fps, (c, r))

    i = 0
    for j in obslist:
        img = j
        img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
        img = cv.resize(img,(c,r))
        img = cv.putText(
            img,str(i),
            FRAME_NUMBER_POSITION, 
            FONT,
            FONT_SCALE,
            FONT_COLOR,
            THICKNESS,
            LINE_TYPE
        )
        if label:
            img = cv.putText(
                img, str(list[i]),
                LABEL_VALUE_POSITION,
                FONT,
                LABEL_FONT_SCALE,
                LABEL_FONT_COLOR,
                THICKNESS,
                LINE_TYPE
            )
        video.write(img)
        i += 1
        if i % 5 == 0:
            print(f"({i})working...")

    cv.destroyAllWindows()
    video.release()
    print(f"Video saved to {out_path}")

def save_img(image, filepath, frame=0, value=0, framenum=False, label=False, grayscale=False, transpose=False, display=False, scalar=100):
    ratio = image.shape[0]/image.shape[1]
    r = image.shape[0]*scalar
    c = int(round(r/ratio,0))

    out_path = generate_unique_filename(filepath, 0, False)

    img = image
    img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
    img = cv.resize(img,(c,r))
    if framenum:
        frame_pos_x = FRAME_NUMBER_POSITION[0]*scalar
        frame_pos_y = FRAME_NUMBER_POSITION[1]*scalar
        frame_pos = (frame_pos_x, frame_pos_y)
        img = cv.putText(
            img,str(frame),
            frame_pos, 
            FONT,
            FONT_SCALE*scalar,
            FONT_COLOR,
            THICKNESS*scalar,
            LINE_TYPE
        )
    if label:
        value_pos_x = LABEL_VALUE_POSITION[0]*scalar
        value_pos_y = LABEL_VALUE_POSITION[1]*scalar
        value_pos = (value_pos_x, value_pos_y)
        img = cv.putText(
            img, str(value),
            value_pos,
            FONT,
            LABEL_FONT_SCALE*scalar,
            LABEL_FONT_COLOR,
            THICKNESS*scalar,
            LINE_TYPE
        )
    
    if grayscale:
        img = image_to_grayscale(img)

    if transpose:
        img = transpose(img)

    cv.imwrite(out_path, img)
    print(f"Image saved to {out_path}")

    if display:
        cv.imshow('Image', img)
        cv.waitKey(0)
        cv.destroyAllWindows()

def add_pov_screenshot(povlist, browser, xres=200, yres=100):
    png = browser.get_screenshot_as_png()
    img = Image.open(BytesIO(png)).convert('RGB')
    img = cv.resize(np.asarray(img), (xres, yres))
    
    povlist.append(img)
    print(f"Screenshot added to list. Current list size: {len(povlist)}")

def get_pov(browser, xres=512, yres=256):
    png = browser.get_screenshot_as_png()
    img = Image.open(BytesIO(png))
    img = cv.resize(np.asarray(img), (xres, yres))
    img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
    return img

def save_pov(browser, filepath, xres=512, yres=512):
    png = browser.get_screenshot_as_png()
    img = Image.open(BytesIO(png)) #.convert('RGB')
    img = cv.resize(np.asarray(img), (xres, yres))
    img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
    out_path = generate_unique_filename(filepath, 0, False)
    cv.imwrite(out_path, img)
    print(out_path)

def open_browser(vport):
    firefox_options = Options()
    firefox_options.headless = True
    firefox_options.add_argument('--headless')
    browser = webdriver.Firefox(options = firefox_options)
    url = f'http://localhost:{vport}'
    browser.get(url)
    time.sleep(3)
    print(f"Up and running at http://localhost:{vport}")
    return browser

def is_port_in_use(port):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.connect(('localhost', port))
        # Connection successful, port is in use
        return True
    except ConnectionRefusedError:
        # Connection failed, port is available
        return False
    finally:
        sock.close()

def is_within_range(value, target, tolerance):
    return target - tolerance <= value <= target + tolerance

def delete_existing_dir(filepath):
    if os.path.exists(filepath):
        os.remove(filepath)
        print(f"Deleted existing file: {filepath}")

def ensure_dir_exists(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)

def delete_all_items_in_folder(folder_path):
    if os.path.exists(folder_path):
        for item_name in os.listdir(folder_path):
            item_path = os.path.join(folder_path, item_name)
            try:
                os.unlink(item_path)
                print(f"Deleted {item_path}")
            except Exception as e:
                print(f"Failed to delete {item_path}. Reason: {e}")
    else:
        print(f"The folder {folder_path} does not exist.")

def distance_3D(x1, y1, z1, x2, y2, z2):
    return math.sqrt((x2 - x1)**2 + (y2 - y1)**2 + (z2 - z1)**2)

def distance_2D(x1, x2, z1, z2):
    return math.sqrt((x2 - x1)**2 + (z2 - z1)**2)

def yaw_pitch_to_vector(yaw, pitch):
    yaw = math.radians(yaw)
    pitch = math.radians(pitch)
    x = math.cos(yaw) * math.cos(pitch)
    y = math.sin(pitch)
    z = math.sin(yaw) * math.cos(pitch)
    return np.array([x, y, z])

def random_outer_ring(radius, max_val):
    val = rnd.randrange(-max_val, max_val)
    if val > abs(radius):
        return val
    return val+radius if val>0 else val-radius

#region Plotting
# Constants
DETECTION_IMAGE_FOLDER = DETECTION_POVS_DIR

def plot_correlation(filepath=CORRELATION_DATA_FILEPATH):
    indices = []
    ncc_values = []
    pwc_values = []
    avg_corr_values = []

    with open(filepath, 'r') as f:
        for line in f:
            i, ncc, pwc, avg_corr = line.strip().split(',')
            indices.append(int(i))
            ncc_values.append(float(ncc))
            pwc_values.append(float(pwc))
            avg_corr_values.append(float(avg_corr))

    plt.figure(figsize=(10, 5))
    
    plt.plot(indices, avg_corr_values, label='Average Correlation', color='g', linestyle='-')
    
    plt.xlabel('Frame Index')
    plt.ylabel('Correlation Value')
    plt.title('Correlation over Time')
    plt.legend()
    
    plt.ylim(0, 1.1)
    
    plt.xticks(np.arange(min(indices), max(indices) + 1, 5))
    
    plt.grid(True)
    plt.show()

def plot_grav_data_and_regression(filepath=GRAV_DATA_FILEPATH):
    indices = []
    fall_heights = []
    fall_times = []

    with open(filepath, 'r') as f:
        for line in f:
            i, h, d = line.strip().split(',')
            indices.append(int(i))
            fall_heights.append(int(h))
            fall_times.append(float(d))

    fall_times_squared = [time ** 2 for time in fall_times]

    X = np.array(fall_heights).reshape(-1, 1)
    y = np.array(fall_times_squared) 

    model = LinearRegression(fit_intercept=True).fit(X, y)

    slope = model.coef_[0]
    accel_due_to_grav = 2/slope

    print(f"Estimated acceleration due to gravity in MC: {accel_due_to_grav:.4f} blocks/s**2")

    y_prediction = model.predict(X)

    plt.figure(figsize=(10, 5))
    plt.xlabel('Fall Height (blocks)')
    plt.ylabel('Fall Time (seconds**2)')
    plt.title('Fall Time**2 vs Fall Height')

    plt.scatter(fall_heights, fall_times_squared, color='green', marker='s')
    plt.plot(X, y_prediction, color='blue', linewidth=2, label='Regression Line')

    plt.xticks(np.arange(0, max(fall_heights) + 50, 50))
    plt.grid(True, linestyle=':', linewidth=0.5, color='gray')
    plt.show()

def run_detection_logistic_regression(image_folder=DETECTION_IMAGE_FOLDER, data_filepath=DETECTION_DATA_FILEPATH):
    indices = []
    values = []
    images = []
    zeroes = 0
    ones = 0
    
    with open(data_filepath, 'r') as f:
        for line_num, line in enumerate(f):
            i, v = line.strip().split(',')
            indices.append(int(i))
            values.append(int(v))
            if int(v) == 0:
                zeroes += 1
            elif int(v) == 1:
                ones += 1

    ratio = zeroes // ones
    excess = zeroes - (ones * ratio)
    print(f"0's: {zeroes}, 1's: {ones}")
    print(f"Approximate ratio of 0's to 1's: {ratio}:1")
    if excess > 0:
        print(f"Multiplying instances of 1's by {ratio}")
        print(f"Randomly culling {excess} instances of 0's\n")
    else:
        print()

    to_add = ratio - 1
    new_indices = indices.copy()
    new_values = values.copy()
    
    for i, value in enumerate(values):
        if value == 1:
            for _ in range(to_add):
                new_indices.append(indices[i])
                new_values.append(value)

    zero_indices = [i for i, v in enumerate(new_values) if v == 0]
    to_remove = rnd.sample(zero_indices, excess)
    
    final_indices = [index for i, index in enumerate(new_indices) if i not in to_remove]
    final_values = [value for i, value in enumerate(new_values) if i not in to_remove]

    zeroes = 0
    ones = 0
    for i in range(len(final_values)):
        if int(final_values[i]) == 0:
            zeroes += 1
        elif int(final_values[i]) == 1:
            ones += 1 
        print(f"Index: {final_indices[i]}, Value: {final_values[i]}")
    print(f"0's: {zeroes}, 1's: {ones}\n")

    for index in final_indices:
        image_path = os.path.join(image_folder, f"f{index}.png")
        img = fetch_image(image_path, convertColor=False)
        if img is not None:
            img = image_to_grayscale(img)
            img = normalize_image(img)
            img = resize(img, (200, 100))
            img = img.flatten()
            images.append(img)
            print(f"~f{index} --- Index: {index}, Value: {final_values[final_indices.index(index)]}")
        else:
            print("Image does not exist. Cannot complete task.")
            return
        
    print(f"Total images read: {len(images)}")

    if not len(final_indices) == len(final_values) == len(images):
        print(f"Something went wrong... list lengths are not equal:\nindices:{len(final_indices)}\nvalues: {len(final_values)}\nimages: {len(images)}")
        return
    
    X = np.array(images)
    y = np.array(final_values)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=16)

    log_reg = LogisticRegression(random_state=16, max_iter=1000)
    log_reg.fit(X_train, y_train)

    y_train_pred = log_reg.predict(X_train)
    y_test_pred = log_reg.predict(X_test)
    print()
    print('Logistic Regression - training acc: {:.2f}'.format(accuracy_score(y_train, y_train_pred)))
    print('Logistic Regression - test acc: {:.2f}'.format(accuracy_score(y_test, y_test_pred)))

    print()
    print(classification_report(y_test, y_test_pred, target_names=['class 0', 'class 1']))

    cnf_matrix = confusion_matrix(y_test, y_test_pred)
    print(cnf_matrix)

    class_names = [0, 1]
    fig, ax = plt.subplots(figsize=(8, 6))
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names)
    plt.yticks(tick_marks, class_names)
    sns.heatmap(pd.DataFrame(cnf_matrix), annot=True, cmap="PuBu", fmt='g')
    ax.xaxis.set_label_position("top")
    plt.title('Confusion matrix', y=1.075)
    plt.ylabel('Actual label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.show()

def create_scan_plot():
    time.sleep(5)
    while not os.path.exists(CORRELATION_DATA_FILEPATH):
        time.sleep(1)
        
    time.sleep(1)
    plot_correlation()

def create_grav_plot():
    time.sleep(5)
    while not os.path.exists(GRAV_DATA_FILEPATH):
        time.sleep(1)

    time.sleep(1)
    plot_grav_data_and_regression()
#endregion
