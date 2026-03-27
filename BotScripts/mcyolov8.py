from ultralytics import YOLO

import json
import os
import shutil
import sys
from pathlib import Path

import random as rnd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_paths import (
    YOLO_DATASET_DIR as YOLO_FOLDER,
    YOLO_DATA_YAML_PATH as DATA_YAML_PATH,
    YOLO_IMAGES_TRAIN_DIR,
    YOLO_JSON_DIR as JSON_PATH,
    YOLO_LABELS_TRAIN_DIR as YOLO_LABELS_PATH,
    YOLOV8_MODEL_PATH,
)

def convert_labelme_to_yolo(json_folder, output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for json_file in os.listdir(json_folder):
        if json_file.endswith('.json'):
            json_path = os.path.join(json_folder, json_file)
            with open(json_path) as f:
                data = json.load(f)

            img_width = data['imageWidth']
            img_height = data['imageHeight']
            label_path = os.path.join(output_dir, os.path.basename(data['imagePath'].replace('.png', '.txt')))
            
            # Skip conversion if the file already exists
            if os.path.exists(label_path):
                print(f"Skipping {json_file}, label file already exists.")
                continue
            
            yolo_labels = []
            for shape in data['shapes']:
                label = shape['label']
                points = shape['points']
                
                x_min = points[0][0]
                y_min = points[0][1]
                x_max = points[1][0]
                y_max = points[1][1]
                
                x_center = (x_min + x_max) / 2 / img_width
                y_center = (y_min + y_max) / 2 / img_height
                width = (x_max - x_min) / img_width
                height = (y_max - y_min) / img_height
                
                yolo_label = f"0 {x_center} {y_center} {width} {height}\n"
                yolo_labels.append(yolo_label)

            with open(label_path, 'w') as f:
                f.writelines(yolo_labels)
            print(f"Converted {json_file} to YOLO format.")

def create_missing_label_files(directory):
    # Get the list of existing label files
    existing_files = os.listdir(directory)
    existing_files = [file for file in existing_files if file.endswith('.txt')]
    existing_files = [int(file.split('p')[1].split('.')[0]) for file in existing_files]
    existing_files.sort()

    # Find missing indices
    missing_indices = []
    for i in range(existing_files[0], existing_files[-1] + 1):
        if i not in existing_files:
            missing_indices.append(i)

    # Create blank label files for missing indices
    for index in missing_indices:
        filename = f'p{index}.txt'
        file_path = os.path.join(directory, filename)
        open(file_path, 'w').close()
        print(f'Created blank label file: {filename}')

def add_to_val_from_train(percent, directory):
    train_images_folder = os.path.join(directory, 'images', 'train')
    val_images_folder = os.path.join(directory, 'images', 'val')
    train_labels_folder = os.path.join(directory, 'labels', 'train')
    val_labels_folder = os.path.join(directory, 'labels', 'val')

    train_images = os.listdir(train_images_folder)
    train_images = [file for file in train_images if file.endswith('.png')]
    train_images = [int(file.split('p')[1].split('.')[0]) for file in train_images]
    train_images.sort()
    num_images = len(train_images)
    num_selected = int(percent * num_images)
    selected_indexes = rnd.sample(train_images, num_selected)

    for index in selected_indexes:
        image_filename = f'p{index}.png'
        label_filename = f'p{index}.txt'

        image_src = os.path.join(train_images_folder, image_filename)
        label_src = os.path.join(train_labels_folder, label_filename)

        image_dst = os.path.join(val_images_folder, image_filename)
        label_dst = os.path.join(val_labels_folder, label_filename)

        shutil.move(image_src, image_dst)
        shutil.move(label_src, label_dst)

    
if __name__ == '__main__':
    print("Starting")

    #model = YOLO(YOLOV8_MODEL_PATH)

    #results = model(
        #os.path.join(YOLO_IMAGES_TRAIN_DIR, 'p324.png'))


    #model = YOLO('yolov8m.pt')
    #model.train(data=DATA_YAML_PATH, epochs=5, imgsz=512)
    #model.save(YOLOV8_MODEL_PATH)

    #convert_labelme_to_yolo(JSON_PATH, YOLO_LABELS_PATH)
    #create_missing_label_files(YOLO_LABELS_PATH)

    #add_to_val_from_train(.2, YOLO_FOLDER)
