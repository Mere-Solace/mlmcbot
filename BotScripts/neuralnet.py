from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_paths import (
    DETECTION_DATA_FILEPATH as PATH_TO_TRAIN_LABELS,
    DETECTION_POVS_DIR as PATH_TO_TRAIN_IMAGES,
    DETECTION_POVS_TEST_DIR as PATH_TO_TEST_IMAGES,
    DETECTION_TEST_DATA_FILEPATH as PATH_TO_TEST_LABELS,
    NEURAL_NET_SAVE_PATH,
)

# Define the neural network
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 29 * 13, 120)  # Adjusted the in_features
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 2)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

class CustomImageDataset(Dataset):
    def __init__(self, img_dir, labels_file, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        self.img_labels = []
        print(f"Reading labels from {labels_file}")
        with open(labels_file, 'r') as f:
            for line in f:
                parts = line.strip().split(',')
                print(f"Read line: {parts}")
                if len(parts) == 2:
                    self.img_labels.append((parts[0], int(parts[1])))
        print(f"Loaded {len(self.img_labels)} labels")
        assert len(self.img_labels) > 0, "The dataset is empty. Check the labels file and image directory."

    def __len__(self):
        return len(self.img_labels)

    def __getitem__(self, idx):
        index, label = self.img_labels[idx]
        img_name = f"f{index}.png"
        img_path = os.path.join(self.img_dir, img_name)
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label

transform = transforms.Compose([
    transforms.Resize((128, 64)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

print("Train images path:", os.path.exists(PATH_TO_TRAIN_IMAGES))
print("Train labels path:", os.path.exists(PATH_TO_TRAIN_LABELS))

batch_size = 4

if __name__ == "__main__":
    trainset = CustomImageDataset(img_dir=PATH_TO_TRAIN_IMAGES, labels_file=PATH_TO_TRAIN_LABELS, transform=transform)
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)
    testset = CustomImageDataset(img_dir=PATH_TO_TEST_IMAGES, labels_file=PATH_TO_TEST_LABELS, transform=transform)
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)

    classes = ('barrier', 'non-barrier')

    net = Net()

    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=0.001, momentum=0.9)

    # Training the network
    for epoch in range(2):
        running_loss = 0.0
        for i, data in enumerate(trainloader, 0):
            inputs, labels = data
            optimizer.zero_grad()
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            if i % 2000 == 1999:
                print(f'[{epoch + 1}, {i + 1:5d}] loss: {running_loss / 2000:.3f}')
                running_loss = 0.0

    print('Finished Training')

    torch.save(net.state_dict(), NEURAL_NET_SAVE_PATH)

# Run the following code after the model has been trained

'''# Testing the network on test data
dataiter = iter(testloader)
images, labels = next(dataiter)

# Print images

def imshow(img):
    img = img / 2 + 0.5  # unnormalize
    npimg = img.numpy()
    plt.imshow(np.transpose(npimg, (1, 2, 0)))
    plt.show()

imshow(torchvision.utils.make_grid(images))
print('GroundTruth: ', ' '.join(f'{classes[labels[j]]:5s}' for j in range(batch_size)))

outputs = net(images)
_, predicted = torch.max(outputs, 1)

print('Predicted: ', ' '.join(f'{classes[predicted[j]]:5s}' for j in range(batch_size)))

# Check the accuracy of the network on the test set
correct = 0
total = 0
with torch.no_grad():
    for data in testloader:
        images, labels = data
        outputs = net(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f'Accuracy of the network on the test images: {100 * correct // total} %')

# Check the accuracy for each class
correct_pred = {classname: 0 for classname in classes}
total_pred = {classname: 0 for classname in classes}

with torch.no_grad():
    for data in testloader:
        images, labels = data
        outputs = net(images)
        _, predictions = torch.max(outputs, 1)
        for label, prediction in zip(labels, predictions):
            if label == prediction:
                correct_pred[classes[label]] += 1
            total_pred[classes[label]] += 1

for classname, correct_count in correct_pred.items():
    accuracy = 100 * float(correct_count) / total_pred[classname]
    print(f'Accuracy for class: {classname:5s} is {accuracy:.1f} %')'''
