import os
import json
import torch
import logging
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
from torch.utils.tensorboard import SummaryWriter
from models.ResNet import resnet34, resnet50, resnet101

# Configuration Constants
IMAGE_SIZE = (240, 352)
BATCH_SIZE = 4
VAL_BATCH_SIZE = 1
LR = 0.0001
EPOCHS = 100
LOG_DIR = './logs/classification/'
SAVE_DIR = './checkpoints/'
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def get_logger(filename, verbosity=1, name=None):
    level_dict = {0: logging.DEBUG, 1: logging.INFO, 2: logging.WARNING}
    formatter = logging.Formatter(
        "[%(asctime)s][%(filename)s][line:%(lineno)d][%(levelname)s] %(message)s"
    )
    logger = logging.getLogger(name)
    logger.setLevel(level_dict[verbosity])

    fh = logging.FileHandler(filename, "w")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    return logger


def create_model():
    net = resnet50()
    net.load_state_dict(torch.load('./pretrained/resnet50-19c8e357.pth'), strict=False)
    in_channels = net.fc.in_features
    net.fc = nn.Linear(in_channels, 5)
    net.to(DEVICE)
    return net


def main():
    print("Using {} device.".format(DEVICE))

    data_transform = {
        "train": transforms.Compose([
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.Resize(IMAGE_SIZE),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        "test": transforms.Compose([
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    }

    image_path = "./datasets/paindata"

    train_dataset = datasets.ImageFolder(root=os.path.join(image_path, "train"), transform=data_transform["train"])
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=1, pin_memory=True)
    train_num = len(train_dataset)
    print("Number of training images:", train_num)

    val_dataset = datasets.ImageFolder(root=os.path.join(image_path, "test"), transform=data_transform["test"])
    val_loader = DataLoader(val_dataset, batch_size=VAL_BATCH_SIZE, shuffle=False, num_workers=1, pin_memory=True)
    val_num = len(val_dataset)
    print("Number of validation images:", val_num)

    # Convert class labels to index dictionary and write it to a JSON file
    class_list = train_dataset.class_to_idx
    cla_dict = dict((val, key) for key, val in class_list.items())
    with open('class_indices.json', 'w') as json_file:
        json.dump(cla_dict, json_file, indent=4)

    net = create_model()

    # Use logger to save training logs
    if not os.path.exists('./logs/'):
        os.makedirs('./logs/')
    logger = get_logger('./logs/classification.log')

    # Visualize training loss
    writer = SummaryWriter(LOG_DIR)

    # Define loss function and optimizer
    loss_function = nn.CrossEntropyLoss()
    optimizer = optim.Adam(net.parameters(), lr=LR)

    best_acc = 0.0

    for epoch in range(EPOCHS):
        net.train()
        epoch_loss = 0.0
        correct_train = 0

        with tqdm(total=train_num, desc=f'Epoch {epoch + 1}/{EPOCHS}', unit='img') as pbar:
            for images, labels in train_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                logits = net(images)
                loss = loss_function(logits, labels)
                epoch_loss += loss.item()
                pbar.set_postfix(**{'loss (batch)': loss.item()})

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                _, predicted = torch.max(logits, 1)
                correct_train += (predicted == labels).sum().item()

                pbar.update(images.shape[0])

            epoch_loss /= len(train_loader)
            train_accuracy = correct_train / train_num
            writer.add_scalar("train-loss", epoch_loss, epoch)
            writer.add_scalar("train-accuracy", train_accuracy, epoch)

        # Validation
        net.eval()
        epoch_val_loss = 0.0
        correct_val = 0
        with torch.no_grad():
            for test_images, test_labels in val_loader:
                test_images, test_labels = test_images.to(DEVICE), test_labels.to(DEVICE)
                outputs = net(test_images)

                val_loss = loss_function(outputs, test_labels)
                epoch_val_loss += val_loss.item()

                _, predicted_val = torch.max(outputs, 1)
                correct_val += (predicted_val == test_labels).sum().item()

            epoch_val_loss /= len(val_loader)
            val_accuracy = correct_val / val_num
            writer.add_scalar("val-loss", epoch_val_loss, epoch)
            writer.add_scalar("val-accuracy", val_accuracy, epoch)

            logger.info('epoch: {} train_loss: {:.3f} train_accuracy: {:.3f} val_loss: {:.3f} val_accuracy: {:.3f}'.format(
                epoch + 1, epoch_loss, train_accuracy, epoch_val_loss, val_accuracy
            ))

            if val_accuracy > best_acc:
                best_acc = val_accuracy
                torch.save(net.state_dict(), f"{SAVE_DIR}epoch_{epoch + 1}_best_acc_{best_acc:.3f}.pth")
                logging.info(f'Checkpoint {epoch + 1} saved !')


if __name__ == "__main__":
    main()
