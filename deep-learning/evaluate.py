import os
import json
import torch
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
from torchvision import transforms, datasets
from torch.utils.data import DataLoader

from models.ResNet import resnet34, resnet50, resnet101


def plot_confusion_matrix(conf_matrix, class_names):
    plt.imshow(conf_matrix, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)

    fmt = 'd'
    thresh = conf_matrix.max() / 2.
    for i in range(conf_matrix.shape[0]):
        for j in range(conf_matrix.shape[1]):
            plt.text(j, i, format(conf_matrix[i, j], fmt),
                     ha="center", va="center",
                     color="white" if conf_matrix[i, j] > thresh else "black")

    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Using {} device.".format(device))

    IMAGE_SIZE = (240, 352)

    data_transform = transforms.Compose(
        [transforms.Resize(IMAGE_SIZE),
         transforms.ToTensor(),
         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    img_path = "./datasets/paindata/"
    validate_dataset = datasets.ImageFolder(root=os.path.join(img_path, "test"), transform=data_transform)
    validate_loader = DataLoader(validate_dataset, batch_size=1, shuffle=False, num_workers=1)
    val_num = len(validate_dataset)
    print("Number of validation images:", val_num)

    try:
        json_path = open('./class_indices.json', 'r')
        class_indict = json.load(json_path)
    except Exception as e:
        print(e)
        exit(-1)
    model = resnet50(num_classes=5)
    model_weights_path = "./checkpoints/epoch_14_best_acc_0.890.pth"
    model.load_state_dict(torch.load(model_weights_path), strict=False)
    model.to(device)
    model.eval()

    true_labels_list = []
    predicted_labels_list = []

    with torch.no_grad():
        correct = 0
        for data in validate_loader:
            test_images, test_labels = data

            output = torch.squeeze(model(test_images.to(device)))
            predict = torch.softmax(output, dim=0)
            predict_cla = torch.argmax(predict).item()

            true_labels_list.append(test_labels.item())
            predicted_labels_list.append(predict_cla)

            correct += (predict_cla == test_labels.cpu().numpy()).sum().item()

    accuracy = correct / val_num

    # Compute classification metrics
    precision = precision_score(true_labels_list, predicted_labels_list, average='macro')
    recall = recall_score(true_labels_list, predicted_labels_list, average='macro')
    f1 = f1_score(true_labels_list, predicted_labels_list, average='macro')
    conf_matrix = confusion_matrix(true_labels_list, predicted_labels_list)

    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1-Score:", f1)
    print("Confusion Matrix:\n", conf_matrix)

    # Plot the Confusion Matrix
    class_names = list(class_indict.values())
    plot_confusion_matrix(conf_matrix, class_names)
    plt.show()


if __name__ == "__main__":
    main()
