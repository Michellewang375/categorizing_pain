import os
import json
import torch
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import transforms
from models.ResNet import resnet50


def load_model(model_weights_path, num_classes):
    model = resnet50(num_classes=num_classes)
    model.load_state_dict(torch.load(model_weights_path), strict=False)
    model.eval()
    return model


def preprocess_image(img, data_transform):
    img = img.convert("RGB")
    # img = img.convert("L")

    img = data_transform(img)
    return img


def predict_image(model, img, class_indict):
    img = torch.unsqueeze(img, dim=0)
    with torch.no_grad():
        output = model(img)
        probabilities = torch.softmax(output, dim=1)
        predicted_class = torch.argmax(probabilities, dim=1).item()

    class_name = class_indict[str(predicted_class)]
    confidence = probabilities[0, predicted_class].item()
    return class_name, confidence


def main():
    IMAGE_SIZE = (240, 352)
    data_transform = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    # mild:轻度  moderate:中度 nopain:无痛 severe:严重 very_severe:非常严重
    # Load class indices
    try:
        with open('./class_indices.json', 'r') as json_path:
            class_indict = json.load(json_path)
    except Exception as e:
        print(e)
        exit(-1)

    # Load the model
    model_weights_path = "./checkpoints/epoch_14_best_acc_0.890.pth"
    model = load_model(model_weights_path, num_classes=len(class_indict))

    # Load and preprocess the images one by one
    img_folder = "./test_Delaware/White male participants/"
    img_names = os.listdir(img_folder)

    for i, img_name in enumerate(img_names):
        img_path = os.path.join(img_folder, img_name)
        img = Image.open(img_path)

        plt.figure(frameon=False)
        plt.imshow(img)
        plt.axis("off")

        img = preprocess_image(img, data_transform)

        # Predict the image
        class_name, confidence = predict_image(model, img, class_indict)
        print(img_name, class_name, confidence)
        plt.title(f"Class: {class_name}, Confidence: {confidence:.4f}")
        plt.show()


if __name__ == "__main__":
    main()
