import sys
# set up enviroment, 可以跨平台
sys.path.append('..')
# python interpreter searches for modules, if module not found, append the module
sys.path.append('.')
import torch.nn as nn
# helps in creating and training of the neural network

class ConvNetOrdinalLateFusion(nn.Module):
    def __init__(self, num_outputs=1, dropout=0, fc2_size=200):
        super(ConvNetOrdinalLateFusion, self).__init__()
        self.dropout = dropout
        self.dout1 = nn.Dropout2d(dropout)
        self.input_bn = nn.BatchNorm2d(2, affine=False)
        self.layer1 = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=5, stride=2), # in channel, out channel, kernel size, strides
            # nn.Conv2d - Applies a 2D convolution over an input signal composed of several input planes
            nn.BatchNorm2d(64),
            nn.ReLU())
        self.layer2 = nn.Sequential(
        # nn.Sequential -
            nn.Conv2d(64, 128, kernel_size=5, stride=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(dropout))
        self.layer3 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=5, stride=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(dropout))
        self.fc1 = nn.Linear(4608, fc2_size)
        self.fc2 = nn.Linear(fc2_size, num_outputs)
        # 全连接层

    def forward(self, x, return_features=False):
        out = self.layer1(x[:, 0:1, ...])
        out_ref = self.layer1(x[:, 1:, ...])
        out = out - out_ref
        out = nn.functional.max_pool2d(out, kernel_size=2, stride=2) # MaxPool2d(kernel_size=2, stride=2),
        out = self.dout1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        features = self.fc1(out.reshape(out.size(0), -1))
        features = nn.functional.relu(features)
        pred = self.fc2(features)
        if return_features:
            return pred, features
        else:
            return pred
