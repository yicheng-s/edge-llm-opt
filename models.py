# models.py
import torch  # <--- *** 添加这一行 ***
import torch.nn as nn
import torch.nn.functional as F

class CNN(nn.Module):
    """
    一个用于CIFAR-10数据集的简单卷积神经网络。
    输入：3通道32x32图像
    输出：10个类别
    """
    def __init__(self, num_classes=10):
        super(CNN, self).__init__()
        # 3通道输入，32个输出通道，3x3卷积核，padding=1保持尺寸
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1) 
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        # 2x2最大池化，步长为2
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout1 = nn.Dropout(0.25)
        
        # 经过两次Conv+Pool后，32x32图像变为8x8，通道为64
        # 因此全连接层的输入特征数为64 * 8 * 8
        self.fc1 = nn.Linear(64 * 8 * 8, 128) 
        self.dropout2 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.dropout1(x)
        x = torch.flatten(x, 1) # 展平除了批量维度外的所有维度
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        return x

class MnistCNN(nn.Module):
    """
    一个用于MNIST数据集的简单卷积神经网络。
    输入：1通道28x28图像
    输出：10个类别
    """
    def __init__(self, num_classes=10):
        super(MnistCNN, self).__init__()
        # 1通道输入（灰度图像），32个输出通道
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1) 
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout1 = nn.Dropout(0.25)
        
        # 经过两次Conv+Pool后，28x28图像变为7x7，通道为64
        # 因此全连接层的输入特征数为64 * 7 * 7
        self.fc1 = nn.Linear(64 * 7 * 7, 128) 
        self.dropout2 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        return x