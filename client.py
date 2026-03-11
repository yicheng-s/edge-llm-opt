# client.py
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split, Dataset
import numpy as np
import flwr as fl
import torch.nn as nn
from torch.optim import SGD
from collections import OrderedDict
import time
import copy

# 导入模型和剪枝工具
from models import CNN, MnistCNN # 根据你的模型
from pruning_utils import get_parameters_as_vector, set_parameters_from_vector, apply_pruning, \
                          state_dict_to_sparse_representation_for_upload, \
                          sparse_representation_to_state_dict_from_download


class CustomSubset(Dataset):
    """一个包装器，用于从原始数据集中选择指定索引的子集"""
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = indices

    def __getitem__(self, idx):
        return self.dataset[self.indices[idx]]

    def __len__(self):
        return len(self.indices)


def load_datasets(dataset_name: str, num_clients: int, iid: bool = True, alpha: float = 0.1):
    """
    加载并根据IID或Non-IID策略将数据集划分到指定数量的客户端。
    
    参数:
    - dataset_name (str): 数据集名称，"MNIST" 或 "CIFAR10"。
    - num_clients (int): 客户端数量。
    - iid (bool): 是否使用IID划分。
    - alpha (float): Dirichlet分布的参数，用于控制Non-IID的程度（alpha越小，异质性越大）。
    
    返回:
    - tuple: (list[CustomSubset], Dataset) 客户端数据集列表和测试集。
    """
    if dataset_name == "MNIST":
        transform_train = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        trainset = datasets.MNIST('./data', train=True, download=True, transform=transform_train)
        testset = datasets.MNIST('./data', train=False, download=True, transform=transform_test)
        num_classes = 10
    elif dataset_name == "CIFAR10":
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        trainset = datasets.CIFAR10('./data', train=True, download=True, transform=transform_train)
        testset = datasets.CIFAR10('./data', train=False, download=True, transform=transform_test)
        num_classes = 10
    else:
        raise ValueError("Unsupported dataset. Choose 'MNIST' or 'CIFAR10'.")

    client_data_indices = [[] for _ in range(num_clients)]

    if iid:
        # IID 划分
        total_len = len(trainset)
        indices = list(range(total_len))
        np.random.shuffle(indices)
        
        partition_size = total_len // num_clients
        for i in range(num_clients):
            client_data_indices[i] = indices[i * partition_size : (i + 1) * partition_size]
        # 处理余数
        if total_len % num_clients != 0:
            client_data_indices[num_clients - 1].extend(indices[num_clients * partition_size:])
    else:
        # Non-IID 划分 (Dirichlet 分布)
        # 实现一个简化版的Dirichlet分配，确保每个客户端有数据
        # 实际FL研究中可能使用更复杂的Dirichlet或量化偏差等
        labels = np.array(trainset.targets) if hasattr(trainset, 'targets') else np.array(trainset.labels)
        
        # 为每个类别分配给客户端的比例
        min_size = 0
        while min_size < num_clients: # 确保每个客户端至少有数据
            idx_batch = [[] for _ in range(num_clients)]
            for k in range(num_classes):
                idx_k = np.where(labels == k)[0]
                np.random.shuffle(idx_k)
                
                # 为每个客户端的每个类别生成一个Dirichlet分布比例
                proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
                # 确保每个客户端分配到的样本数是整数
                proportions = (proportions * len(idx_k)).astype(int)
                
                # 分配到客户端
                for client_id in range(num_clients):
                    if proportions[client_id] > 0:
                        start_idx = sum(proportions[:client_id])
                        end_idx = sum(proportions[:client_id+1])
                        idx_batch[client_id].extend(idx_k[start_idx:end_idx].tolist())
            
            # 检查是否有客户端没有数据，如果是，重新生成比例
            min_size = min([len(batch) for batch in idx_batch])
            if min_size == 0:
                print(f"Warning: Re-generating Dirichlet distribution for alpha={alpha} as some clients have no data.")
        
        client_data_indices = idx_batch

    client_datasets = [CustomSubset(trainset, indices) for indices in client_data_indices]
    return client_datasets, testset


class FlowerClient(fl.client.NumPyClient):
    """
    Flower联邦学习客户端的实现。
    负责本地训练、剪枝和与服务器的参数交换。
    """
    
    def __init__(self, cid: str, net: nn.Module, trainloader: DataLoader, valloader: DataLoader, 
                 device: torch.device):
        self.cid = cid
        self.net = net
        # 现在直接接收自己的加载器，而不是一个列表
        self.trainloader = trainloader
        self.valloader = valloader
        self.device = device
        
        self._initial_global_weights_vector = None
        
        self.model_state_dict_keys = list(self.net.state_dict().keys())

    def get_parameters(self, config: dict):
        """
        获取模型参数，按需应用剪枝，并以可序列化的列表格式返回。
        此方法在服务器请求初始参数时被调用。
        """
        pruning_strategy = config.get("pruning_strategy", "none")
        threshold_param = config.get("threshold_param", 0.9)
        
        pruned_state_dict = apply_pruning(
            self.net, 
            pruning_strategy=pruning_strategy, 
            initial_weights_vector=self._initial_global_weights_vector,
            threshold_param=threshold_param
        )
        
        # --- *** THE FIX *** ---
        # 此函数必须只返回 NumPy 数组的列表。
        # 对于初始参数请求，上传大小这个指标是不需要的，所以我们忽略它。
        params_list, _ = state_dict_to_sparse_representation_for_upload(pruned_state_dict)
        
        return params_list

    def set_parameters(self, parameters: list):
        """
        从服务器接收参数并加载到模型中。
        """
        temp_model_keys = self.model_state_dict_keys
        
        # --- FIX: Use a more robust length-based check ---
        if len(parameters) == 2 * len(temp_model_keys):
            # This is our custom format
            state_dict = sparse_representation_to_state_dict_from_download(
                parameters, 
                temp_model_keys, 
                self.device
            )
        else:
            # This is the standard dense format
            state_dict = OrderedDict(
                {key: torch.from_numpy(param).to(self.device) for key, param in zip(temp_model_keys, parameters)}
            )

        self.net.load_state_dict(state_dict, strict=True)
        self._initial_global_weights_vector = get_parameters_as_vector(self.net)


    def fit(self, parameters: list, config: dict):
        """
        客户端在本地数据上训练模型。
        """
        self.set_parameters(parameters)
        
        epochs = config.get("epochs", 2)
        learning_rate = config.get("learning_rate", 0.01)
        server_round = config.get("server_round", 0)

        # --- *** THE FINAL FIX (Part 1/2) *** ---
        # 处理没有数据的客户端
        if self.trainloader is None:
            print(f"Client {self.cid} has no data to train on. Skipping fit phase.")
            # 直接在这里处理参数，而不是调用 get_parameters
            pruned_state_dict = apply_pruning(self.net, **config)
            current_params, upload_size = state_dict_to_sparse_representation_for_upload(pruned_state_dict)
            return current_params, 0, {"fit_duration": 0.0, "upload_size_bytes": upload_size}

        # 本地训练循环
        optimizer = SGD(self.net.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()
        
        self.net.train()
        start_time = time.time()
        for epoch in range(epochs):
            for data, target in self.trainloader:
                data, target = data.to(self.device), target.to(self.device)
                optimizer.zero_grad()
                output = self.net(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
        
        fit_duration = time.time() - start_time
        print(f"Client {self.cid} - Round {server_round} Fit duration: {fit_duration:.2f}s")

        # --- *** THE FINAL FIX (Part 2/2) *** ---
        # 训练结束后，不要调用 get_parameters。
        # 直接在这里完成剪枝和打包，以同时获得参数和上传大小。
        pruned_state_dict = apply_pruning(
            self.net, 
            pruning_strategy=config.get("pruning_strategy", "none"), 
            initial_weights_vector=self._initial_global_weights_vector,
            threshold_param=config.get("threshold_param", 0.9)
        )
        updated_params, upload_size = state_dict_to_sparse_representation_for_upload(pruned_state_dict)
        
        # 将上传大小放入metrics字典
        metrics = {"fit_duration": fit_duration, "upload_size_bytes": upload_size}
        
        num_examples = len(self.trainloader.dataset)
        return updated_params, num_examples, metrics
    
    def evaluate(self, parameters: list, config: dict):
        """
        客户端在本地验证集上评估模型。
        """
        self.set_parameters(parameters) # 加载服务器下发的全局模型
        self.net.eval() # 设置模型为评估模式
        
        loss = 0
        correct = 0
        criterion = nn.CrossEntropyLoss()
        
        server_round = config.get("server_round", "?") # 使用 '?' 作为默认值，方便调试
        
        with torch.no_grad(): # 在评估时不计算梯度
            for data, target in self.valloader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.net(data)
                loss += criterion(output, target).item()
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
        
        loss /= len(self.valloader.dataset)
        accuracy = correct / len(self.valloader.dataset)
        print(f"Client {self.cid} - Round {server_round} Eval loss: {loss:.4f}, Acc: {accuracy:.4f}")
        
        # 返回损失、样本数和准确率
        return loss, len(self.valloader.dataset), {"accuracy": accuracy}