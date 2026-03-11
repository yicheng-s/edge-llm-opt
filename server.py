# server.py
import flwr as fl
import torch
import torch.nn as nn
from flwr.server.strategy import FedAvg
from collections import OrderedDict
import numpy as np
from torch.utils.data import DataLoader
import copy # 确保导入 copy

# 导入模型和剪枝工具
from models import CNN, MnistCNN
from pruning_utils import get_parameters_as_vector, set_parameters_from_vector, \
                          sparse_representation_to_state_dict_from_download
from client import load_datasets


class PruningFedAvg(fl.server.strategy.FedAvg):
    """
    自定义的FedAvg策略，用于处理剪枝相关的配置和指标收集。
    """
    def __init__(self, pruning_strategy: str, threshold_param: float, dataset_name: str, **kwargs):
        super().__init__(**kwargs)
        self.metrics_aggregated_per_round = []
        self.pruning_strategy = pruning_strategy
        self.threshold_param = threshold_param
        self.dataset_name = dataset_name # 存储数据集名称以创建临时模型

    def _get_temp_model(self):
        """根据数据集名称辅助创建一个临时模型。"""
        if self.dataset_name == "MNIST":
            return MnistCNN(num_classes=10)
        return CNN(num_classes=10)

    def configure_fit(self, server_round: int, parameters: fl.common.Parameters, client_manager: fl.server.client_manager.ClientManager):
        """
        在客户端开始训练之前，配置客户端的FitIns。
        此函数通过检查参数格式来稳健地处理不同轮次的参数。
        """
        params_list = fl.common.parameters_to_ndarrays(parameters)
        temp_model = self._get_temp_model()
        temp_model_keys = list(temp_model.state_dict().keys())

        # --- FIX: Use a more robust length-based check ---
        if len(params_list) == 2 * len(temp_model_keys):
            # This must be our custom format [flag, data, flag, data, ...]
            state_dict = sparse_representation_to_state_dict_from_download(
                params_list,
                temp_model_keys,
                torch.device("cpu")
            )
        else:
            # This is the standard dense format
            state_dict = OrderedDict(
                {key: torch.from_numpy(param) for key, param in zip(temp_model_keys, params_list)}
            )
        
        temp_model.load_state_dict(state_dict)
        global_weights_vector = get_parameters_as_vector(temp_model)

        # The rest remains the same...
        config = {}
        if self.on_fit_config_fn is not None:
            config = self.on_fit_config_fn(server_round)
        
        # Add our custom parameters to the config
        config["pruning_strategy"] = self.pruning_strategy
        config["threshold_param"] = self.threshold_param
        config["server_round"] = server_round
        
        fit_ins = fl.common.FitIns(parameters, config)
        clients = client_manager.sample(
            num_clients=self.min_fit_clients, min_num_clients=self.min_fit_clients
        )
        return [(client, fit_ins) for client in clients]
    
    def configure_evaluate(self, server_round: int, parameters: fl.common.Parameters, client_manager: fl.server.client_manager.ClientManager):
        """配置客户端的评估指令。"""
        # 调用基类获取默认配置
        eval_configurations = super().configure_evaluate(server_round, parameters, client_manager)
        
        # 为每个客户端的配置添加 server_round
        for client_proxy, eval_ins in eval_configurations:
            eval_ins.config["server_round"] = server_round
            
        return eval_configurations

    def aggregate_fit(self, server_round: int, results: list[tuple[fl.server.client_proxy.ClientProxy, fl.common.FitRes]], failures: list[tuple[fl.server.client_proxy.ClientProxy, fl.common.FitRes]]):
        """
        聚合客户端的模型更新。现在从 metrics 中获取上传大小。
        """
        # 1. 从 metrics 收集指标
        fit_durations = [r.metrics["fit_duration"] for _, r in results if "fit_duration" in r.metrics]
        upload_sizes_kb = [r.metrics["upload_size_bytes"] / 1024 for _, r in results if "upload_size_bytes" in r.metrics]

        avg_fit_duration = np.mean(fit_durations) if fit_durations else 0
        avg_upload_size_kb = np.mean(upload_sizes_kb) if upload_sizes_kb else 0

        # 2. 解码所有客户端的更新
        decoded_results_for_agg = []
        temp_model = self._get_temp_model()
        temp_model_keys = list(temp_model.state_dict().keys())

        for client_proxy, fit_res in results:
            params_list = fl.common.parameters_to_ndarrays(fit_res.parameters)
            
            state_dict = sparse_representation_to_state_dict_from_download(
                params_list, temp_model_keys, torch.device("cpu")
            )
            dense_ndarrays = [val.cpu().numpy() for val in state_dict.values()]
            
            # --- *** THE FINAL FIX *** ---
            # 创建新的 FitRes 对象时，必须包含 status 参数。
            # 我们直接从原始的 fit_res 对象中获取它。
            new_fit_res = fl.common.FitRes(
                status=fit_res.status,  # <--- 添加这一行
                parameters=fl.common.ndarrays_to_parameters(dense_ndarrays),
                num_examples=fit_res.num_examples,
                metrics=fit_res.metrics,
            )
            decoded_results_for_agg.append((client_proxy, new_fit_res))

        # 3. 使用解码后的密集参数列表调用基类的聚合函数
        aggregated_parameters, metrics_aggregated = super().aggregate_fit(server_round, decoded_results_for_agg, failures)
        
        # 4. 存储和打印指标
        self.metrics_aggregated_per_round.append({
            "round": server_round,
            "avg_fit_duration": avg_fit_duration,
            "avg_upload_size_kb": avg_upload_size_kb,
        })
        print(f"Server - Round {server_round} Aggregated - Avg Fit: {avg_fit_duration:.2f}s, Avg Upload: {avg_upload_size_kb:.2f}KB")
        return aggregated_parameters, metrics_aggregated


def evaluate_global_model(server_round: int, parameters: list, config: dict):
    dataset_name = config.get("dataset_name", "CIFAR10")
    batch_size = config.get("batch_size", 32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if dataset_name == "MNIST":
        net = MnistCNN(num_classes=10)
    else:
        net = CNN(num_classes=10)
    net.to(device)

    ndarrays_params = parameters
    model_state_dict_keys = list(net.state_dict().keys())

    # --- FIX: Use a more robust length-based check here as well ---
    if len(ndarrays_params) == 2 * len(model_state_dict_keys):
        # Custom sparse format
        state_dict = sparse_representation_to_state_dict_from_download(
            ndarrays_params,
            model_state_dict_keys,
            device
        )
    else:
        # Standard dense format
        state_dict = OrderedDict(
            {key: torch.from_numpy(param).to(device) for key, param in zip(model_state_dict_keys, ndarrays_params)}
        )
    
    net.load_state_dict(state_dict)
    # ... (rest of the function is unchanged) ...
    net.eval()
    loss = 0
    correct = 0
    criterion = nn.CrossEntropyLoss()
    _, testset = load_datasets(dataset_name, num_clients=1) 
    testloader = DataLoader(testset, batch_size=batch_size)
    with torch.no_grad():
        for data, target in testloader:
            data, target = data.to(device), target.to(device)
            output = net(data)
            loss += criterion(output, target).item() * data.size(0)
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
    loss /= len(testset)
    accuracy = correct / len(testset)
    print(f"Server - Global Eval Round {server_round} - Loss: {loss:.4f}, Acc: {accuracy:.4f}")
    return loss, {"accuracy": accuracy}