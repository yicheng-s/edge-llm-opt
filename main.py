# main.py
import flwr as fl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from collections import OrderedDict
import numpy as np
import time
import copy
import matplotlib.pyplot as plt
import ray  # <--- 关键修复 1: 导入 ray 库以便手动关闭

# 从其他文件导入函数和类
from models import CNN, MnistCNN 
from pruning_utils import get_parameters_as_vector, set_parameters_from_vector
from client import FlowerClient, load_datasets, CustomSubset
from server import PruningFedAvg, evaluate_global_model

# --- 配置实验参数 ---
NUM_CLIENTS = 5
NUM_ROUNDS = 10      # 为了快速测试，暂时设为5轮。你可以随时增加它。
CLIENT_EPOCHS = 2
BATCH_SIZE = 32
LEARNING_RATE = 0.01
DATASET_NAME = "MNIST" # 或 "CIFAR10"
IID_DATA = False
ALPHA_DIRICHLET = 0.1

PRUNING_STRATEGIES = ["none", "magnitude", "delta_prun_mad", "update_prun_mad", "hdm_prun"]
PRUNING_THRESHOLD_PARAM = 0.9 

# 根据是否有GPU来设置设备
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# --- 存储所有实验结果的字典 ---
all_experiment_results = {}

for PRUNING_STRATEGY in PRUNING_STRATEGIES:
    print(f"\n--- Running experiment for PRUNING_STRATEGY: {PRUNING_STRATEGY} ---")

    # --- 1. 加载和划分数据集 ---
    # 返回的是轻量级的数据集子集列表
    client_datasets, testset = load_datasets(DATASET_NAME, NUM_CLIENTS, iid=IID_DATA, alpha=ALPHA_DIRICHLET)
    
    # --- 2. 初始化模型 ---
    if DATASET_NAME == "MNIST":
        initial_model = MnistCNN(num_classes=10)
    else:
        initial_model = CNN(num_classes=10)
    initial_model.to(DEVICE) 
    initial_global_weights_vector = get_parameters_as_vector(initial_model)

    # --- 3. 定义客户端工厂函数 (内存泄漏已修复的版本) ---
    def make_client_fn(client_datasets_list, device):
        def client_fn_decorated(cid: str) -> fl.client.Client:
            # 在创建新客户端前清理GPU缓存，这是一个好的实践
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # 获取该客户端专属的数据集
            client_dataset = client_datasets_list[int(cid)]
            
            # 在客户端进程内部创建 DataLoader，以解决RAM泄漏问题
            trainloader, valloader = None, None
            if client_dataset and len(client_dataset) > 0:
                train_size = int(0.8 * len(client_dataset))
                val_size = len(client_dataset) - train_size
                
                if val_size == 0:
                    train_data, val_data = client_dataset, None
                else:
                    train_data, val_data = random_split(client_dataset, [train_size, val_size])
                
                trainloader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
                if val_data:
                    valloader = DataLoader(val_data, batch_size=BATCH_SIZE)

            # 创建模型
            if DATASET_NAME == "MNIST":
                net = MnistCNN(num_classes=10)
            else:
                net = CNN(num_classes=10)
            net.to(device)
            set_parameters_from_vector(net, initial_global_weights_vector)

            # 创建客户端实例
            client = FlowerClient(cid, net, trainloader, valloader, device)
            
            return client.to_client()
            
        return client_fn_decorated

    # --- 4. 定义自定义的聚合策略 ---
    strategy = PruningFedAvg(
        pruning_strategy=PRUNING_STRATEGY,
        threshold_param=PRUNING_THRESHOLD_PARAM,
        dataset_name=DATASET_NAME,
        fraction_fit=1.0,  
        fraction_evaluate=1.0, 
        min_fit_clients=NUM_CLIENTS,
        min_evaluate_clients=NUM_CLIENTS,
        min_available_clients=NUM_CLIENTS,
        evaluate_fn=lambda r, p, c: evaluate_global_model(r, p, {
            "dataset_name": DATASET_NAME, "batch_size": BATCH_SIZE
        }),
        on_fit_config_fn=lambda server_round: {
            "epochs": CLIENT_EPOCHS, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
            "dataset_name": DATASET_NAME, "server_round": server_round
        },
    )

    # --- 5. 启动联邦学习模拟 ---
    print(f"Starting FL simulation for {PRUNING_STRATEGY} with {NUM_CLIENTS} clients.")

    history = fl.simulation.start_simulation(
        client_fn=make_client_fn(client_datasets, DEVICE),
        num_clients=NUM_CLIENTS,
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
        client_resources={"num_cpus": 1, "num_gpus": 0.25 if torch.cuda.is_available() else 0},
        # --- [最终修复] 从这里移除 "local_mode": True ---
        ray_init_args={"ignore_reinit_error": True}, 
    )

    print(f"Simulation for {PRUNING_STRATEGY} finished.")

    # --- 6. 收集并存储结果 ---
    all_experiment_results[PRUNING_STRATEGY] = {
        "global_accuracies": history.metrics_centralized.get("accuracy", []),
        "global_losses": history.metrics_centralized.get("loss", []),
        "client_metrics_per_round": strategy.metrics_aggregated_per_round
    }

    # --- 关键修复 2: 手动关闭 Ray ---
    # 在 for 循环的每次迭代结束时，强制关闭 Ray 实例以释放所有资源，
    # 特别是 GPU 资源，确保下一次实验可以正常启动。
    ray.shutdown()
    # ------------------------------------

# --- 7. 最终结果可视化 (已增强稳定性) ---
plt.figure(figsize=(20, 7))

# 绘制全局模型准确率
plt.subplot(1, 3, 1)
for strategy_name, results in all_experiment_results.items():
    if results.get("global_accuracies"):
        rounds = [r for r, _ in results["global_accuracies"]]
        accuracies = [acc for _, acc in results["global_accuracies"]]
        plt.plot(rounds, accuracies, label=f"{strategy_name} Accuracy")
plt.xlabel("Rounds")
plt.ylabel("Accuracy")
plt.title(f"{DATASET_NAME} Global Model Accuracy Comparison")
plt.grid(True)
plt.legend()

# 绘制平均客户端上传大小
plt.subplot(1, 3, 2)
for strategy_name, results in all_experiment_results.items():
    if results.get("client_metrics_per_round"):
        rounds = [m["round"] for m in results["client_metrics_per_round"]]
        upload_sizes_kb = [m["avg_upload_size_kb"] for m in results["client_metrics_per_round"]]
        plt.plot(rounds, upload_sizes_kb, label=f"{strategy_name} Avg Upload Size")
plt.xlabel("Rounds")
plt.ylabel("Avg Upload Size (KB)")
plt.title("Average Client Upload Size Comparison")
plt.grid(True)
plt.legend()

# 绘制平均客户端训练时长
plt.subplot(1, 3, 3)
for strategy_name, results in all_experiment_results.items():
    if results.get("client_metrics_per_round"):
        rounds = [m["round"] for m in results["client_metrics_per_round"]]
        fit_durations = [m["avg_fit_duration"] for m in results["client_metrics_per_round"]]
        plt.plot(rounds, fit_durations, label=f"{strategy_name} Avg Fit Duration")
plt.xlabel("Rounds")
plt.ylabel("Avg Fit Duration (s)")
plt.title("Average Client Fit Duration Comparison")
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()