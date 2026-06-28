from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import yaml
from model.pytorch.supervisor import SAGDFNSupervisor
import model.pytorch.kan
from lib.utils import load_graph_data

import torch
import numpy as np
import random
import os

def set_seed(seed=42):
    # 1. 固定 Python 原生随机库
    random.seed(seed)
    # 2. 固定 Numpy 随机种子
    np.random.seed(seed)
    # 3. 固定 PyTorch 的 CPU 随机种子
    torch.manual_seed(seed)
    # 4. 固定 PyTorch 的 GPU 随机种子
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 5. 确保 CuDNN 使用确定性算法
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # 6. 额外环境变量设置
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"Seed set to: {seed} (Deterministic mode enabled)")

# 立即调用
set_seed(42)

def main(args):
    with open(args.config_filename) as f:
        supervisor_config = yaml.load(f,Loader=yaml.SafeLoader)
        save_adj_name = args.config_filename[11:-5]
        supervisor = SAGDFNSupervisor(save_adj_name, **supervisor_config)    # 模型初始化
        supervisor.train()   # 开始训练

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_filename', default='data/model/para_carpark.yaml', type=str,
                        help='Configuration filename for restoring the model.')
    parser.add_argument('--use_cpu_only', default=False, type=bool, help='Set to true to only use cpu.')
    args = parser.parse_args()
    main(args)  #从这里进入