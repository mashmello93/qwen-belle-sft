# 功能：检查 Python、依赖版本、CUDA 和数据路径；不导入 datasets。
import sys
from importlib.metadata import PackageNotFoundError, version


def check_environment(config):
    print("Python：", sys.executable)
    missing = []
    for package in ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "tqdm"):
        try:
            print(f"{package}: {version(package)}")
        except PackageNotFoundError:
            missing.append(package)
    if missing:
        raise RuntimeError(f"缺少依赖：{missing}，请使用 dl_gpu 环境。")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，请检查 Python 环境。")
    free, total = torch.cuda.mem_get_info()
    print("GPU：", torch.cuda.get_device_name(0))
    print(f"可用/总显存：{free / 1024**3:.2f}/{total / 1024**3:.2f} GiB")
    print("数据：", config.data_path)
    if not config.data_path.is_file():
        raise FileNotFoundError(config.data_path)
