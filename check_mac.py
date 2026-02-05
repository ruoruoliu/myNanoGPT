# check_mac.py
import torch
import time

def test_speed():
    # 测试 MPS 速度
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"当前设备: {device}")
    
    # 创建两个大矩阵进行运算
    x = torch.randn(2000, 2000).to(device)
    y = torch.randn(2000, 2000).to(device)
    
    start = time.time()
    for _ in range(100):
        z = torch.matmul(x, y)
    torch.mps.synchronize() # 确保计算完成
    end = time.time()
    
    print(f"100次 2000x2000 矩阵乘法耗时: {end - start:.4f} 秒")

if __name__ == "__main__":
    test_speed()
