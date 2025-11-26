import numpy as np
import torch
import torch.nn as nn
import time
import mlflow  # ✅ BUNU EKLEDİK!
from src.utils.debugging_tools import Debugger, start_mlflow_run, CostTracker

class LinearLayer(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.debugger = Debugger(active=True)
        self.weight = nn.Parameter(torch.randn(output_dim, input_dim) * 0.02)
        self.bias = nn.Parameter(torch.zeros(output_dim))
        self.debugger.checkpoint(f"Linear layer oluşturuldu: {input_dim} -> {output_dim}")
    
    def forward(self, x):
        self.debugger.checkpoint("Linear forward başladı")
        start = time.time()
        output = torch.nn.functional.linear(x, self.weight, self.bias)
        end = time.time()
        self.debugger.checkpoint(f"Linear forward tamamlandı: {end-start:.4f}s")
        return output

def test_linear_algebra():
    """Temel linear algebra operasyonlarını test et"""
    debugger = Debugger(active=True)
    cost_tracker = CostTracker()
    
    with start_mlflow_run("linear_algebra_foundation"):
        mlflow.log_param("test_type", "linear_algebra_basics")
        
        # 1. NumPy operasyonları
        debugger.checkpoint("NumPy matris operasyonları başladı")
        a = np.random.randn(128, 64)
        b = np.random.randn(64, 32)
        
        start = time.time()
        c = np.dot(a, b)  # Matris çarpımı
        end = time.time()
        cost_tracker.track_operation("numpy_dot", start, end)
        
        # 2. PyTorch operasyonları
        debugger.checkpoint("PyTorch tensör operasyonları başladı")
        a_torch = torch.from_numpy(a)
        b_torch = torch.from_numpy(b)
        
        start = time.time()
        c_torch = torch.matmul(a_torch, b_torch)
        end = time.time()
        cost_tracker.track_operation("pytorch_matmul", start, end)
        
        # 3. Linear layer test
        debugger.checkpoint("Custom linear layer test başladı")
        linear_layer = LinearLayer(64, 32)
        input_tensor = torch.randn(128, 64)
        
        start = time.time()
        output = linear_layer(input_tensor)
        end = time.time()
        cost_tracker.track_operation("custom_linear", start, end)
        
        # Metrikleri logla
        mlflow.log_metric("numpy_dot_time", cost_tracker.operations[0]['duration'])
        mlflow.log_metric("pytorch_matmul_time", cost_tracker.operations[1]['duration'])
        mlflow.log_metric("custom_linear_time", cost_tracker.operations[2]['duration'])
        
        print("🎯 FOUNDATION TEST TAMAMLANDI!")
        print("📊 Performans Sonuçları:")
        for op in cost_tracker.operations:
            print(f"   - {op['operation']}: {op['duration']:.6f}s")
        
        return {
            "numpy_result_shape": c.shape,
            "pytorch_result_shape": c_torch.shape,
            "linear_output_shape": output.shape,
            "performance_metrics": cost_tracker.operations
        }

if __name__ == "__main__":
    results = test_linear_algebra()
    print(f"✅ Tüm testler başarılı! Sonuç şekilleri: {results['numpy_result_shape']}, {results['pytorch_result_shape']}, {results['linear_output_shape']}")
