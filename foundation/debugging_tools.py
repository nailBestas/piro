import mlflow
import pdb
import time
from datetime import datetime

class Debugger:
    def __init__(self, active=True):
        self.active = active
        self.start_time = time.time()
    
    def checkpoint(self, message):
        if self.active:
            current_time = time.time() - self.start_time
            print(f"🔍 [{datetime.now().strftime('%H:%M:%S')}] {message}")
            print(f"⏱️  Geçen süre: {current_time:.2f}s")
    
    def breakpoint(self, message="Debug breakpoint"):
        if self.active:
            print(f"🛑 BREAKPOINT: {message}")
            pdb.set_trace()

def start_mlflow_run(run_name):
    return mlflow.start_run(run_name=run_name)

class CostTracker:
    def __init__(self):
        self.operations = []
    
    def track_operation(self, op_name, start_time, end_time):
        duration = end_time - start_time
        self.operations.append({
            'operation': op_name,
            'duration': duration,
            'timestamp': datetime.now()
        })
        mlflow.log_metric(f"{op_name}_duration", duration)
        return duration
