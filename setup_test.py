import mlflow
import bandit
import time

print("🎉 KURULUM BAŞARILI!")
print("MLflow version:", mlflow.__version__)
print("Bandit version:", bandit.__version__)

# MLflow test
with mlflow.start_run(run_name="test_kurulum"):
    mlflow.log_param("test_param", 42)
    mlflow.log_metric("test_accuracy", 0.95)
    print("✅ MLflow çalışıyor!")

print("🚀 Her şey hazır!")
