"""Test GPU pour validation E13.41 + E17.25."""
import torch

print("=== Validation GPU ECAPA image (E13.41 + E17.25) ===")

print("\n[1/4] PyTorch + CUDA...")
print(f"  PyTorch: {torch.__version__}")
print(f"  CUDA available: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise RuntimeError("CUDA not available!")
print(f"  CUDA version: {torch.version.cuda}")
print(f"  GPU: {torch.cuda.get_device_name(0)}")
props = torch.cuda.get_device_properties(0)
print(f"  Compute capability: {props.major}.{props.minor}")
print(f"  VRAM: {props.total_mem / 1024**3:.1f} GiB")

print("\n[2/4] SpeechBrain...")
import speechbrain as sb
print(f"  SpeechBrain: {sb.__version__}")
from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
print("  ECAPA_TDNN: OK")

print("\n[3/4] MLflow...")
import mlflow
print(f"  MLflow: {mlflow.__version__}")

print("\n[4/4] Training loop GPU (20 steps)...")
import torch.nn as nn
import torch.optim as optim
device = torch.device("cuda")
model = nn.Sequential(
    nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10)
).to(device)
optimizer = optim.AdamW(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()
for step in range(20):
    x = torch.randn(32, 64, device=device)
    target = torch.randint(0, 10, (32,), device=device)
    loss = loss_fn(model(x), target)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 5 == 0:
        print(f"  step={step} loss={loss.item():.4f}")
print(f"  VRAM used: {torch.cuda.memory_allocated() / 1024**2:.1f} MiB")

print("\n=== ALL CHECKS PASSED ===")
