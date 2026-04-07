import torch
import sys
import os
from pathlib import Path

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from models.yolo import Model

print("Loading model...", flush=True)
cfg = 'models/yolov5s-improved.yaml'
model = Model(cfg, ch=3, nc=3).to('cpu')
params = sum(p.numel() for p in model.parameters())
print(f"Total Parameters: {params}", flush=True)

# Forward pass
img = torch.zeros(1, 3, 640, 640)
y = model(img)
print(f"Forward pass successful. Output: {[yi.shape for yi in y]}", flush=True)

# Save dummy model
torch.save(model.state_dict(), 'dummy_improved.pt')
size_mb = os.path.getsize('dummy_improved.pt') / 1e6
print(f"Model File Size: {size_mb:.2f} MB", flush=True)
os.remove('dummy_improved.pt')
