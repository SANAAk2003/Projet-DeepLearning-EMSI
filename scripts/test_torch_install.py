
import subprocess
import sys

# Try installing torch again using user site-packages
print("Installing torch...")
subprocess.check_call([
    sys.executable, "-m", "pip", "install", "torch", "torchvision",
    "--user"
])

print("\nNow checking if torch is available...")
try:
    import torch
    print("✅ Torch imported successfully! Version:", torch.__version__)
    print("✅ Torch CUDA available?", torch.cuda.is_available())
except Exception as e:
    print("❌ Torch could not be imported:", str(e))
    import traceback
    traceback.print_exc()
