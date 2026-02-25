# modal_app.py
import modal
import sys
import os

# Ye version sabse reliable hai
image = (
    modal.Image.debian_slim()
    .pip_install("torch", "triton", "numpy")
    .add_local_dir(".", remote_path="/root/app", copy=True)   # ← sabse last line
)

app = modal.App("moe-fused-benchmark", image=image)

@app.function(gpu="B200", timeout=600)
def run_benchmark_task():
    os.chdir("/root/app")
    sys.path.insert(0, "/root/app")
    
    from benchmark.run import main as run_benchmark
    run_benchmark()

@app.local_entrypoint()
def main():
    run_benchmark_task.remote()
