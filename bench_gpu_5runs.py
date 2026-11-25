import os
import sys
import io
import time
import torch
import psutil
import numpy as np
from PIL import Image

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from backend.service import ModelService

def get_rss_mb():
    return psutil.Process().memory_info().rss / (1024 * 1024)

def run_benchmarks():
    print("=" * 85)
    print("MEDI-SCAN AI: GPU 5-CONSECUTIVE-RUN BENCHMARK (ACCURATE PER-STAGE TIMINGS)")
    print("=" * 85)
    
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Active Device: {device_str}")
    if torch.cuda.is_available():
        print(f"GPU Hardware:  {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version:  {torch.version.cuda}")
    print(f"PyTorch Ver:   {torch.__version__}")
    print(f"Process RSS (Initial): {get_rss_mb():.2f} MB\n")
    
    # 1. Startup model initialization (once)
    t0 = time.time()
    service = ModelService()
    t_load = time.time() - t0
    print(f"Model Loading Time (Startup Only): {t_load:.2f} s")
    print(f"Process RSS (Post-Loading):        {get_rss_mb():.2f} MB")
    if torch.cuda.is_available():
        print(f"GPU VRAM Allocated (Post-Loading): {torch.cuda.memory_allocated() / (1024*1024):.2f} MB\n")
        
    test_img_path = r"C:\Users\shiva\Downloads\Cardiomegaly.jpg"
    with open(test_img_path, "rb") as f:
        img_bytes = f.read()

    run_records = []

    print("-" * 85)
    print(f"{'Run':<4} {'Total (ms)':<11} {'Decode':<8} {'Preproc':<9} {'DenseNet':<10} {'ResNet':<9} {'GradCAM':<9} {'Overlay':<9} {'RSS (MB)':<12} {'GPU Max':<9}")
    print("-" * 85)

    for run_idx in range(1, 6):
        res = service.predict(img_bytes, threshold=0.50)
        tb = res["timing_breakdown_ms"]
        mem = res["memory_usage"]
        
        sum_of_stages = (
            tb["stage1_decode"] +
            tb["stage2_preprocess"] +
            tb["stage3_densenet"] +
            tb["stage4_resnet"] +
            tb["stage5_ensemble_struct"] +
            tb["stage6_gradcam_backprop"] +
            tb["stage7_overlay_encode"]
        )
        
        record = {
            "run": run_idx,
            "total_ms": tb["total"],
            "sum_stages_ms": round(sum_of_stages, 2),
            "s1_decode": tb["stage1_decode"],
            "s2_preprocess": tb["stage2_preprocess"],
            "s3_densenet": tb["stage3_densenet"],
            "s4_resnet": tb["stage4_resnet"],
            "s5_struct": tb["stage5_ensemble_struct"],
            "s6_gradcam": tb["stage6_gradcam_backprop"],
            "s7_overlay": tb["stage7_overlay_encode"],
            "rss_before": mem["rss_before_mb"],
            "rss_after": mem["rss_after_mb"],
            "rss_delta": mem["rss_delta_mb"],
            "gpu_max_mb": mem["gpu_max_allocated_mb"],
            "top_pred": res["top_prediction"]["label"],
            "top_pct": res["top_prediction"]["percentage"]
        }
        run_records.append(record)
        
        print(
            f"{run_idx:<4} {record['total_ms']:<11.1f} {record['s1_decode']:<8.1f} "
            f"{record['s2_preprocess']:<9.1f} {record['s3_densenet']:<10.1f} {record['s4_resnet']:<9.1f} "
            f"{record['s6_gradcam']:<9.1f} {record['s7_overlay']:<9.1f} "
            f"{record['rss_after']:<12.1f} {record['gpu_max_mb']:<9.1f}"
        )

    print("-" * 85)
    avg_total = np.mean([r["total_ms"] for r in run_records])
    avg_gpu_max = np.mean([r["gpu_max_mb"] for r in run_records])
    rss_growth = run_records[-1]["rss_after"] - run_records[0]["rss_before"]
    print(f"Average Total Latency:    {avg_total:.1f} ms")
    print(f"Average GPU Peak VRAM:    {avg_gpu_max:.1f} MB")
    print(f"5-Run RSS Memory Growth:  {rss_growth:+.2f} MB")
    print(f"Cardiomegaly Prediction:  {run_records[-1]['top_pred']} ({run_records[-1]['top_pct']}%)")

    # Verification on all 5 images
    print("\n" + "=" * 85)
    print("VERIFICATION OF PREDICTIONS ACROSS ALL 5 TEST RADIOGRAPHS (GPU VS CPU BASELINE)")
    print("=" * 85)
    
    all_files = [
        ("Cardiomegaly.jpg", r"C:\Users\shiva\Downloads\Cardiomegaly.jpg", "Cardiomegaly", 74.8),
        ("normal2.jpg (Clean Normal)", r"C:\Users\shiva\Downloads\normal2.jpg", "No findings above threshold", 35.3),
        ("Pleural Effusion.jpg", r"C:\Users\shiva\Downloads\Pleural Effusion.jpg", "Effusion", 73.5),
        ("Pneumonia.jpg", r"C:\Users\shiva\Downloads\Pneumonia.jpg", "No findings above threshold", 35.9),
        ("normal.jpg (Graphic with Text)", r"C:\Users\shiva\Downloads\normal.jpg", "No findings above threshold", 42.3)
    ]
    
    print(f"{'Image File':<32} {'GPU Top Impression':<30} {'GPU Conf':<10} {'Expected':<10} {'Match'}")
    print("-" * 95)
    for label, fpath, exp_top, exp_pct in all_files:
        if not os.path.exists(fpath):
            continue
        with open(fpath, "rb") as f:
            b = f.read()
        out = service.predict(b, threshold=0.50)
        top_name = out["top_prediction"]["label"]
        top_val = out["top_prediction"]["percentage"]
        match = "YES" if (top_name == exp_top and abs(top_val - exp_pct) < 1.0) else "MISMATCH"
        print(f"{label:<32} {top_name:<30} {top_val:>5.1f}%     {exp_pct:>5.1f}%     {match}")

if __name__ == "__main__":
    run_benchmarks()
