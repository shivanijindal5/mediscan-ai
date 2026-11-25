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
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)

def run_benchmarks():
    print("=" * 80)
    print("MEDI-SCAN AI: 5-RUN INFERENCE & RSS MEMORY BENCHMARK")
    print("=" * 80)
    
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device_str}")
    print(f"PyTorch Version: {torch.__version__}")
    print(f"Initial Process RSS: {get_rss_mb():.2f} MB")
    
    # 1. Measure Model Loading once at startup
    t0 = time.time()
    service = ModelService()
    t_load = time.time() - t0
    print(f"Models Startup Loading Time: {t_load:.2f} s")
    print(f"Post-Load Process RSS: {get_rss_mb():.2f} MB\n")
    
    test_img_path = r"C:\Users\shiva\Downloads\Cardiomegaly.jpg"
    with open(test_img_path, "rb") as f:
        img_bytes = f.read()

    run_records = []

    for run_idx in range(1, 6):
        rss_before = get_rss_mb()
        t_start = time.time()
        
        # Stage 1: Decode
        s1_t0 = time.time()
        pil_img = Image.open(io.BytesIO(img_bytes))
        img_np = np.array(pil_img.convert("RGB"))
        s1_time = (time.time() - s1_t0) * 1000
        
        # Stage 2: Preprocess
        s2_t0 = time.time()
        base_img = service.ensemble.preprocess_image(img_np)
        t_img_dense = service.ensemble.transforms["densenet121"](base_img)
        t_img_res = service.ensemble.transforms["resnet50"](base_img)
        dense_tensor = torch.from_numpy(t_img_dense).unsqueeze(0).to(service.device)
        res_tensor = torch.from_numpy(t_img_res).unsqueeze(0).to(service.device)
        s2_time = (time.time() - s2_t0) * 1000
        
        # Stage 3: DenseNet-121 Forward
        s3_t0 = time.time()
        with torch.no_grad():
            dense_model = service.ensemble.models["densenet121"]
            dense_out = dense_model(dense_tensor)[0].cpu().numpy()
        s3_time = (time.time() - s3_t0) * 1000
        
        # Stage 4: ResNet-50 Forward
        s4_t0 = time.time()
        with torch.no_grad():
            res_model = service.ensemble.models["resnet50"]
            res_out = res_model(res_tensor)[0].cpu().numpy()
        s4_time = (time.time() - s4_t0) * 1000
        
        # Stage 5: Post-processing
        s5_t0 = time.time()
        # Full predict wrapper call to test end-to-end service
        res = service.predict(img_bytes, threshold=0.50)
        s5_time = (time.time() - s5_t0) * 1000
        
        total_time = (time.time() - t_start) * 1000
        rss_after = get_rss_mb()
        rss_diff = rss_after - rss_before
        
        record = {
            "run": run_idx,
            "total_ms": total_time,
            "s1_decode_ms": s1_time,
            "s2_preproc_ms": s2_time,
            "s3_densenet_ms": s3_time,
            "s4_resnet512_ms": s4_time,
            "s5_service_total_ms": s5_time,
            "rss_before": rss_before,
            "rss_after": rss_after,
            "rss_diff": rss_diff,
            "top_pred": res["top_prediction"]["label"],
            "top_pct": res["top_prediction"]["percentage"]
        }
        run_records.append(record)
        
        print(f"Run {run_idx}: Total={total_time:.1f}ms (DenseNet={s3_time:.1f}ms, ResNet512={s4_time:.1f}ms) | RSS: {rss_before:.1f} -> {rss_after:.1f} MB (Delta: {rss_diff:+.1f} MB) | Top: {record['top_pred']} ({record['top_pct']}%)")

    print("\n" + "=" * 80)
    print(f"{'Run':<6} {'Total (ms)':<12} {'DenseNet (ms)':<15} {'ResNet512 (ms)':<16} {'RSS Before':<12} {'RSS After':<12} {'RSS Delta':<10}")
    print("-" * 80)
    for r in run_records:
        print(f"{r['run']:<6} {r['total_ms']:<12.1f} {r['s3_densenet_ms']:<15.1f} {r['s4_resnet512_ms']:<16.1f} {r['rss_before']:<12.1f} {r['rss_after']:<12.1f} {r['rss_diff']:<+10.1f}")
        
    rss_growth = run_records[-1]["rss_after"] - run_records[0]["rss_before"]
    time_growth = run_records[-1]["total_ms"] - run_records[0]["total_ms"]
    print("-" * 80)
    print(f"Overall 5-Run RSS Memory Growth: {rss_growth:+.2f} MB")
    print(f"Overall 5-Run Time Growth:       {time_growth:+.2f} ms")

if __name__ == "__main__":
    run_benchmarks()
