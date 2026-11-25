import os
import time
import requests
import json

url = "http://127.0.0.1:8000/api/predict"

test_files = [
    ("Cardiomegaly.jpg", r"C:\Users\shiva\Downloads\Cardiomegaly.jpg"),
    ("normal2.jpg", r"C:\Users\shiva\Downloads\normal2.jpg"),
    ("Pleural Effusion.jpg", r"C:\Users\shiva\Downloads\Pleural Effusion.jpg")
]

print("=" * 80)
print("REAL HTTP ENDPOINT TIMING (/api/predict) OVER HTTP PROTOCOL")
print("=" * 80)

# Run 5 consecutive requests on Cardiomegaly.jpg to test consecutive endpoint behavior
cardio_path = r"C:\Users\shiva\Downloads\Cardiomegaly.jpg"
print(f"Testing 5 consecutive HTTP POST requests to {url} with {os.path.basename(cardio_path)}:\n")

http_records = []
for i in range(1, 6):
    t0 = time.time()
    with open(cardio_path, "rb") as f:
        files = {"file": (os.path.basename(cardio_path), f, "image/jpeg")}
        resp = requests.post(url, files=files, params={"threshold": 0.50})
    total_http_ms = (time.time() - t0) * 1000
    
    if resp.status_code == 200:
        data = resp.json()
        tb = data.get("timing_breakdown_ms", {})
        mem = data.get("memory_usage", {})
        top = data.get("top_prediction", {})
        
        print(f"HTTP Request {i}: Status={resp.status_code} | Total Roundtrip={total_http_ms:.1f}ms | Server Latency={data.get('inference_time_ms'):.1f}ms (DenseNet={tb.get('stage3_densenet'):.1f}ms, ResNet={tb.get('stage4_resnet'):.1f}ms, GradCAM={tb.get('stage6_gradcam_backprop'):.1f}ms, Overlay={tb.get('stage7_overlay_encode'):.1f}ms) | Server RSS={mem.get('rss_after_mb'):.1f}MB | GPU Peak={mem.get('gpu_max_allocated_mb'):.1f}MB | Top={top.get('label')} ({top.get('percentage')}%)")
        http_records.append({
            "run": i,
            "http_roundtrip_ms": total_http_ms,
            "server_latency_ms": data.get("inference_time_ms"),
            "top_label": top.get("label"),
            "top_pct": top.get("percentage")
        })
    else:
        print(f"HTTP Request {i} Failed: {resp.status_code} - {resp.text}")

print("\n" + "-" * 80)
print(f"Average HTTP Roundtrip: {sum(r['http_roundtrip_ms'] for r in http_records)/len(http_records):.1f} ms")
print(f"Average Server Latency: {sum(r['server_latency_ms'] for r in http_records)/len(http_records):.1f} ms")
print("-" * 80)
