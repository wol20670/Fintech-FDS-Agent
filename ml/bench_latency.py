"""4단계 응답 시간 측정: 서버(uvicorn)와 같은 컨테이너 안에서 순차 1,000건, 앞 50건(워밍업) 제외.
실행: docker exec <서버 컨테이너> python /work/ml/bench_latency.py <조건이름>
결과는 ml/results/latency.json 의 <조건이름> 키에 합쳐 저장한다."""
import json, sys, time, urllib.request
from pathlib import Path
import numpy as np

sys.path.insert(0, "/work/backend")
from tests.test_features_golden import GOLDEN, _telegram

BASE, N, WARMUP = "http://127.0.0.1:8000/api/v1/fds", 1000, 50
for _ in range(60):  # 서버 기동 대기
    try:
        health = json.load(urllib.request.urlopen(f"{BASE}/health")); break
    except Exception:
        time.sleep(1)
print("health:", health)

bodies = [_telegram(g[1]).model_dump(mode="json") for g in GOLDEN]
total_ms, server_ms = [], []
for i in range(N):
    tg = bodies[i % len(bodies)]
    tg["header"]["telegram_no"] = f"20261214BM{i:010d}"
    req = urllib.request.Request(f"{BASE}/evaluate", data=json.dumps(tg).encode(), headers={"Content-Type": "application/json"})
    t = time.perf_counter()
    res = json.load(urllib.request.urlopen(req))
    total_ms.append((time.perf_counter() - t) * 1000)
    server_ms.append(res["fds_result"]["processing_time_ms"])

pct = lambda a: {f"p{q}": round(float(np.percentile(a[WARMUP:], q)), 2) for q in (50, 95, 99)} | {"max": round(float(max(a[WARMUP:])), 2)}
out = {"mode": health["model_mode"], "model_version": health["model_version"], "requests": N, "warmup_excluded": WARMUP,
       "measured": N - WARMUP, "client": "same container, sequential, urllib", "server": "uvicorn 1 worker, CPU",
       "end_to_end_ms": pct(total_ms), "server_processing_ms": pct(server_ms)}
print(json.dumps(out, indent=1, ensure_ascii=False))
path = Path("/work/ml/results/latency.json")
allres = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
allres[sys.argv[1] if len(sys.argv) > 1 else "default"] = out
path.write_text(json.dumps(allres, indent=1, ensure_ascii=False), encoding="utf-8")
