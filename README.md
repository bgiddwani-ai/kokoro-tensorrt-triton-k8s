# Kokoro: TensorRT + Triton on Kubernetes

**One image. One Kubernetes file. One benchmark command.**

The image downloads pinned public models, builds engines on the assigned GPU, and serves 24 kHz speech. The selected runtime uses TensorRT subgraphs, CUDA/cuDNN LSTMs, two Triton workers, and MPS. Implementation code is in `app/`.

You need Docker, kubectl connected to a Linux x86_64 GPU cluster, an NVIDIA driver compatible with CUDA 12.8, the NVIDIA device plugin/runtime, and a default StorageClass. Use at least four CPU cores, 16 GB host RAM, about 60 GB free disk for the image/cache, and a dedicated full NVIDIA GPU (compute capability 7.5+) with enough memory for two workers. All paths below are container paths or relative to your checkout.

## 1. Build the container

```bash
git clone https://github.com/bgiddwani-ai/kokoro-tensorrt-triton-k8s.git
cd kokoro-tensorrt-triton-k8s

export IMAGE=registry.example.com/your-team/kokoro:v1
docker login registry.example.com
docker build --platform linux/amd64 -t "$IMAGE" .
docker push "$IMAGE"
```

Replace the registry/team with your own. Your cluster must be able to pull the image.

## 2. Run on Kubernetes

```bash
sed "s#CONTAINER_IMAGE#$IMAGE#g" k8s.yaml | kubectl apply -f -
kubectl -n kokoro rollout status deployment/kokoro --timeout=30m
export POD=$(kubectl -n kokoro get pods -l app=kokoro -o jsonpath='{.items[0].metadata.name}')
```

The first startup downloads weights and builds engines; allow several minutes. View progress with `kubectl -n kokoro logs -f "$POD"`. `k8s.yaml` requests one GPU, creates model/cache storage, and exposes the service as `kokoro:8001`. If your cluster requires a specific StorageClass, RuntimeClass, or image pull secret, set it in this single manifest.

Generate a WAV without installing anything locally:

```bash
kubectl -n kokoro exec "$POD" -- python3 -m kokoro_triton.client \
  --text "Hello! The speech service is ready." --out /data/hello.wav
kubectl -n kokoro cp "$POD:/data/hello.wav" ./hello.wav
```

## 3. Reproduce the benchmark

```bash
kubectl -n kokoro exec "$POD" -- python3 -m kokoro_triton.run_benchmarks
kubectl -n kokoro cp "$POD:/data/benchmark" ./benchmark-output
```

Run this without production traffic: it temporarily unloads the serving model to measure eager and hybrid inference separately, then reloads it before the serving benchmark. It uses the same 12 English passages and two voices, three warmups/eight model repetitions, a concurrency sweep of 1/2/4/8/16/32, a 30-second sustained run at concurrency 4, and matched ASR quality checks. JSON results and WAVs are saved to `benchmark-output/`. The one image contains all required clients and benchmark dependencies.

Repeat with the additional 24 passages used in our accuracy report:

```bash
kubectl -n kokoro cp results/replication/heldout/corpus.json "$POD:/data/accuracy-corpus.json"
kubectl -n kokoro exec "$POD" -- python3 -m kokoro_triton.run_benchmarks \
  --corpus /data/accuracy-corpus.json --out /data/accuracy-heldout
kubectl -n kokoro cp "$POD:/data/accuracy-heldout" ./accuracy-output
```

## Our Kubernetes results

Measured on 2026-12-08 with the manifest above: two workers, MPS, one CPU thread per ONNX Runtime session.

| Complete-audio model p50 | Eager | Optimized hybrid | Speedup |
| --- | ---: | ---: | ---: |
| Short | 69.12 ms | 32.06 ms | 2.16× |
| Medium | 102.56 ms | 67.51 ms | 1.52× |
| Long | 245.55 ms | 139.49 ms | 1.76× |

At concurrency 4, the 12-passage corpus sustained **15.97 requests/s**, **166.66 audio-seconds/s**, and **443.39 ms p95** across 482 requests. The additional 24-passage corpus sustained **14.99 requests/s** across 456 requests. Both concurrency sweeps (1/2/4/8/16/32, 960 requests each) and sustained runs completed with zero errors. The client runs inside the serving pod; RPC timing excludes cluster network latency.

| Accuracy corpus | WER eager → served | CER eager → served | Gate |
| --- | ---: | ---: | --- |
| 12 fixed passages | 2.614% → 2.614% | 1.131% → 1.131% | PASS |
| 24 additional passages | 2.560% → 2.560% | 1.555% → 1.555% | PASS |

Accuracy uses the same pinned Whisper small.en CPU-int8 recognizer on matched eager/served audio. The gate requires signed WER/CER deltas (served minus eager) ≤ 0 and maximum absolute duration change ≤ 1%. ASR measures intelligibility on these English passages; it does not establish speaker/prosody identity. The report contains all 36 paired transcripts and exact deltas.

- [HTML benchmark and accuracy report](results/replication/benchmark_report.html) — download and open; charts and summary downloads work offline.
- [Summary JSON](results/replication/summary.json) · [Matrix CSV](results/replication/matrix.csv) · [Raw evidence and configuration](results/replication/)

Eager model timing starts with GPU tensors; hybrid timing includes input marshalling. All results measure complete audio. Engines are built for the assigned device, and performance varies by hardware. The [older container report](results/benchmark_report.html) and parent-directory CSVs retain historical measurements from before Kubernetes replication.

## Stop

```bash
kubectl -n kokoro scale deployment/kokoro --replicas=0
```

This releases the application's GPU allocation and preserves the PVC/cache. Public models are pinned in `app/kokoro_triton/settings.py`; weights and compiled engines are generated at runtime. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
