# Reproduce V14 Experiment I
This is the independent research branch `agent/research/v14-state-causality`. V1–V13 and `main` are unmodified. The experiment's concrete frozen inputs were committed **before any model decision**, at `16070d56ea1ecce80915534d81a21482bd0394a6`; the fixed design protocol is `7b1c9c37f309c90212670b9a27b4d92e0aa548ce`. The 24 scenarios are synthetic, not personal memory.

Work in a disposable experiment directory. Use the exact V14 files and verify hashes from `frozen-manifest.json` before inference. Do not regenerate the frozen input set when reproducing the already executed experiment.

## Free local model dependencies and SHA checks
Recommended Python 3.12.16 (actual versions in `encoder-versions.json`):
```sh
python -m pip install numpy==2.3.5 onnxruntime==1.32.0 tokenizers==0.22.1
mkdir -p model runtime
curl -L -o model/model_quint8_avx2.onnx https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/onnx/model_quint8_avx2.onnx
curl -L -o model/tokenizer.json https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/tokenizer.json
curl -L -o model/qwen2.5-0.5b-instruct-q4_k_m.gguf https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf
curl -L -o runtime/llama-b13880-bin-ubuntu-x64.tar.gz https://github.com/ggml-org/llama.cpp/releases/download/b13880/llama-b13880-bin-ubuntu-x64.tar.gz
sha256sum model/* runtime/llama-b13880-bin-ubuntu-x64.tar.gz
tar -xzf runtime/llama-b13880-bin-ubuntu-x64.tar.gz -C runtime
runtime/llama-b13880/llama-server --version
```
Compare all hashes to `model-runtime.json`. Qwen's public LFS SHA-256 and actual file SHA matched exactly. Model weights and executables are intentionally not duplicated in the repo. The model is a research reference, not a production recommendation.

## Mechanical retrieval and inference
```sh
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python v14.py mechanical
runtime/llama-b13880/llama-server -m model/qwen2.5-0.5b-instruct-q4_k_m.gguf --host 127.0.0.1 --port 17814 -t 2 -tb 2 -c 1024 -ngl 0 -np 1 --no-cache-prompt --cache-reuse 0 --no-cache-idle-slots
```
Use a second shell in the same network namespace for the client, or start the local server as a child process and wait until `/health` returns ok. No API token or paid external call is needed. The server is bound to localhost only. Keep it running only for this experiment, then shut it down.

```sh
# In a fresh disposable study copy with no old model-actions.jsonl:
python v14.py run
# Same command resumes from exactly the saved/validated packet IDs after interruption.
python v14.py score
python audit_and_feedback_v14.py
python verify_post_feedback_v14.py
```
The executor writes and fsyncs each raw completion before scoring. No packet sees another's response, group label, or hidden reward table. The authoritative raw output is `model-actions.jsonl.gz` in the completed archive; decompress it to `model-actions.jsonl` to reanalyze without further inference. Use a distinct working copy if rerunning to avoid replacing the original evidence. The independent audit asserts exact prompt echo, zero prompt cache reuse, greedy model settings, valid input token cap, and no truncation. Engineering feedback audit appends actual model action/environment reward and reopens post-feedback states in a separate OS process; it does not perform a second decision or measure adaptation.
