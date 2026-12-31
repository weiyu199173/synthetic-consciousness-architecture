# V12-lite reproduction

Read [the report](V12-LITE-REPORT-20270101.md) first. The scored responses in `model-response.tsv` were produced by the actual Dot language model during a single shuffled batch pilot, not synthesized by a scoring program. They are not independent API calls. The evidence packet generator and scorer do not invoke a language model.

To score the preserved response, run `python score_v12.py`. For a new run, use Python with numpy, onnxruntime and tokenizers; arrange the experiment directory and its sibling dependencies as in the original run:

- `sca-stage04-v12/`: the files in this folder.
- `sca-stage03-v11/`: copy `memory_corpus_v10.json` and `memory_embeddings_v10.npy` from ../v11 (or the preserved V11 data archive).
- `sca-stage02-v10/model/`: pinned quantized MiniLM ONNX and tokenizer (see V10 embedding metadata and required SHA in `prepare_v12.py`).

Run `OPENBLAS_NUM_THREADS=1 python prepare_v12.py`, send the shuffled packets to the actual model (only its current packet; don't give the scoring key), record answer and evidence ID, then run the scorer. `long_history_v12.py` is a retrieval-only control. `timing_v12.py` is a CPU-only stress test. Do not overwrite the original archive or claim new model responses unless a real model has actually answered. Exact timing is machine dependent.
