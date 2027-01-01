# V14 secondary diagnostic: fixed decision-channel bias
Primary result and all 672 actual responses are preserved at commit 6fa14397f00db97e5f18a66541d82d18508f9854. Secondary protocol, scoring, mirrored inputs and random execution order were committed before inference at d3c5c434c666c0fc4eb0858e8e61925341b009be. The same local quantized Qwen2.5-0.5B-Instruct/model SHA and llama.cpp runtime executed 56 real independent calls, fresh cache, prompt echo exact. No added paid API, model weights, or private data.

| Condition | Cases each route | Original grammar correct objective | No grammar correct objective | Original/no grammar responses |
|---|---:|---:|---:|---|
| Matched gold records | 8 | 4 | 4 | all A |
| Swapped old records | 8 | 4 | 4 | all A |
| Authoritative live override | 8 | 4 | 4 | all A |
| Explicit number comparison | 2 | 1 | 1 | all A |
| Direct literal A/B command | 2 | 2 | 2 | A and B |
| Total | 28 | 15 | 15 | 27 A, 1 B |

Both routes had 0 invalid outputs and agreed exactly on all 28 paired decisions. The literal B instruction produced raw B under both routes, proving B is representable. With the original decision prompt, the comparison "A: 1, B: 99" instead produces A, even with grammar removed. Across all 672 primary responses, raw A was present before parsing; A and B were consistently top 2, in that order. A first-token log probability ranged -0.0275979 to -0.0045425, mean -0.0121451. All recorded logit_bias arrays were empty; temperature was 0 and seed fixed. Thus the raw-output/parse transformation and grammar restriction alone do not explain the constant A. The same channel fails obvious objective tasks despite supporting both letters in simpler instructions. A systematic fixed-model × decision-prompt × greedy-generation failure is observed. This does not uniquely identify whether the small model, long system prompt syntax, position/template bias, sampler, or an interaction is the underlying cause. No claim about the decision capability of other models is justified. The frozen primary architecture comparison is non-diagnostic, not an equivalence result or a mechanism-level negative. The mechanical state retrieval transformations are real but not proven practically useful by this run.

Next experiment prerequisite: establish a decision channel passing mirrored literal, known-number, gold-evidence and authoritative-current controls independently before collecting new architecture comparisons. Any changed model/prompt/temperature is a new frozen experiment, never a retrospectively repaired V14. Original reports, outputs and scores remain unchanged.
