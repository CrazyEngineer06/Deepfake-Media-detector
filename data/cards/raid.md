# RAID

- **Use here:** text training and testing (Phase 3)
- **Source:** <https://huggingface.co/datasets/liamdugan/raid>
- **Licence:** MIT
- **Contents:** over 10 million documents from 11 LLMs, with adversarial variants. Eight domains in `train`; code, Czech and German in `extra`
- **Citation:** Dugan et al., *RAID: A Shared Benchmark for Robust Evaluation of Machine-Generated Text Detectors*, ACL 2024

## Known biases and limits

- The LLMs are old. Expect weaker results on current models.
- The official test split has no labels, so our test split comes from `train`.
- AI text greatly outnumbers human text. Build a balanced subset.
- Human text and the AI versions derived from it share a `source_id`. Keep each group in one split.
- The main domains are English. Author background is not labelled, so bias against non-native writers cannot be measured with it.
