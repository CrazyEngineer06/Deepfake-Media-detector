# LAV-DF

- **Use here:** video fine-tuning and testing (Phase 4)
- **Source:** <https://huggingface.co/datasets/ControlNet/LAV-DF>
- **Terms:** <https://github.com/ControlNet/LAV-DF/blob/master/TERMS_AND_CONDITIONS.md>. Non-commercial research and education only, and they also bind users to VoxCeleb2's terms. **The project owner must read and accept both before downloading**
- **Contents:** talking-head videos from VoxCeleb2 with altered audio, video or both
- **Citation:** Cai et al., *Do You Really Mean That? Content Driven Audio-Visual Deepfake Dataset and Multimodal Method for Temporal Forgery Localization*, DICTA 2022

## Known biases and limits

- It contains lip-sync and audio edits, **not face swaps**. It cannot support a face-swap claim.
- Only short segments are altered. Audio-only edits count as real for our visual model.
- The speakers are celebrities in interview-style footage, so other settings and people are under-represented.
- Keep each speaker in one split.
