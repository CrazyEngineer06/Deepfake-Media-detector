# VIBECHECK (test only)

- **Source:** https://huggingface.co/datasets/nask-deepfakes/VIBECHECK, revision `2f8eabe7`, by NASK
- **Licence:** VIBECHECK Research License 1.0. Non-commercial research only. No redistribution, and no publishing of frames without written approval. Access is granted after accepting it on the page.
- **Content:** 13,324 fakes of 120 consenting people from 20 tools. There are no real videos; those are in VIBEFACE, under a separate agreement.
- **Used here:** 340 clips, 7.5 GB, chosen by `data/choose_vibecheck.py` from a fixed order of file names. Only for testing. Some of them (X-Dub, InfiniteTalk) may never be used for training.
- **Kept out of this repository:** every clip, frame and per-clip result.

## Getting the listing files

Save both in `<data folder>/vibecheck/`:

- `metadata.csv`, from the dataset page
- `files.json`, from https://huggingface.co/api/datasets/nask-deepfakes/VIBECHECK?blobs=true

## Limits

- It can't show false alarms or accuracy, because it has no real videos.
- 30 to 40 clips per tool, so the result for one tool is uncertain by 10 to 17 points.
- Tools store their videos in different sizes and frame rates.
