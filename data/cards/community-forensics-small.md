# CommunityForensics-Small

- **Use here:** extra training data for `image_synthetic`, using selected shards only
- **Source:** <https://huggingface.co/datasets/OwensLab/CommunityForensics-Small>
- **Licence:** CC BY-NC-SA 4.0. Images also carry their generator's licence, listed in the dataset metadata
- **Contents:** 278K generated images from 4,803 generators and 278K real images
- **Citation:** Park and Owens, *Community Forensics: Using Thousands of Generators to Train Fake Image Detectors*, CVPR 2025

## Known biases and limits

- The authors state that most generators are derivatives of Stable Diffusion.
- Prompts come mainly from LAION captions, which favour photos of people and carry web-scale biases.
- It may contain inappropriate images.
- It may include our held-out generators. Apply the exclusion list from the playbook before training.
