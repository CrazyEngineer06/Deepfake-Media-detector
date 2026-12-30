# OpenFake

- **Use here:** test on newer generators, on a small streamed sample. Never used for training or tuning
- **Source:** <https://huggingface.co/datasets/ComplexDataLab/OpenFake>. Pin the release tag used
- **Licence:** CC BY-NC 4.0
- **Contents:** proprietary and open generators, including recent ones, with real images from LAION, Pexels, DOCCI and ImageNet
- **Citation:** the OpenFake paper, <https://arxiv.org/abs/2509.09495>

## Known biases and limits

- It focuses on politically and socially salient content, so its subjects are not typical everyday images.
- Its `core/test` real images include ImageNet, which is also the source of Tiny-GenImage's real images. Deduplicate, or use only DOCCI images.
- It includes Midjourney and Stable Diffusion versions. Check each generator against training data before calling it unseen.
- It contains images of public figures. Do not republish samples.
