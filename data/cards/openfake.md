# OpenFake

- **Use here:** `image_face_generated`. Eight `core/train` files for training, one `core/validation` file for tuning, two `core/test` files and one `reddit/test` file for testing only. Only face crops are kept
- **Source:** <https://huggingface.co/datasets/ComplexDataLab/OpenFake>. Release tag used: `v2.1`
- **Licence:** CC BY-NC 4.0
- **Contents:** proprietary and open generators, including recent ones, with real images from LAION, Pexels, DOCCI and ImageNet
- **Citation:** the OpenFake paper, <https://arxiv.org/abs/2509.09495>

## Known biases and limits

- It focuses on politically and socially salient content, so its subjects are not typical everyday images.
- Its `core/test` real images include ImageNet, which is also the source of Tiny-GenImage's real images. Deduplicate, or use only DOCCI images.
- It includes Midjourney and Stable Diffusion versions. Check each generator against training data before calling it unseen.
- It contains images of public figures. Do not republish samples.
- Test files contain few real faces: 70 in the two `core/test` files and 243 in the `reddit` file (229 after removing duplicates).
- Drawn and explicit images are filtered by generator name and caption, which is not perfect.
