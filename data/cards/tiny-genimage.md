# Tiny-GenImage

- **Use here:** first `image_synthetic` model (Phase 2)
- **Source:** <https://huggingface.co/datasets/TheKernel01/Tiny-GenImage>, a repackaging of <https://www.kaggle.com/datasets/yangsangtai/tiny-genimage>
- **Licence:** CC BY-NC-SA 4.0
- **Contents:** 35,000 images: real, ADM, BigGAN, GLIDE, Midjourney, SD 1.4, SD 1.5, VQDM and Wukong
- **Citation:** Zhu et al., *GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image*, NeurIPS 2023 Datasets and Benchmarks

## Known biases and limits

- Real images are JPEGs of varied sizes; generated images are mostly fixed-size PNGs. Detectors can learn this instead of generation artifacts (<https://arxiv.org/abs/2403.17608>). See playbook step 2.2.
- The generators are old. Results say nothing about current ones.
- Real images come from ImageNet, so everyday scenes outside its categories are under-represented.
- BigGAN and Midjourney are held out for the unseen test. Never train on them.
