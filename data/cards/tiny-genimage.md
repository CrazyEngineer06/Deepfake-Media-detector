# Tiny-GenImage

- **Use here:** first `image_synthetic` model (Phase 2)
- **Source:** <https://huggingface.co/datasets/TheKernel01/Tiny-GenImage>, a repackaging of <https://www.kaggle.com/datasets/yangsangtai/tiny-genimage>
- **Licence:** CC BY-NC-SA 4.0
- **Contents:** 35,000 images: 17,500 real and 2,500 each from ADM, BigGAN, GLIDE, Midjourney, SD 1.5, VQDM and Wukong. The source page also lists SD 1.4, but the files contain none
- **Citation:** Zhu et al., *GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image*, NeurIPS 2023 Datasets and Benchmarks

## Known biases and limits

- Real images are JPEGs of varied sizes; generated images are mostly fixed-size PNGs. Detectors can learn this instead of generation artifacts (<https://arxiv.org/abs/2403.17608>). See playbook step 2.2.
- The real images are from ImageNet, on which our starting weights were also trained. The model may partly recognise them, which could flatter results here. External test sets are needed to check this.
- BigGAN images are 128 px, smaller than the 224 px model input, so they are always enlarged.
- We drop 3 duplicates and 1,392 real images that are greyscale or under 224 px, because no seen generator has such images.
- The generators are old. Results say nothing about current ones.
- Real images come from ImageNet, so everyday scenes outside its categories are under-represented.
- BigGAN and Midjourney are held out for the unseen test. Never train on them.
