# DeepFakeFace (DFF)

- **Use here:** face swaps for training and validating the altered-face model (Phase 4). Only `wiki.zip` (real) and `insight.zip` (swapped with InsightFace)
- **Source:** <https://huggingface.co/datasets/OpenRL/DeepFakeFace>, published by the authors
- **Licence:** the card names both OpenRAIL and Apache 2.0. The real photos come from IMDB-WIKI, which is for academic research only
- **Citation:** Song et al., *Robustness and Generalizability of Deepfake Detection: A Study with Diffusion Models*, 2023, <https://arxiv.org/abs/2309.02218>

## Known biases and limits

- A swapped picture is not an edit of the real photo with the same name. That person's face was pasted into another photo.
- Swapped pictures are all 512 x 512 JPEGs and real ones are not. We give the real photos the same size and JPEG quality; otherwise a model could tell them apart without looking at the face.
- All swaps come from one tool. The people are celebrities from Wikipedia.
