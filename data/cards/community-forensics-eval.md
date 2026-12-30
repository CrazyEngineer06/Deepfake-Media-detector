# CommunityForensics-Eval

- **Use here:** external image test, on a fixed sample. Never used for training or tuning
- **Source:** <https://huggingface.co/datasets/OwensLab/CommunityForensics-Eval>
- **Licence:** CC BY-NC-SA 4.0. Includes RAISE images under a separate licence supplied with the dataset
- **Contents:** 21 generators, with real images from several existing datasets
- **Citation:** Park and Owens, *Community Forensics: Using Thousands of Generators to Train Fake Image Detectors*, CVPR 2025. The dataset page also asks for citation of its real-image sources, including RAISE, COCO and FFHQ

## Known biases and limits

- Generators that also appear in training data cannot be reported as unseen.
- Some of its real images may also appear in our training sources. FFHQ is one of ours. Deduplicate against training data.
- Real and generated images may differ in format and resolution. Report results after the shared preprocessing.
