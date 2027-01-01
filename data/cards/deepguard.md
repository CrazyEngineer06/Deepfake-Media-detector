# DeepGuard

- **Use here:** independent test of face-swap detection. Never used for training or tuning
- **Source:** <https://huggingface.co/datasets/Sowaiba01/Deepfake>
- **Licence:** MIT according to its card. The file names suggest that the real photos are from FFHQ (CC BY-NC-SA 4.0), which the card does not say
- **Contents:** 5,352 photos listed in the metadata, each with a version whose face was swapped with InsightFace `inswapper_128`. We could use 5,334 pairs

## Known biases and limits

- It was published by one person and has not been peer-reviewed.
- The swapping tool is from the same family as in our training data, so it does not test unknown tools.
- Small, well-lit, frontal portraits. Everyday photos and video frames are harder.
