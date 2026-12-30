# Flickr-Faces-HQ (FFHQ)

- **Use here:** real faces for training `image_face` with self-blended fakes (Phase 4)
- **Source:** <https://github.com/NVlabs/ffhq-dataset>
- **Licence:** CC BY-NC-SA 4.0 for the dataset. Individual photos keep their authors' licences
- **Restriction:** must not be used to develop or improve facial recognition
- **Contents:** 70,000 aligned face images, 1024 px PNG
- **Citation:** Karras, Laine and Aila, *A Style-Based Generator Architecture for Generative Adversarial Networks*, CVPR 2019

## Known biases and limits

- It inherits the biases of Flickr users and their photos. Demographic balance is not guaranteed.
- Images are high-quality stills, unlike compressed video frames. Expect a gap when moving to video.
- All faces were aligned with dlib, while we use YuNet. Re-align them with our own code.
