# Project Playbook: Multimodal Deepfake Detection & Digital Forensics Engine

Status: **Phases 1, 2 and 3 complete. Phase 4: working, with open tests listed there.** Facts checked 30 December 2026.

How to use this: read Part 1 and make the decisions in it. Then work through the phases in Part 4 in order. Each phase ends in a gate, and you don't start the next phase until the gate passes.

**Contents**

1. [Decisions and findings to settle first](#part-1-decisions-and-findings-to-settle-first)
2. [Architecture](#part-2-architecture)
3. [Datasets and licences](#part-3-datasets-and-licences)
4. [Phases](#part-4-phases)
5. [Evaluation rules](#part-5-evaluation-rules-all-models)
6. [Risks](#part-6-risks)
7. [Master checklist](#part-7-master-checklist)
8. [Sources](#sources)

---

## Part 1: Decisions and findings to settle first

### 1.1 Your machine

| Item | Found | Consequence |
|---|---|---|
| Repository | Only this playbook, no git | Clean start. The original specification was not available, so `PROJECT_CONTEXT.md` was reconstructed from this playbook |
| GPU | RTX 2050, 4 GB, driver 546.18 | Small models, mixed precision, gradient accumulation |
| RAM / disk | 15.7 GB / about 367 GB free | Stream large datasets; never load one fully into memory |
| Python | 3.15 and 3.16-dev | Use a separate **Python 3.12** environment, created with `uv` (installed) |
| PyTorch | 2.14.1 has a Windows CUDA 12.6 build for Python 3.12 | **Confirmed** on your driver by the smoke test |
| Node.js, FFmpeg | **Missing** | Install FFmpeg before Phase 4 and Node LTS before Phase 6 |
| Docker | Works; PostgreSQL 17 runs | Docker Desktop must be started first |

### 1.2 Five problems in the specification, and the fix for each

**1. The image model cannot simply be reused for face-swap video.**
A model trained on fully generated images (GenImage) learns generator artifacts across the whole picture. A face swap is a real camera frame with a small blended region. These are different signals, so reuse alone would probably give a poor video detector.
*Fix:* two image checkpoints with the same architecture and code:
- `image_synthetic`: "was this whole image generated?"
- `image_face`: "was this face manipulated?", trained on face crops with self-made blending fakes (Phase 4). The video pipeline uses this one.

**2. GenImage has a shortcut that can fake good results.**
Its real images are JPEGs of varied sizes, while its generated images are mostly PNGs at fixed sizes. Published work shows detectors learn this instead of generation artifacts. The result looks excellent and is meaningless.
*Fix:* match compression history, format and size before training, and prove the shortcut is gone (step 2.2).

**3. `w1*P1 + w2*P2 + w3*P3` must not mix modalities.**
Modalities must stay separate, and no dataset here labels image, video and text together.
*Fix:* ensemble only models that answer the *same question* in the same modality, for example ViT plus EfficientNet for `image_synthetic`. `image_synthetic` and `image_face` answer different questions, so their scores are shown separately and never averaged (Phase 5, step 2).

**4. `facenet-pytorch` conflicts with a modern stack.**
It requires torch below 2.3, NumPy below 2 and Pillow below 10.3. Accepting it would hold the whole project on old versions, including the library that parses untrusted uploads.
*Fix:* use **YuNet** through OpenCV. It is MIT-licensed, small, and returns the five landmarks alignment needs.

**5. A calibrated probability depends on the base rate.**
Calibrating on a 50/50 dataset means "0.87" is only correct where half the inputs are fake.
*Fix:* say so in the interface and the methodology page, and report false positive rate prominently.

### 1.3 Decisions for you

| # | Decision | Recommendation |
|---|---|---|
| D1 | Where the project lives | **Settled:** `C:\dev\Deepfake-detector-engine`, which is outside OneDrive. Keep data, environments and checkpoints outside OneDrive too: it would try to sync tens of thousands of small files and can lock files mid-write |
| D2 | Commercial use? | **Settled: non-commercial** (resume project). Most of the useful datasets require it |
| D3 | Face-swap datasets | **Settled: not used.** FaceForensics++ and DeepSpeak ask for a supervisor, which this project does not have. Never enter false details. We make our own training fakes instead (Phase 4). If a professor agrees to supervise, request access then |
| D4 | First image baseline | ViT-Small/16 at 224 px, compared with EfficientNet-B0 (step 2.3) |
| D5 | Large training runs | **Settled for Phase 2: local**, measured at 2 to 4 minutes per epoch. Later phases: start locally; use Kaggle or Colab only if measured epoch time is unacceptable |

---

## Part 2: Architecture

### 2.1 Request flow

```
React UI
   |  POST file or text
   v
FastAPI --> validate (size, real content type, decode limits)
   |            |
   |            +--> forensics: EXIF, codec, C2PA   (context only, never changes the score)
   v
Model registry (each model loaded once per process)
   |
   +-- image --> normalise --> image_synthetic --+
   |                       \-> image_face (if a face is found)
   +-- video --> frames --> faces --> image_face --> aggregate / temporal head
   +-- text ---> clean --> chunk --> text model --> aggregate
                                                 |
                                                 v
                       calibration --> uncertainty --> explanation
                                                 |
                                                 v
                                  PostgreSQL + JSON response
```

### 2.2 Design rules

| Rule | Why |
|---|---|
| Training and inference import the **same** preprocessing code | Differences between the two (train/serve skew) silently ruin accuracy |
| A checkpoint is a folder: weights, config, calibration, metrics, data-manifest hash | Every prediction can be traced to a model and its measured results |
| Weights stored as `safetensors` | Pickle-based checkpoints can execute code when loaded |
| Backend talks to a `Detector` interface, never to PyTorch directly | Models can be replaced without touching the API; tests can use a stub |
| Image and text run synchronously; video runs as a background job | Video is slow, and long requests time out |
| One GPU job at a time, guarded by a lock | Two simultaneous jobs can exhaust 4 GB |
| Uploads deleted after analysis; only hash, scores and report kept | Privacy, and less sensitive data to protect |

### 2.3 Directory layout

The full layout is in `PROJECT_CONTEXT.md`. Supporting directories:

```
common/          config, device selection, seeding, logging
data/            manifest building, deduplication, splits, dataset cards
configs/         one YAML file per experiment
forensics/       EXIF, video metadata, C2PA
experiments/     metrics and configs per run (small files, in git)
```

Datasets and checkpoints live outside the repository, located by the `DFD_DATA_DIR` and `DFD_MODEL_DIR` environment variables.

### 2.4 API

| Endpoint | Behaviour |
|---|---|
| `POST /api/v1/detect/image` | 200 with result |
| `POST /api/v1/detect/video` | 202 with `analysis_id`; client polls |
| `POST /api/v1/detect/text` | 200 with result; accepts JSON text or a TXT file |
| `GET /api/v1/analysis/history` | Paginated, filter by modality |
| `GET /api/v1/analysis/{analysis_id}` | Status (`queued`, `running`, `done`, `failed`) and result |
| `GET /api/v1/health` | Service, database, device, loaded model versions |

Declare `/history` **before** `/{analysis_id}` in FastAPI, or "history" is parsed as an ID.

Response shape (values are illustrative, not results):

```json
{
  "analysis_id": "uuid",
  "modality": "image",
  "status": "done",
  "result": {
    "verdict_band": "likely_manipulated",
    "decided_by": "image_synthetic",
    "uncertainty": {"level": "medium", "reasons": ["heavy JPEG compression"]},
    "scores": [
      {"model": "image_synthetic", "version": "v1", "question": "whole_image_generated", "probability": 0.87, "band": "likely_manipulated"},
      {"model": "image_face", "version": "v1", "question": "face_manipulated", "probability": 0.12, "band": "likely_authentic"}
    ]
  },
  "explanation": {"heatmap_url": "..."},
  "forensics": {"exif": {}, "c2pa": "not_present"},
  "limitations": ["Not proof of manipulation."]
}
```

Bands are `likely_authentic`, `inconclusive` and `likely_manipulated`. Their thresholds come from validation data, not intuition.

`scores` has one entry per question asked. Text and video return one entry. An image returns `image_synthetic`, plus `image_face` if a face is found (available from Phase 4). `verdict_band` is the most suspicious band among them, and `decided_by` names the model that set it.

### 2.5 Database

One `analyses` table: `id`, `created_at`, `completed_at`, `modality`, `status`, `sha256`, `original_filename`, `probability`, `uncertainty`, `model_version`, `result` (JSONB), `error`. `probability` and `model_version` hold the score named by `decided_by`; all scores are in `result`. Manage it with Alembic migrations. JSONB fits because each modality's report has a different structure and none needs relational queries yet.

---

## Part 3: Datasets and licences

| Dataset | Use | Licence / access | Download | Notes |
|---|---|---|---|---|
| **Tiny-GenImage** | First image model | CC BY-NC-SA 4.0, open | 8.4 GB | 35,000 images: 17,500 real and 2,500 from each of 7 generators. SD 1.4 is listed but absent |
| **CommunityForensics-Small** | Better generalisation | CC BY-NC-SA 4.0, open | 260 GB | 278K generated images from 4,803 generators, plus 278K real. Use selected shards only, after filtering out held-out generators (Phase 2, next improvement) |
| **CommunityForensics-Eval** | External image test | CC BY-NC-SA 4.0, open | 206 GB | 21 generators. Stream a fixed sample |
| **OpenFake** | Train and test `image_face_generated` on people | CC BY-NC 4.0, open | 3.4 TB (core) | 66.6 GB sample; raw files deleted after cropping |
| **FFHQ** | Real faces for `image_face` | CC BY-NC-SA 4.0; open. Not for facial recognition work | 89 GB at 1024 px; 2 GB at 128 px | 70,000 faces. Download only part of the 1024 px set; 128 px is too small |
| **LAV-DF** | Video training and test | Non-commercial research and education; Hugging Face login, automatic approval. **Also binds you to VoxCeleb2's terms** | 25.6 GB | Lip-sync and audio edits, **not face swaps** |
| *FaceForensics++, Celeb-DF v2, DeepSpeak* | Optional, later | Request forms; FaceForensics++ and DeepSpeak ask for a supervisor | – | Only with a real supervisor. Would add a true face-swap test |
| **DFDC** | Optional extra video | **Terms not verified** | Not verified | Read Meta's terms before downloading |
| **RAID** | Text training | MIT, open | 0.8 GB without adversarial rows (all: 16.7 GB) | 11 LLMs, 8 main domains, adversarial variants. Its official test split has no labels |
| **HC3** | Cross-dataset text test | CC BY-SA 4.0 (stricter where a source is) | 0.15 GB | Human versus ChatGPT answers |

Pretrained weights: ViT-Small, EfficientNet-B0 and DistilRoBERTa are Apache 2.0. RoBERTa-base is MIT.

**Known data gaps**

- Tiny-GenImage's generators are old. Good results on it say nothing about current ones, which is why CommunityForensics and OpenFake matter.
- RAID's LLMs are also old. Expect weaker performance on current models, and state that in the interface.
- **There are no real face-swap videos in this plan.** Face-swap accuracy cannot be measured, so it must not be claimed.
- There is no local-edit data (splicing, inpainting) in this plan. Until some is added, do not claim to detect edited photos in general.

**Manifest.** Every sample gets one row in a Parquet file: `path, label, source, generator, group_id, split, sha256, phash, width, height, format, licence`. Training reads only the manifest, never the folder structure.

---

## Part 4: Phases

Each phase lists what is built, how it works, the steps and the gate. The gates contain no accuracy targets, because an invented target would only be a guess. Real numbers go in once measured.

### Phase 1: Foundation

**Build:** a repository where code, tests, the GPU and the API skeleton all work.

1. Initialise git in the existing folder (D1). Write `PROJECT_CONTEXT.md`. Add `.gitignore` and `.env.example`.
2. Create the Python 3.12 environment with `uv`; define dependencies in `pyproject.toml` and commit the lockfile. PyTorch comes from the `cu126` index.
3. Write `common/`: typed settings from environment variables, device selection with CPU fallback, seeding, logging.
4. GPU smoke test: one mixed-precision training step of ViT-Small on random data, recording peak VRAM.
5. FastAPI skeleton with `/health`, a consistent error format and request size limits.
6. Set up `pytest` and `ruff`. Check that Docker starts PostgreSQL.
7. Write one dataset card per dataset: source, licence, citation, known biases.

**Gate:** tests pass; `/health` reports the device; the smoke test runs on both GPU and CPU.

**Result, 30 December 2026: passed.** ViT-Small/16, batch 16, random data: 0.117 s per step and 862 MiB peak allocated VRAM on the GPU (bf16); 2.4 s per step on the CPU. Real training will be slower because images must also be loaded and augmented. Details are in `experiments/phase1_smoke/`.

### Phase 2: Image detection (first milestone)

#### 2.1 Build the manifest and splits

Download Tiny-GenImage, then remove exact duplicates by SHA-256 and near-duplicates by perceptual hash.

A random split would put the same generators in training and test, measuring memory rather than generalisation. Hold out whole generators:

| Split | Generators | Purpose |
|---|---|---|
| Train, validation, calibration, seen-test | ADM, GLIDE, VQDM, SD 1.5, Wukong | Learn, tune, calibrate, report familiar data |
| Unseen-test | **BigGAN, Midjourney** | Generalisation to a GAN and to a commercial model |

SD 1.5 and Wukong are closely related, so holding out only one of them would not be a true unseen test. Report BigGAN and Midjourney separately: BigGAN images are 128 px and must be enlarged for the model, which leaves traces of its own. Real images are divided so that none appears in two splits.

#### 2.2 Remove the shortcut, and prove it

*Technique:*

1. **Match the compression history.** The real images were already JPEGs, so one shared re-encode would compress them twice but the PNG fakes only once. That difference stays in the pixels. First compress each PNG fake once, with quality drawn from the real images' estimated quality distribution. Leave files that are already JPEG alone.
2. **Apply identical processing to both classes.** Match the size distributions, take crops, then re-encode everything as JPEG with quality drawn from the same random range.

Step 1 is dataset preparation only. Step 2 is the shared preprocessing that inference also uses.

*Proof 1, metadata:* before training the detector, train a logistic regression on **metadata only** (width, height, file size, JPEG quality).

- Before normalisation, a high ROC-AUC confirms the shortcut exists.
- After normalisation, ROC-AUC **without file size** should be close to 0.5. If it isn't, fix the data before training anything.
- File size at fixed dimensions and matched quality mostly reflects how much detail a picture contains, so it cannot be removed without compressing the classes differently. Its score is instead a **baseline the detector must clearly beat**.

*Measured on validation data:* 1.000 before, 0.634 after (95% interval 0.612 to 0.656). Without file size it is 0.506 (0.483 to 0.530). See `experiments/tiny_genimage/metadata_shortcut.json`.

*Proof 2, pixels:* metadata cannot reveal compression history, so test it directly once a detector is trained. Score the same validation images with and without one extra JPEG pass before the shared processing, for each class separately. Scores should barely move. If images compressed once score clearly more "fake" than the same images compressed twice, the model has learned compression history: fix the data and retrain.

#### 2.3 The model

**Transfer learning.** ViT-Small has 22.1 million parameters, too many to train from scratch on this dataset. Pretrained weights already encode edges, textures and structure, so we adapt them.

**How ViT-Small/16 works:**

1. Cut a 224×224 image into 196 patches of 16×16 pixels.
2. Project each patch to a 384-number vector and add its position.
3. Add a classification token that will summarise the image.
4. Pass everything through 12 transformer blocks. Self-attention lets every patch compare itself with every other, so distant inconsistencies can be related.
5. A linear layer converts the classification token into one logit; a sigmoid converts that into a score.

**Why compare with EfficientNet-B0?** Generation artifacts are often fine local texture, which convolutions capture well. It has only 5.3 million parameters and is faster. If it wins, we use it.

**Crop, don't only resize.** Shrinking a large image to 224 px averages away the fine detail that carries much of the evidence. Train on crops at native resolution; at inference, average several crops.

#### 2.4 Training

| Setting | Starting value | Reason |
|---|---|---|
| Loss | Binary cross-entropy on logits | Standard for two classes and numerically stable |
| Optimiser | AdamW, weight decay 0.05 | Standard for transformers |
| Learning rate | 1e-3 for the head, then 3e-5 for the backbone | A high rate would erase the pretrained knowledge |
| Schedule | Train head only for 1 epoch, then unfreeze; warm-up and cosine decay | A random head sends noisy gradients into the backbone |
| Batch | 16, accumulated to 64 | A cautious start for 4 GB; adjust using measured VRAM |
| Precision | Mixed (bf16 or fp16) | Lower memory use and faster |
| Augmentation | Flip, crop, JPEG, blur, resize, same for both classes | Robustness without a new shortcut |
| Stopping | Best validation ROC-AUC, patience 3 | Limits overfitting |

Before the full run, confirm the model can overfit 64 images. If it can't, there is a bug. Time 100 steps to estimate epoch duration, then decide D5. Save resumable checkpoints.

#### 2.5 Calibrate and evaluate

**Temperature scaling** divides the logit by a single number *T* fitted on the calibration split. It corrects over-confidence without changing the ranking, so ROC-AUC stays the same. Then run everything in Part 5.

#### 2.6 Explain

**Grad-CAM** weights the model's activation maps by how strongly each affects the score, producing a heatmap. For ViT, the 196 patch tokens are first reshaped into a 14×14 grid. The map is coarse and shows what influenced the *model*, not where manipulation *is*; the interface must say so. Check it with a deletion test: masking the hottest regions should change the score more than masking random ones.

#### 2.7 Serve

`POST /detect/image` with the upload protections from Phase 7, step 2, applied from the start.

**Gate**

- [x] Metadata-only baseline without file size is near chance after normalisation (0.506)
- [x] Detector clearly beats the baseline that includes file size (0.634)
- [x] Extra-JPEG-pass test shows the model does not rely on compression history
- [x] Both architectures evaluated on seen and unseen generators, with confidence intervals
- [x] Calibration measured before and after
- [x] API result for a file matches the offline evaluation result
- [x] Results and weaknesses written in the README, including poor ones

**Results, 30 December 2026.** ViT-Small was chosen on validation data (ROC-AUC 0.995 against 0.976). The threshold gives 1% false positives on validation images. Full metrics with confidence intervals are in `experiments/image_synthetic_*/evaluation.json`.

| Test | ViT-Small ROC-AUC | ViT-Small recall | ViT-Small FPR | EfficientNet-B0 ROC-AUC |
|---|---|---|---|---|
| Seen generators | 0.998 | 96.2% | 0.8% | 0.989 |
| Midjourney (unseen) | 0.976 | 51.7% | 1.0% | 0.953 |
| BigGAN (unseen) | 0.997 | 92.7% | 1.0% | 0.972 |
| BigGAN against equally small real images | 0.914 | 92.7% | **31.6%** | 0.767 |

- About half of Midjourney images are missed at this threshold.
- Real images shrunk to 128 px and enlarged again are wrongly flagged 31.6% of the time, so the API returns `inconclusive` for images with a side under 224 px.
- Strongly blurred real images were wrongly flagged 75.8% of the time. A sharpness rule set on validation data lowers this to 0.7% by returning `inconclusive`. Mild blur remains a weakness (5.9%).
- The heatmap passes the deletion test: hiding the hottest fifth of patches weakens the verdict 1.9 times as much as hiding a random fifth, and matters more in 68% of images. The normal BigGAN result is partly due to this effect.
- Calibration changed little (temperature 0.995), and probabilities are poorly calibrated on Midjourney (calibration error 0.12).

**Update, 31 December 2026.** At the owner's request the API now uses a new model, `image_face_generated`, trained only on people from OpenFake (66.6 GB sample). It is much better on people than the first model on Reddit images (ROC-AUC 0.880 against 0.669) and flags fewer real people, but still flags only about a third of people made by unseen generators. See the README. It is separate from the planned `image_face` model for face swaps.

**Next improvement for the whole-image model:** add CommunityForensics-Small shards and stronger blur augmentation. Many generators usually matter more than many images from a few.

**Protect the unseen test first.** With 4,803 generators, these shards may include the held-out ones. Before training:

- List the generator names in the chosen shards and remove BigGAN, Midjourney and their close relatives, including models trained on their outputs where this is documented.
- Remove any generator that also appears in CommunityForensics-Eval or the OpenFake sample, if that set will be reported as unseen.
- Deduplicate against every test split by SHA-256 and perceptual hash.
- Save the exclusion list with the manifest. If a generator's origin is unclear, exclude it.

### Phase 3: Text detection

1. **Data.** Stream RAID and build a balanced subset across models and domains, starting without adversarial rows. Group by `source_id`, so a human text and the AI versions derived from it stay in one split. Hold out complete LLM families and one domain.
2. **Cleaning.** Normalise Unicode and whitespace *identically for both classes*. Remove giveaways such as "As an AI language model". Repeat the shortcut check using length and punctuation only.
3. **Statistical baseline.** TF-IDF with logistic regression. The transformer has to justify its cost by beating it.
4. **Model.** Fine-tune **DistilRoBERTa** first, then RoBERTa-base if memory allows. Text becomes tokens, self-attention gives each token context, and a classification head outputs one logit. Start with 256 tokens, batch 8, accumulation 4, learning rate 2e-5.
5. **Long texts.** Split into overlapping chunks and aggregate, with the method chosen on validation data.
6. **Explain.** Score overlapping windows of sentences, because single sentences are too short to judge reliably. Report vocabulary diversity, sentence-length variation and optional GPT-2 perplexity as **context, not evidence**.
7. **Short inputs.** Below a minimum length, set from the measured accuracy-by-length curve, return `inconclusive`.

**Evaluation:** unseen LLMs, unseen domain, HC3, RAID paraphrase and synonym attacks, and a small human-edited set. Focus on false positives: wrongly accusing a human writer is the most harmful error. Published research has also reported higher false positives for non-native English writers, so test for it where data allows.

**Gate:** transformer compared with the TF-IDF baseline; results by LLM, domain and length; false positive rate reported. **Passed 1 January 2027.**

**Results.** DistilRoBERTa beats TF-IDF on every test (ROC-AUC 0.992 against 0.969 on familiar text, 0.961 against 0.907 on unseen LLMs, 0.981 against 0.922 on the unseen domain). It wrongly flags 0.1% of human texts on familiar topics and 1 to 2% on unfamiliar ones, and flags about half of the text from unseen LLMs or reworded by another model. See the README. RAID's official file without adversarial rows is 802 MB, so the 11.8 GB file was not needed; the reworded texts were sampled from it.

**Changed:** the upper limit is also set on half of HC3, because limits from RAID alone gave 7.3% false positives on the unseen domain.

**Not done:** the human-edited set, the test on non-native writers, GPT-2 perplexity, RoBERTa-base and three seeds.

**Next improvement:** add text from current AI models. RAID stops at GPT-4, and newer text is probably often missed.

### Phase 4: Video detection

**Needs:** FFmpeg, part of FFHQ, and LAV-DF. Read and accept the LAV-DF and VoxCeleb2 terms yourself before downloading.

**What it can claim:** the model learns blending artifacts from self-made fakes and is tested on real lip-sync fakes. Face-swap performance stays unmeasured until a face-swap dataset is available.

1. **Frames.** Read metadata with `ffprobe`, then sample at a **fixed rate** (start with 4 frames per second) and reject videos longer than a set limit (start with 60 seconds, so at most 240 frames). A fixed frame count would leave gaps in longer videos: 32 frames over one minute is about one every two seconds, which can miss a short edit completely. Choose the final rate on LAV-DF validation data by comparing recall on short edited segments with processing time, and set the limit from measured latency. Decode in batches to limit memory.
2. **Faces.** YuNet finds each face and five landmarks. Rotate and scale so the eyes sit at fixed positions, then crop with about 30% margin, because blending seams appear at the face edge. Track faces across frames so that two people are not mixed.
3. **Make the training fakes (self-blended images).**
   - *Method:* take one real face and make two slightly different copies (colour, sharpness, small shift or resize). Build a soft mask over the face, then blend one copy onto the other through it.
   - *Why it works:* face swaps also paste one face region onto another image, leaving mismatched colour, sharpness and edges. The model learns those traces instead of one tool's fingerprint.
   - *Limit:* fully generated faces with no blending step do not leave these traces. `image_synthetic` covers those.
   - *Code:* write our own version from the paper. The authors' code is limited to non-commercial research and cannot be sublicensed.
   - *Shortcut check:* real images get the same augmentation, resizing and JPEG compression as the fakes. Inspect a sample grid by eye before training.
4. **Train `image_face`** from the Phase 2 code. Make a fresh fake for each real face in every batch, so classes stay balanced. Split by source photo, so a face and its blended copy never cross splits.
5. **Prepare LAV-DF.** Label a clip fake only if its *video* was altered; audio-only edits look real to this model. Keep each speaker in one split, and never split by frame, because neighbouring frames are nearly identical.
6. **Baseline aggregation.** Test `image_face` on LAV-DF without any training on it. Compare mean, top-k mean and percentage of suspicious frames on validation data. Top-k should matter here, because only short segments are altered. This baseline may be weak: lip-sync edits are small and differ from face swaps. Report it either way.
7. **Fine-tune on LAV-DF** training clips, using mouth and full-face crops, and compare with step 6.
8. **API and timeline.** Background job returning a timestamp, score and face box for each frame.
9. **Temporal model.** Save per-frame features from the frozen `image_face` model, then train a small transformer or GRU over the sequence. Working on saved features makes this feasible in 4 GB. Use consecutive frames here, since flicker is invisible between frames seconds apart.
10. **Prove it is temporal.** Shuffle the frame order at test time. If results do not drop, the model is ignoring time, and we must not claim temporal learning.

If no face is found, return `inconclusive` with the reason rather than a confident score.

**Evaluation:** self-blended test faces and LAV-DF, reported separately. High scores on self-made fakes are *not* evidence of real-world performance. Also test compression and lower resolution. Report at video level.

**Wording for the README and resume:** "Trained on self-blended faces and evaluated on lip-sync manipulation. Face-swap performance has not been measured."

**Gate:** LAV-DF results measured before and after fine-tuning; temporal model kept only if it beats the baseline *and* passes the shuffle test; the limitation above appears in the README and interface.

**Results, 1 January 2027.** See the README for all numbers.

- LAV-DF before fine-tuning: ROC-AUC 0.571. After: 0.901, with 36% of altered videos flagged at 1.2% false alarms.
- At the owner's request, face swaps were added to the training (DeepFakeFace, open licence) and tested on a different dataset (DeepGuard): **87.2% accuracy**, 78.6% of swaps caught, 4.1% of real faces wrongly flagged. These are photos made with one swapping tool. Face-swap video is still unmeasured.
- OpenCV reads the videos, so FFmpeg did not have to be installed. The chosen rate is 12.5 frames per second, and the limit is 30 seconds because longer videos gave too many false alarms.
- **Temporal model, 2 January 2027:** kept. It beats the frame model (0.953 to 0.956 against 0.901) and a control that sees one frame at a time (0.905 to 0.915), and it drops to 0.941 when the frames are shuffled. Most of its gain comes from comparing moments, not from their order. It uses every second frame, not consecutive ones. Used together with the frame model: 0.941, 61% of altered videos flagged at 1.0% false alarms.
- **Face-swap videos, 2 January 2027:** tested on 220 clips from six tools in VIBECHECK (340 clips in all). Only 11% were flagged and 31% got "no signs". The detector does not generalise to these fakes. VIBECHECK stays a test set: nothing may be tuned on these 340 clips.
- **Open:** better generalisation to face-swap videos, mouth crops, compression tests, and three seeds for the frame model.

### Phase 5: Scoring and explainability

1. **Shared calibration module.** Compare temperature scaling with isotonic regression. Isotonic is more flexible but overfits small calibration sets.
2. **Combining scores.**
   - *Same question:* logistic regression over base-model logits, trained on data the base models have not seen. Keep it only if it beats the best single model.
   - *Different questions (`image_synthetic` and `image_face`):* no dataset here labels both, so do not fit a combined probability. Show both calibrated scores and let the more suspicious band set the headline.
   - *Cost of that rule:* two chances to raise an alarm mean more false alarms. Measure the **combined** false positive rate on authentic images with faces, and tighten the thresholds until it meets the target.
3. **Uncertainty.** Combine agreement between crops or chunks, agreement between models, and quality warnings (tiny image, heavy compression, short text). This is separate from the probability: 0.5 can mean "balanced evidence" or "outside what the model knows".
4. **Bands.** Set thresholds on validation data for a chosen false positive rate (the combined rate where two models run), with an `inconclusive` range between them.
5. **Forensics.** EXIF, dimensions, JPEG quantisation tables, video codec data and C2PA verification. These appear beside the score and never change it: metadata is easily stripped or forged, and most authentic files have no C2PA credentials.
6. **Report.** One JSON structure used by both the interface and exports.

**Gate:** Brier score and calibration error reported before and after for every model; a test proves that changing metadata does not change the score; combined false positive rate reported for images with faces.

### Phase 6: Frontend

**Build:** the six pages listed in `PROJECT_CONTEXT.md`, using React, Vite, Tailwind and Recharts.

**Already there, 31 December 2026:** a plain HTML page for checking one photo, served by the API from `frontend/`. The React application replaces it in this phase.

1. App shell, API client with typed responses, and shared loading, empty and error states.
2. Shared result card: headline band, each score labelled with the question it answers, uncertainty, limitations.
3. Image page: preview, heatmap overlay with opacity control, metadata.
4. Video page: player and score timeline; clicking a point seeks to that moment.
5. Text page: input, highlighted passages, statistics.
6. History, dashboard, and methodology. Methodology reads metrics from the saved evaluation files, so it cannot drift from the real results.

**Rules:** never rely on colour alone; never write "FAKE" or "PROVEN"; show uncertainty at the same level as the score; support keyboard use and small screens.

**Gate:** every page works against the real backend, including rejected files, a failed video and an offline server.

### Phase 7: Hardening and deployment

1. **Tests.** Unit tests for preprocessing, metrics and splits; API tests with a stub model; one end-to-end test per modality with real weights.
2. **Upload security.**
   - Enforce the size limit while reading, not from the declared header.
   - Identify the type from the content, not the extension.
   - Limit decoded pixels, video duration and resolution, to stop decompression bombs.
   - Run FFmpeg with a timeout, local files only, and arguments passed as a list, never through a shell.
   - Generate filenames and delete temporary files even on failure.
   - Add rate limiting.
3. **Docker Compose.** `db`, `backend` and `frontend`, with weights mounted as a volume. CPU by default, with an optional GPU profile.
4. **Performance.** Measure latency and peak memory for each modality on CPU and GPU.
5. **Documentation.** README, a model card for each model, and an architecture overview.

**Gate:** a clean clone starts with `docker compose up`, given the weights; all tests pass; malicious sample files are rejected safely.

---

## Part 5: Evaluation rules (all models)

| Metric | Question it answers |
|---|---|
| ROC-AUC | How well are fakes ranked above authentic items, at any threshold? |
| Precision, recall, F1, confusion matrix | What happens at the chosen threshold? |
| **False positive rate** | How often is authentic content wrongly flagged? |
| Recall at 1% FPR | Is it still useful when false alarms must be rare? |
| Brier score | How accurate are the probabilities overall? |
| Expected Calibration Error | When it says 80%, is it right about 80% of the time? |
| Accuracy | Reported, but misleading on unbalanced data |

1. **Four separate roles:** train (learn), validation (choose), calibration (fit temperature), test (report). Test data is never used to make a choice.
2. Choose the threshold on validation data, then freeze it.
3. Always show seen and unseen results side by side. The gap is the most informative number in the project.
4. Give 95% bootstrap confidence intervals, resampling by group (for example by video, not by frame).
5. Break results down by generator, method, domain or LLM. Averages hide failures.
6. Repeat the final configuration with three seeds.
7. Robustness: JPEG quality 90/70/50/30, resize 0.75×/0.5×, crop, blur, video recompression and lower resolution, paraphrasing, human editing.
8. Each run saves its config, git commit, manifest hash, seed, environment and metrics in `experiments/`.
9. If a result looks too good, assume leakage until shown otherwise.

---

## Part 6: Risks

| Risk | Early sign | Response |
|---|---|---|
| Model learns format or size | Metadata-only baseline above chance | Fix normalisation; retrain |
| Model learns compression history | Scores shift after one extra JPEG pass | Match first-pass compression; retrain |
| Extra training data contains held-out generators | Unseen results jump after adding shards | Generator exclusion list; deduplicate against test sets |
| Short video edits missed | Low recall on short LAV-DF segments | Raise the sampling rate; lower the length limit |
| Two image models raise false alarms | Combined false positive rate above target | Tighten thresholds on the combined rate |
| Weak on unseen generators | Large seen/unseen gap | Add generator diversity; report it honestly |
| No face-swap test data | – | State the limitation; add a test later if a supervisor helps |
| Self-made fakes too easy or unrealistic | High score on them, low score on LAV-DF | Vary the blending; fine-tune on LAV-DF; report both |
| Out of GPU memory | CUDA error | Smaller batch, more accumulation, gradient checkpointing |
| Laptop overheats on long runs | Falling throughput | Resumable checkpoints; Kaggle or Colab |
| Users treat the score as proof | – | Wording, `inconclusive` band, visible limitations |
| Dataset licence breached | – | Dataset cards; non-commercial only; never redistribute data |

---

## Part 7: Master checklist

**Before starting (you)**
- [x] Confirm the project location (D1)
- [x] Reconstruct the project context (original specification not available)
- [ ] Before Phase 4: read and accept the LAV-DF and VoxCeleb2 terms

**Phase 1: Foundation**
- [x] Repository, environment and lockfile
- [x] Settings, logging, device selection
- [x] GPU smoke test with recorded VRAM
- [x] API skeleton, tests, Docker check, dataset cards

**Phase 2: Image**
- [x] Manifest, deduplication, generator-based splits
- [x] Compression matching, normalisation and metadata check
- [x] Train ViT-Small and EfficientNet-B0
- [x] Extra-JPEG-pass test
- [x] Calibration and evaluation
- [x] Robustness
- [x] Grad-CAM and deletion test
- [x] Image API
- [ ] Generator exclusion list, before adding CommunityForensics shards

**Phase 3: Text**
- [x] RAID subset with grouped splits
- [x] TF-IDF baseline
- [x] DistilRoBERTa fine-tuning and evaluation
- [x] Text API
- [ ] Text from current AI models
- [ ] Human-edited and non-native writer tests

**Phase 4: Video**
- [x] Frame extraction, face detection, alignment
- [x] Self-blended image generator, with visual check
- [x] `image_face` model
- [x] LAV-DF baseline, then fine-tuning
- [x] Face-swap training and independent test on photos
- [x] Video API and timeline data
- [ ] Face-swap video test
- [x] Temporal model and shuffle test
- [x] Limitation stated in README and interface

**Phase 5: Scoring**
- [ ] Shared calibration, uncertainty and bands
- [ ] Same-question ensemble, only if it helps
- [ ] Combined false positive rate for the two image models
- [ ] Forensics and unified report

**Phase 6: Frontend**
- [ ] Six pages connected to the real backend

**Phase 7: Deployment**
- [ ] Security, tests, Docker Compose, performance, documentation

---

## Sources

- Tiny-GenImage: <https://huggingface.co/datasets/TheKernel01/Tiny-GenImage>
- GenImage: <https://genimage-dataset.github.io>
- *Fake or JPEG?* (GenImage bias): <https://arxiv.org/abs/2403.17608>
- CommunityForensics-Small: <https://huggingface.co/datasets/OwensLab/CommunityForensics-Small>
- CommunityForensics-Eval: <https://huggingface.co/datasets/OwensLab/CommunityForensics-Eval>
- OpenFake: <https://huggingface.co/datasets/ComplexDataLab/OpenFake>
- FFHQ: <https://github.com/NVlabs/ffhq-dataset>
- LAV-DF: <https://huggingface.co/datasets/ControlNet/LAV-DF>; terms: <https://github.com/ControlNet/LAV-DF/blob/master/TERMS_AND_CONDITIONS.md>
- Self-blended images: <https://arxiv.org/abs/2204.08376>; code licence: <https://github.com/mapooon/SelfBlendedImages/blob/master/LICENSE>
- DeepSpeak: <https://huggingface.co/datasets/faridlab/deepspeak_v1>
- FaceForensics++: <https://github.com/ondyari/FaceForensics>; terms: <https://kaldir.vc.in.tum.de/faceforensics_tos.pdf>
- Celeb-DF: <https://github.com/yuezunli/celeb-deepfakeforensics>
- DFDC: <https://ai.meta.com/datasets/dfdc/>
- RAID: <https://huggingface.co/datasets/liamdugan/raid>
- HC3: <https://huggingface.co/datasets/Hello-SimpleAI/HC3>
- YuNet: <https://huggingface.co/opencv/face_detection_yunet>
- facenet-pytorch: <https://pypi.org/project/facenet-pytorch/>
- PyTorch CUDA 12.6 builds: <https://download.pytorch.org/whl/cu126/torch/>
- NVIDIA driver compatibility: <https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html>
