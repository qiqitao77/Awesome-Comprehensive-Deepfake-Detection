<a id="readme-top"></a>
<div align="center">

<img src="figures/deepfake-hero.png" alt="Awesome Human-Centric Deepfake Detection: a research map of human-centric forgery forensics" width="100%">

[![Awesome](https://awesome.re/badge.svg)](https://awesome.re)
[![arXiv](https://img.shields.io/badge/arXiv-2406.06965-b31b1b?style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2406.06965)
[![Papers](https://img.shields.io/badge/papers-681-1f6feb?style=flat-square)](#contents)
[![Stars](https://img.shields.io/github/stars/qiqitao77/Awesome-Comprehensive-Deepfake-Detection?style=flat-square&color=f5c518)](https://github.com/qiqitao77/Awesome-Comprehensive-Deepfake-Detection/stargazers)
[![Last commit](https://img.shields.io/github/last-commit/qiqitao77/Awesome-Comprehensive-Deepfake-Detection?style=flat-square)](https://github.com/qiqitao77/Awesome-Comprehensive-Deepfake-Detection/commits/main)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-2e8b57?style=flat-square)](#-contributing)

</div>

<p align="center">This list accompanies our survey<br><b><a href="https://arxiv.org/abs/2406.06965">Evolving from Single-modal to Multi-modal Facial Deepfake Detection: Progress and Challenges</a></b></p>
<p align="center">
  <a href="https://pinglmlcv.github.io/pingliu264/">Ping Liu<sup>1</sup></a>
  ,
  Qiqi Tao<sup>2</sup>
  ,
  <a href="https://joeyzhouty.github.io/">Joey Tianyi Zhou<sup>2,3</sup></a>
</p>

<p align="center">
  <sup>1</sup><a href="https://www.unr.edu/cse">University of Nevada, Reno</a><br>
  <sup>2</sup><a href="https://www.a-star.edu.sg/cfar/home">Centre for Frontier AI Research (CFAR), A*STAR</a><br>
  <sup>3</sup><a href="https://www.catos.sg/"> Centre for Advanced Technologies in Online Safety (CATOS)</a>
</p>

<p align="center"><img src="figures/taxonomy-human-centric_1.png" alt="Taxonomy of human-centric deepfake detection" width="95%"></p>

## 📰 News

- **\[2026.12\]** 🔥 New: [ISCMark](https://arxiv.org/abs/2612.36707), the first proactive deepfake forensics watermark for image semantic communication, which simulates semantic transmission with frozen diffusion surrogates so that watermarks survive both ISC reconstruction and subsequent face manipulation.
- **\[2026.12\]** 🔥 New: [EASSA](https://arxiv.org/abs/2612.32159), which treats forgery-generation sources as training environments, learns environment-specific local subspaces aligned with a shared subspace under a weak IRM penalty, and keeps only the shared projection at inference for cross-dataset deepfake detection.
- **\[2026.12\]** 🔥 New: [DiTCloak](https://arxiv.org/abs/2612.32968) (ICLR 2027), which protects facial identity against personalized DiT-based text-to-image synthesis by aligning VAE latents, diffusion predictions, token relations and multi-head attention of protected portraits toward a target anchor.
- **\[2026.12\]** 🔥 New (AIGV appendix): [BiTRA](https://arxiv.org/abs/2612.34654) (ICLR 2027), which traces the weakness of MLLM-based detectors on image-to-video samples to early-frame causal attention bias and re-aligns attention with later-emerging artifacts through a cross-attention artifact pathway and a temporal attention smoother.
- **\[2026.12\]** 🔥 New: [What a Deepfake Score Does Not Tell You](https://arxiv.org/abs/2612.30036), a same-source four-arm protocol (original, pipeline-only, self-swap, identity swap) that evaluates 29 released detectors and shows that processing alone raises forgery scores and that every primary checkpoint separates identity swaps from originals more easily than from self-swaps.
- **\[2026.12\]** 🔥 New: [GLoFA](https://arxiv.org/abs/2612.19530), which fuses CLIP and V-JEPA 2.1 representations through expert routing and aligns the token-similarity structure of paired frames from the same video for more stable cross-dataset video deepfake detection.
- **\[2026.12\]** 🔥 New: [ConFD](https://arxiv.org/abs/2612.24462), a concept-bottleneck face forgery detector built on FF-Concept (5,271 polarity-aware forensic concepts in 507 evidence groups) that reasons from concept to evidence group to class and lets experts inspect and correct the evidence.
- **\[2026.12\]** 🔥 New: [CFD-RR](https://arxiv.org/abs/2612.18270), a rehearsal-free continual facial deepfake detector that represents each image by its similarity to fixed real-face anchors, with HQFD, a high-resolution benchmark of six StyleGAN and diffusion face generators.
- **\[2026.12\]** 🔥 New: [FairTalking-Bench](https://arxiv.org/abs/2611.38010), a demographically balanced talking-head deepfake benchmark (26,676 videos from 8 diffusion, 3DMM, GAN and flow-matching generators across 48 race, gender and age subgroups) with zero-shot, fairness, cross-generator and identity-paired protocols.
- **\[2026.12\]** 🔥 New: [When Stillness Looks Fake](https://arxiv.org/abs/2611.38821), a study showing that 14 of 16 released deepfake detectors give real people higher fake scores when their mouth barely moves, a bias traced to FaceForensics++ that also lets lip-motion edits evade detection.
- **\[2026.12\]** 🔥 New: [EwF](https://arxiv.org/abs/2611.35875), which turns a frozen off-the-shelf deepfake detector's spatial feature map into forensic tokens for a multimodal LLM, adding natural-language explanations without losing detection ability.
- **\[2026.12\]** 🔥 New: [STFlow](https://arxiv.org/abs/2611.35885), a CLIP-based face forgery detector whose spatial and temporal adapters exchange forgery evidence with CLIP through bidirectional message flow.
- **\[2026.12\]** 🔥 New: [DeepFake-MIX](https://arxiv.org/abs/2611.35896), a benchmark of 26 recent forgery methods plus real-world social-media deepfakes, with an analysis of why detectors fail in the wild (lighting, head pose, emotion and platform post-processing).
- **\[2026.12\]** 🔥 New: [ICSA](https://arxiv.org/abs/2611.35425), which adapts multiple source-trained face forgery detectors to unseen forgeries using only unlabeled target data, through reliability-weighted collaborative distillation.
- **\[2026.11\]** 🔥 New: a supplementary section, [Beyond Human-centric: General AI-generated Video Detection](#-beyond-human-centric-general-ai-generated-video-detection), with 36 papers on detecting, localizing and attributing AI-generated videos in general; it is not counted in the paper total.
- **\[2026.11\]** 🔥 New: [MOZAIC](https://arxiv.org/abs/2611.31301), an audio-video deepfake benchmark that pairs every source clip in all four real/fake video and audio combinations, testing which modality is fake, how it was made, identity, and explanation.
- **\[2026.11\]** 🔥 New: [TwinD](https://arxiv.org/abs/2611.25935), which trains a facial deepfake detector on reconstruction twins and blob twins and generalizes from blending fakes to entire face synthesis.
- **\[2026.11\]** 🔥 New: [ConsistencyNet](https://arxiv.org/abs/2611.21846), which detects deepfake videos from V-JEPA 2.1 prediction residuals under a consistency-margin prior (fakes are harder to predict than real videos).
- **\[2026.11\]** 🔥 New: [FaceJev](https://arxiv.org/abs/2611.21604), an MLLM detector that answers eight per-part anomaly questions and reads decisions directly from answer logits, with the PartForensics dataset of part-level labels.
- **\[2026.11\]** 🔥 New: NeurIPS 2026 and ACM MM 2026 papers, including [SynthForensics](https://arxiv.org/abs/2602.04939), [SpInShield](https://arxiv.org/abs/2605.07398), three voice-cloning studies (RVCBench, VIPBench, Voice "Cloning" Is Actually Style Transfer), face and audio-visual watermarking, and anti-customization defenses.
- **\[2026.11\]** 🔥 New: [OrthoPairGTL](https://arxiv.org/abs/2611.14851) (BMVC 2027), paired geometric supervision on a DINOv3 backbone for generalizable deepfake detection, with a unified re-evaluation of six recent detectors on 17 cross-domain datasets.
- **\[2026.11\]** 🔥 New: [Pulse or Provenance?](https://arxiv.org/abs/2611.13992), an analysis showing that rPPG-style detectors mostly pick up high-frequency generation artifacts and video source rather than a missing heartbeat, and that the official Celeb-DF splits share identities between train and test.
- **\[2026.11\]** 🔥 New: [Metric-Aligned GRPO](https://arxiv.org/abs/2611.14436) (ACM MM 2026 Workshop), a predict-then-explain pipeline for explainable deepfake detection that tunes VLM explainers with GRPO on XPlainVerse.
- **\[2026.11\]** 🔥 New: [MoSTE](https://arxiv.org/abs/2611.12443) (WACV 2027), a mixture of spatial and temporal experts that adapts CLIP for video deepfake detection and balances face-swap and face-reenactment generalization.
- **\[2026.11\]** 🔥 New: [DeepfakeGenome](https://arxiv.org/abs/2611.06046) (NeurIPS 2026, Evaluations and Datasets track), a deepfake detection and attribution benchmark with 100 facial forgery algorithms, 2M images, and a retrieval-based attribution protocol.
- **\[2026.11\]** 🔥 New: [DF26](https://arxiv.org/abs/2609.07369) (WACV 2027), a benchmark of talking-person videos from seven recent text/image-to-video generators, on which both humans and state-of-the-art detectors perform near chance.
- **\[2026.10\]** New: six recent works, including [Venus-DefakerOne2](https://arxiv.org/abs/2610.37918), [HSP](https://arxiv.org/abs/2610.29442), and two fairness papers ([FYC](https://arxiv.org/abs/2610.37882), [IIL](https://arxiv.org/abs/2610.37881)). 29 arXiv entries are updated to their published venues.
- **\[2026.10\]** Systematic sweep of 2023 to 2026 venues (CVPR, ICCV, ECCV, NeurIPS, ICLR, ICML, AAAI, IJCAI, ACM MM, WACV) and journals (TPAMI, TIP, TMM, TIFS, TCSVT, IJCV, PR). The list now covers 640+ papers.
- **\[2026.10\]** The list is reorganized around a human-centric scope and a new taxonomy. Duplicate entries are removed, and venues and links are corrected.
- **\[2025.04\]** 🎉 The updated survey is on [arXiv](https://arxiv.org/abs/2406.06965), with more recent works, a systematic taxonomy of detection methods, and broader discussion.
- **\[2024.06\]** The first version of the survey is released on [arXiv](https://arxiv.org/abs/2406.06965).

## 📊 At a Glance

| Section | Papers | Newest |
|:--|:-:|:-:|
| 🔍 [Low-level Artifacts](#low-level-artifacts) | 54 | 2026 |
| 🔍 [Spatiotemporal and Physical Consistency](#spatiotemporal-and-physical-consistency) | 42 | 2026 |
| 🔍 [Identity and Facial Semantic Consistency](#identity-and-facial-semantic-consistency) | 33 | 2026 |
| 🔍 [Synthetic Training Data and Forgery Augmentation](#synthetic-training-data-and-forgery-augmentation) | 28 | 2026 |
| 🔍 [Fully Synthetic Human-centric Video](#fully-synthetic-human-centric-video) | 3 | 2026 |
| 🧭 [Foundation Model Adaptation](#foundation-model-adaptation) | 47 | 2027 |
| 🧭 [Disentanglement, Debiasing and Representation Learning](#disentanglement-debiasing-and-representation-learning) | 57 | 2026 |
| 🧭 [Domain and Test-time Adaptation, Open-set Detection and Attribution](#domain-and-test-time-adaptation-open-set-detection-and-attribution) | 31 | 2026 |
| 🧩 [Explainable and Reasoning-based Detection](#explainable-and-reasoning-based-detection) | 44 | 2026 |
| 🧩 [Continual and Incremental Detection](#continual-and-incremental-detection) | 17 | 2026 |
| 🧩 [Sequential Manipulation Detection](#sequential-manipulation-detection) | 8 | 2025 |
| 🧩 [Localization and Grounding](#localization-and-grounding) | 28 | 2026 |
| 🎙️ [Audio-Visual: Unimodal Ensemble](#audio-visual-unimodal-ensemble) | 4 | 2025 |
| 🎙️ [Audio-Visual: Feature Fusion](#audio-visual-feature-fusion) | 21 | 2026 |
| 🎙️ [Audio-Visual: Cross-modal Consistency and Matching](#audio-visual-cross-modal-consistency-and-matching) | 18 | 2026 |
| 🎙️ [Audio-Visual: Self-supervised Representation](#audio-visual-self-supervised-representation) | 8 | 2026 |
| 🎙️ [Text-Visual Manipulation Detection](#text-visual-manipulation-detection) | 16 | 2026 |
| 🛡️ [Watermarking and Fingerprinting](#watermarking-and-fingerprinting) | 36 | 2026 |
| 🛡️ [Disruption and Anti-forgery](#disruption-and-anti-forgery) | 67 | 2027 |
| ⚖️ [Adversarial Evasion](#adversarial-evasion) | 17 | 2026 |
| ⚖️ [Anti-forensics and Trace Removal](#anti-forensics-and-trace-removal) | 11 | 2024 |
| ⚖️ [Backdoor Attacks](#backdoor-attacks) | 4 | 2025 |
| ⚖️ [Robustness Defenses](#robustness-defenses) | 15 | 2026 |
| ⚖️ [Efficiency](#efficiency) | 6 | 2026 |
| ⚖️ [Fairness and Privacy](#fairness-and-privacy) | 13 | 2026 |
| 📚 [Benchmarks and Evaluation Studies](#benchmarks-and-evaluation-studies) | 53 | 2027 |

Badge colors: ![](https://img.shields.io/badge/-main%20conference-1f6feb?style=flat-square) ![](https://img.shields.io/badge/-journal-2e8b57?style=flat-square) ![](https://img.shields.io/badge/-other%20venue-7b61b8?style=flat-square) ![](https://img.shields.io/badge/-workshop-8a8f98?style=flat-square) ![](https://img.shields.io/badge/-preprint-b31b1b?style=flat-square) &nbsp; 🔥 marks 2026 papers.

<details>
<summary><b>Scope and inclusion rules</b></summary>

We include a work when the forged subject is a person (face, body, motion, voice, or identity), or when a general detector is evaluated substantially on human data. We do not include detectors for non-human AI-generated images (scenes, objects, artwork) or for AI-generated text. A few widely used general AIGI baselines are kept for reference and marked `General AIGI`. For voice, we include identity-linked forgery such as voice cloning and speaker impersonation, with priority on audio-visual work.

Within each section, entries run from newest to oldest. Each paper appears once, in the section that matches its main contribution.

</details>

## Contents

- [📦 Datasets and Benchmarks](#-datasets-and-benchmarks)
  - [Single-modal Face Manipulation Video Datasets](#single-modal-face-manipulation-video-datasets)
  - [Single-modal Generated Face Image Datasets](#single-modal-generated-face-image-datasets)
  - [Explainable and Reasoning Benchmarks](#explainable-and-reasoning-benchmarks)
  - [Single-modal Mixed-generation Video Benchmarks](#single-modal-mixed-generation-video-benchmarks)
  - [Multi-modal Audio-Visual Datasets](#multi-modal-audio-visual-datasets)
  - [Multi-modal Text-Visual Datasets](#multi-modal-text-visual-datasets)
  - [Benchmarks and Evaluation Studies](#benchmarks-and-evaluation-studies)
- [🔍 Passive Detection](#-passive-detection)
  - [Low-level Artifacts](#low-level-artifacts) (54)
  - [Spatiotemporal and Physical Consistency](#spatiotemporal-and-physical-consistency) (42)
  - [Identity and Facial Semantic Consistency](#identity-and-facial-semantic-consistency) (33)
  - [Synthetic Training Data and Forgery Augmentation](#synthetic-training-data-and-forgery-augmentation) (28)
  - [Fully Synthetic Human-centric Video](#fully-synthetic-human-centric-video) (3)
- [🧭 Generalization Strategies](#-generalization-strategies)
  - [Foundation Model Adaptation](#foundation-model-adaptation) (47)
  - [Disentanglement, Debiasing and Representation Learning](#disentanglement-debiasing-and-representation-learning) (57)
  - [Domain and Test-time Adaptation, Open-set Detection and Attribution](#domain-and-test-time-adaptation-open-set-detection-and-attribution) (31)
- [🧩 Detection Tasks and Settings](#-detection-tasks-and-settings)
  - [Explainable and Reasoning-based Detection](#explainable-and-reasoning-based-detection) (44)
  - [Continual and Incremental Detection](#continual-and-incremental-detection) (17)
  - [Sequential Manipulation Detection](#sequential-manipulation-detection) (8)
  - [Localization and Grounding](#localization-and-grounding) (28)
- [🎙️ Multi-modal Detection](#-multi-modal-detection)
  - [Audio-Visual: Unimodal Ensemble](#audio-visual-unimodal-ensemble) (4)
  - [Audio-Visual: Feature Fusion](#audio-visual-feature-fusion) (21)
  - [Audio-Visual: Cross-modal Consistency and Matching](#audio-visual-cross-modal-consistency-and-matching) (18)
  - [Audio-Visual: Self-supervised Representation](#audio-visual-self-supervised-representation) (8)
  - [Text-Visual Manipulation Detection](#text-visual-manipulation-detection) (16)
- [🛡️ Proactive Defense](#-proactive-defense)
  - [Watermarking and Fingerprinting](#watermarking-and-fingerprinting) (36)
  - [Disruption and Anti-forgery](#disruption-and-anti-forgery) (67)
- [⚖️ Trustworthy Detection](#-trustworthy-detection)
  - [Adversarial Evasion](#adversarial-evasion) (17)
  - [Anti-forensics and Trace Removal](#anti-forensics-and-trace-removal) (11)
  - [Backdoor Attacks](#backdoor-attacks) (4)
  - [Robustness Defenses](#robustness-defenses) (15)
  - [Efficiency](#efficiency) (6)
  - [Fairness and Privacy](#fairness-and-privacy) (13)
- [🎬 Beyond Human-centric: General AI-generated Video Detection](#-beyond-human-centric-general-ai-generated-video-detection) (37)
- [📝 Citation](#-citation)
- [🤝 Contributing](#-contributing)
- [📖 Relevant Surveys](#-relevant-surveys)

---

## 📦 Datasets and Benchmarks
### Single-modal Face Manipulation Video Datasets
|Dataset|Year|Task|Manipulated Modality|\# of real videos|\# of fake videos|Paper|Link|
|:-:|:-:|:-:|:-:|:-:|:-:|-|-|
|FaceForensics++(FF++)|2019|Classification|Visual|1,000|4,000|[FaceForensics++: Learning to Detect Manipulated Facial Images](https://arxiv.org/abs/1901.08971)|[Download](https://github.com/ondyari/FaceForensics)|
|DFD|2019|Classification|Visual|363|3,068|[Contributing data to deepfake detection research](https://blog.research.google/2019/09/contributing-datato-deepfake-detection.html)|[Download](https://github.com/ondyari/FaceForensics)|
|DFFD|2020|Classification|Visual|1,000|3,000|[On the Detection of Digital Face Manipulation](https://arxiv.org/abs/1910.01717)|[Download](https://cvlab.cse.msu.edu/dffd-dataset.html)|
|FaceShifter|2020|Classification|Visual|-|1,000|[FaceShifter: Towards High Fidelity And Occlusion Aware Face Swapping](https://arxiv.org/abs/1912.13457)|[Download](https://github.com/ondyari/FaceForensics)|
|DFDC|2020|Classification|Visual|23,654|104,500|[The DeepFake Detection Challenge (DFDC) Dataset](https://arxiv.org/abs/2006.07397)|[Download](https://ai.meta.com/datasets/dfdc/)|
|Celeb-DF|2020|Classification|Visual|590|5,639|[Celeb-df: A large-scale challenging dataset for deepfake forensics](https://arxiv.org/abs/1909.12962)|[Download](https://github.com/yuezunli/celeb-deepfakeforensics)|
|DeeperForensics-1.0|2020|Classification|Visual|50,000|10,000|[DeeperForensics-1.0: A Large-Scale Dataset for Real-World Face Forgery Detection](https://www.arxiv.org/abs/2001.03024)|[Download](https://github.com/EndlessSora/DeeperForensics-1.0)|
|WildDeepfake|2020|Classification|Visual|3,805|3,509|[WildDeepfake: A Challenging Real-World Dataset for Deepfake Detection](https://dl.acm.org/doi/10.1145/3394171.3413769)|[Download](https://github.com/deepfakeinthewild/deepfake-in-the-wild)|
|KoDF|2020|Classification|Visual|62,166|175,776|[KoDF: A Large-scale Korean DeepFake Detection Dataset](https://arxiv.org/abs/2103.10094)|[Download](https://deepbrainai-research.github.io/kodf/)|
|FFIW_10k|2021|Classification & Spatial Grounding|Visual|10,000|10,000|[Face Forensics in the Wild](https://arxiv.org/abs/2103.16076)|[Download](https://github.com/tfzhou/FFIW)|
|ForgeryNet|2021|Classification & Spatial Grounding & Temporal Grounding|Visual|99,630|121,617|[Forgerynet: A versatile benchmark for comprehensive forgery analysis](https://arxiv.org/abs/2103.05630)|[Download](https://yinanhe.github.io/projects/forgerynet.html)|
|DF-Platter|2023|Classification|Visual|133,260|132,496|[DF-Platter: Multi-Face Heterogeneous Deepfake Dataset](https://openaccess.thecvf.com/content/CVPR2023/papers/Narayan_DF-Platter_Multi-Face_Heterogeneous_Deepfake_Dataset_CVPR_2023_paper.pdf)|[Download](https://iab-rubric.org/df-platter-database)|
|Celeb-DF++|2025|Classification|Visual|590|53,196|[Celeb-DF++: A Large-scale Challenging Video DeepFake Benchmark for Generalizable Forensics](https://arxiv.org/pdf/2507.18015)|[Download](https://github.com/OUC-VAS/Celeb-DF-PP)|
### Single-modal Generated Face Image Datasets
|Dataset|Year|Task|Manipulated Modality|\# of real images|\# of fake images|Paper|Link|
|:-:|:-:|:-:|:-:|:-:|:-:|-|-|
|DeepFakeFace|2023|Classification|Visual|30,000|90,000|[Robustness and Generalizability of Deepfake Detection: A Study with Diffusion Models](https://arxiv.org/abs/2309.02218)|[Download](https://github.com/OpenRL-Lab/DeepFakeFace)|
|GenFace|2024|Classification|Visual|100,000|515,000|[GenFace: A Large-Scale Fine-Grained Face Forgery Benchmark and Cross Appearance-Edge Learning](https://arxiv.org/abs/2402.02003)|[Download](https://github.com/Jenine-321/GenFace)|
|DiFF|2024|Classification|Visual|23,661|537,466|[Diffusion Facial Forgery Detection](https://arxiv.org/abs/2401.15859)|[Download](https://github.com/xaCheng1996/DiFF)|
|DiffusionFace|2024|Classification|Visual|30,000|600,000|[DiffusionFace: Towards a Comprehensive Dataset for Diffusion-Based Face Forgery Analysis](https://arxiv.org/abs/2403.18471)|[Download](https://github.com/Rapisurazurite/DiffFace)|
|DiffusionDB-Face|2024|Classification|Visual|94,120|24,794|[Diffusion Deepfake](https://arxiv.org/abs/2404.01579)|[Download](https://surrey-uplab.github.io/research/diffusion_deepfake/)|
|JourneyDB-Face|2024|Classification|Visual|94,120|87,833|[Diffusion Deepfake](https://arxiv.org/abs/2404.01579)|[Download](https://surrey-uplab.github.io/research/diffusion_deepfake/)|
|TalkingHeadBench|2025|Classification|Visual|2,312|2,984|[TalkingHeadBench: A Multi-Modal Benchmark & Analysis of Talking-Head DeepFake Detection](https://arxiv.org/abs/2505.24866)|[Download](https://huggingface.co/datasets/luchaoqi/TalkingHeadBench)|
|DeepMoiréFake (DMF)|2025|Classification|Visual|12,832 videos in total (35.6 h)|-|[Through the Lens: Benchmarking Deepfake Detectors Against Moiré-Induced Distortions](https://arxiv.org/pdf/2510.23225)|-|
|VIPBench|2025|Identity-aware Classification|Visual|80,080 images in total (22 identities)|-|[Guard Me If You Know Me: Protecting Specific Face-Identity from Deepfakes](https://arxiv.org/abs/2505.19582)|[Download](https://huggingface.co/datasets/Kaiqing/VIPBench)|
### Explainable and Reasoning Benchmarks
|Dataset|Year|Task|Manipulated Modality|\# of real samples|\# of fake samples|Paper|Link|
|:-:|:-:|:-:|:-:|:-:|:-:|-|-|
|MMTT|2024|Classification & Explanation|Visual|100,000|128,303|[A Large-scale Interpretable Multi-modality Benchmark for Facial Image Forgery Localization](https://arxiv.org/abs/2412.19685)|not released yet|
|Beyond Static Artifacts|2026|Reasoning / QA|Video (FS/FR)|1,000|5,000|[Beyond Static Artifacts: A Forensic Benchmark for Video Deepfake Reasoning in Vision-Language Models](https://arxiv.org/pdf/2602.21779)|--|
|CoT-Face|2026|Reasoning / QA|Visual|5,953|--|[EvolveReason: Self-Evolving Reasoning Paradigm for Explainable Deepfake Facial Image Identification](https://arxiv.org/abs/2603.07515)|--|
### Single-modal Mixed-generation Video Benchmarks
|Dataset|Year|Task|Manipulated Modality|\# of real videos|\# of fake videos|Paper|Link|
|:-:|:-:|:-:|:-:|:-:|:-:|-|-|
|FakeI2V-Bench|2026|Classification & Benchmarking|Visual|25,053|72,495|[FakeI2V-Bench: Benchmarking the Applicability of Image-level Deepfake Detectors for Deepfake Video Detection](https://arxiv.org/abs/2608.03096)|[Download](https://github.com/CryptoAILab/FakeI2V-Bench)|

> **Note:** FakeI2V-Bench aggregates 97,548 videos from CDFV2, DFD, GenVideo, and GenVidBench rather than introducing an entirely new video collection.
### Multi-modal Audio-Visual Datasets
|Dataset|Year|Task|Manipulated Modality|\# of real videos|\# of fake videos|Paper|Link|
|:-:|:-:|:-:|:-:|:-:|:-:|-|-|
|FakeAVCeleb|2021|Classification|Visual & Audio|500|19,500|[FakeAVCeleb: A Novel Audio-Video Multimodal Deepfake Dataset](https://arxiv.org/abs/2108.05080)|[Download](https://sites.google.com/view/fakeavcelebdash-lab/)|
|TMC|2022|Classification & Temporal Grounding|Visual & Audio|2,563|4,380|[Trusted Media Challenge Dataset and User Study](https://arxiv.org/abs/2201.04788)|-|
|LAV-DF|2022|Classification & Temporal Grounding|Visual & Audio|36,431|99,873|[Do You Really Mean That? Content Driven Audio-Visual Deepfake Dataset and Multimodal Method for Temporal Forgery Localization](https://arxiv.org/abs/2204.06228)|[Download](https://github.com/ControlNet/LAV-DF)|
|DefakeAVMiT|2023|Classification|Visual & Audio|540|6,480|[AVoiD-DF: Audio-Visual Joint Learning for Detecting Deepfake](https://doi.org/10.1109/TIFS.2023.3262148)|-|
|AV-Deepfake1M|2023|Classification & Temporal Grounding|Visual & Audio|286,721|860,039|[AV-Deepfake1M: A Large-Scale LLM-Driven Audio-Visual Deepfake Dataset](https://arxiv.org/abs/2311.15308)|[Download](https://github.com/ControlNet/AV-Deepfake1M)|
|MMDFD|2023|Classification|Visual & Audio & Text|1,500|5,000|[MMDFD- A Multimodal Custom Dataset for Deepfake Detection](https://doi.org/10.1145/3607947.3608013)|-|
|PolyGlotFake|2024|Classification|Visual & Audio & Text|766|14,472|[PolyGlotFake: A Novel Multilingual and Multimodal DeepFake Dataset](https://arxiv.org/abs/2405.08838)|[Download](https://github.com/tobuta/PolyGlotFake)|
|DeepFake-eval-2024|2025|Classification|Visual & Audio|1,208|767|[Deepfake-Eval-2024: A Multi-Modal In-the-Wild Benchmark of Deepfakes Circulated in 2024](https://arxiv.org/abs/2503.02857)|-|
|DDL|2025|Classification/Spatial Grounding/Temporal Grounding|Visual & Audio|367K(V)/97K(A)|1.8M|[DDL: A Large-Scale Datasets for Deepfake Detection and Localization in Diversified Real-World Scenarios](https://arxiv.org/abs/2506.23292)|-|
|AV-Deepfake1M++|2025|Classification & Temporal Grounding|Visual & Audio|627,936|1,423,218|[AV-Deepfake1M++: A Large-Scale Audio-Visual Deepfake Benchmark with Real-World Perturbations](https://arxiv.org/abs/2507.20579)|[Download](https://deepfakes1m.github.io/2025)|
|DeepfakeBench-MM (Mega-MMDF)|2025|Classification|Visual & Audio|580,000|1,100,000|[DeepfakeBench-MM: A Comprehensive Benchmark for Multimodal Deepfake Detection](https://arxiv.org/pdf/2510.22622)|-|

### Multi-modal Text-Visual Datasets
|Dataset|Year|Task|Manipulated Modality|\# of real image-text pairs|\# of fake image-text pairs|Paper|Link|
|:-:|:-:|:-:|:-:|:-:|:-:|-|-|
|DGM4|2023|Classification & Spatial Grounding & Text Grounding|Visual & Text|77,426|152,574|[DGM4: Detecting and Grounding Multi-Modal Media Manipulation and Beyond](https://arxiv.org/abs/2309.14203)|[Download](https://github.com/rshaojimmy/MultiModal-DeepFake)|

### Benchmarks and Evaluation Studies

- ![WACV 2027](https://img.shields.io/badge/WACV-2027-7b61b8?style=flat-square) 🔥 **DF26: We Cannot Tell Fake From Real Anymore** · [📄 Paper](https://arxiv.org/abs/2609.07369) · [🤗 Dataset](https://huggingface.co/datasets/DF26/DF26)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **When AUC Misleads: Polarization-Aware Evaluation of Deepfake Detectors under Domain Shift** · [📄 Paper](https://arxiv.org/pdf/2606.19184)
- ![CVPR 2026](https://img.shields.io/badge/CVPR-2026-1f6feb?style=flat-square) 🔥 **Pixels Don't Lie (But Your Detector Might): Bootstrapping MLLM-as-a-Judge for Trustworthy Deepfake Detection and Reasoning Supervision** · [📄 Paper](https://arxiv.org/abs/2602.19715) · [💻 Code](https://github.com/KjAeRsTuIsK/DeepfakeJudge)
- ![CVPR 2026](https://img.shields.io/badge/CVPR-2026-1f6feb?style=flat-square) 🔥 **A Sanity Check for Multi-In-Domain Face Forgery Detection in the Real World** · [📄 Paper](https://arxiv.org/pdf/2512.04837)
- ![CVPR 2026](https://img.shields.io/badge/CVPR-2026-1f6feb?style=flat-square) 🔥 **DeepfakeImpact: A Two-Stage Benchmark with Real-World Impact in Deepfake Detection** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2026/html/Gong_DeepfakeImpact_A_Two-Stage_Benchmark_with_Real-World_Impact_in_Deepfake_Detection_CVPR_2026_paper.html)
- ![CVPR 2026](https://img.shields.io/badge/CVPR-2026-1f6feb?style=flat-square) 🔥 **TriDF: Evaluating Perception, Detection, and Hallucination for Interpretable DeepFake Detection** · [📄 Paper](https://arxiv.org/abs/2512.10652) · [💻 Code](https://github.com/j1anglin/TriDF) `Explainable`
- ![CVPR 2026](https://img.shields.io/badge/CVPR-2026-1f6feb?style=flat-square) 🔥 **AVFakeBench: A Comprehensive Audio-Video Forgery Detection Benchmark for AV-LMMs** · [📄 Paper](https://arxiv.org/abs/2511.21251) `Audio-Visual`
- ![CVPR Findings 2026](https://img.shields.io/badge/CVPR%20Findings-2026-1f6feb?style=flat-square) 🔥 **The DeepSpeak Dataset** · [📄 Paper](https://arxiv.org/abs/2408.05366) `Audio-Visual`
- ![CVPRW 2026](https://img.shields.io/badge/CVPRW-2026-8a8f98?style=flat-square) 🔥 **Robust Deepfake Detection, NTIRE 2026 Challenge: Report** · [📄 Paper](https://arxiv.org/abs/2604.24163)
- ![ICLR 2026](https://img.shields.io/badge/ICLR-2026-1f6feb?style=flat-square) 🔥 **Tell me Habibi, is it Real or Fake?** · [📄 Paper](https://arxiv.org/abs/2505.22581) `Audio-Visual`
- ![ICML 2026](https://img.shields.io/badge/ICML-2026-1f6feb?style=flat-square) 🔥 **Proactive Defense Benchmark against Deepfake Generation** · [📄 Paper](https://proceedings.mlr.press/v306/baek26e.html) · [💻 Code](https://github.com/proactivedefensebenchmark/proactivedefensebenchmark)
- ![WACV 2026](https://img.shields.io/badge/WACV-2026-7b61b8?style=flat-square) 🔥 **ExDDV: A New Dataset for Explainable Deepfake Detection in Video** · [📄 Paper](https://openaccess.thecvf.com/content/WACV2026/html/Hondru_ExDDV_A_New_Dataset_for_Explainable_Deepfake_Detection_in_Video_WACV_2026_paper.html) · [💻 Code](https://github.com/vladhondru25/ExDDV) `Explainable`
- ![WACV 2026](https://img.shields.io/badge/WACV-2026-7b61b8?style=flat-square) 🔥 **TalkingHeadBench: A Multi-Modal Benchmark & Analysis of Talking-Head DeepFake Detection** · [📄 Paper](https://openaccess.thecvf.com/content/WACV2026/html/Xiong_TalkingHeadBench_A_Multi-Modal_Benchmark__Analysis_of_Talking-Head_DeepFake_Detection_WACV_2026_paper.html)
- ![ICASSP 2026](https://img.shields.io/badge/ICASSP-2026-7b61b8?style=flat-square) 🔥 **Beyond Face Swapping: A Diffusion-Based Digital Human Benchmark for Multimodal Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2505.16512) · [💻 Code](https://github.com/DigiFakeAV/DigiFakeAV-v1) `Audio-Visual`
- ![ICASSP 2026](https://img.shields.io/badge/ICASSP-2026-7b61b8?style=flat-square) 🔥 **DiffFace-Edit: A Diffusion-Based Facial Dataset for Forgery-Semantic Driven Deepfake Detection Analysis** · [📄 Paper](https://arxiv.org/abs/2601.13551)
- ![TPAMI 2026](https://img.shields.io/badge/TPAMI-2026-2e8b57?style=flat-square) 🔥 **DREAM: A Benchmark Study for Deepfake PhotoRealism AssessMent** · [📄 Paper](https://doi.org/10.1109/tpami.2026.3663547)
- ![PR 2026](https://img.shields.io/badge/PR-2026-2e8b57?style=flat-square) 🔥 **Leveraging avatar fingerprinting: A multi-generator photorealistic talking-head public database and benchmark** · [📄 Paper](https://doi.org/10.1016/j.patcog.2026.114834) · [💻 Code](https://github.com/BiDAlab/AVAPrintDB) `Human Motion`
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **The Search for Statistical Indistinguishability Between Real and Fake Images** · [📄 Paper](https://arxiv.org/abs/2610.39014) `General AIGI`
- ![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-1f6feb?style=flat-square) 🔥 **DeepfakeGenome: Toward Next-Generation Deepfake Attribution** · [📄 Paper](https://arxiv.org/abs/2611.06046)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **Pulse or Provenance? What rPPG-Based Deepfake Detectors Learn** · [📄 Paper](https://arxiv.org/abs/2611.13992) `Physics`
- ![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-1f6feb?style=flat-square) 🔥 **BodyBench: Evaluating Adversarial Image Defenses Against AI Nudification Inpainting** · [📄 Paper](https://neurips.cc/virtual/2026/poster/139845)
- ![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-1f6feb?style=flat-square) 🔥 **RVCBench: Benchmarking Robustness of Voice Cloning Across Modern Audio Generation Models** · [📄 Paper](https://arxiv.org/abs/2602.00443) · [💻 Code](https://github.com/nanboy-ronan/RVCBench) `Voice`
- ![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-1f6feb?style=flat-square) 🔥 **VIPBench: A Human-Aligned Benchmark for Voice Identity Perception in the Age of Voice Cloning** · [📄 Paper](https://openreview.net/forum?id=cHQRKyboN9) `Voice`
- ![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-1f6feb?style=flat-square) 🔥 **Voice "Cloning" Is Actually Style Transfer** · [📄 Paper](https://openreview.net/forum?id=9oCb1fNV0g) · [💻 Code](https://github.com/kzhou-cloud/voice-cloning-public) `Voice`
- ![ACM MM 2026](https://img.shields.io/badge/ACM%20MM-2026-1f6feb?style=flat-square) 🔥 **Listening Deepfake Detection: A New Perspective Beyond Speaking-Centric Forgery Analysis** · [📄 Paper](https://arxiv.org/abs/2604.12650) `Audio-Visual`
- ![ACM MM 2026](https://img.shields.io/badge/ACM%20MM-2026-1f6feb?style=flat-square) 🔥 **Explainable Deepfake Detection Challenge** · [📄 Paper](https://arxiv.org/abs/2607.21007) `Explainable`
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **MOZAIC: An Audio-Video Deepfake Benchmark for Telling What Is Fake** · [📄 Paper](https://arxiv.org/abs/2611.31301) · [💻 Code](https://github.com/VectorInstitute/mozaic) · [🤗 Dataset](https://huggingface.co/datasets/vector-institute/Mozaic) `Audio-Visual` `Explainable`
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **Why Does Deepfake Detection Fail in the Real World? A Comprehensive Study and Dataset** · [📄 Paper](https://arxiv.org/abs/2611.35896)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **When Stillness Looks Fake: Mouth Dynamics Bias in Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2611.38821)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **FairTalking-Bench: A Large-Scale Demographic-Balanced Talking-Head Video Benchmark for Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2611.38010)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **What a Deepfake Score Does Not Tell You: Same-Source Controls for Face-Forgery and Generated-Video Detectors** · [📄 Paper](https://arxiv.org/abs/2612.30036) `Video`
- ![arXiv 2025](https://img.shields.io/badge/arXiv-2025-b31b1b?style=flat-square) **LLMs Are Not Yet Ready for Deepfake Image Detection** · [📄 Paper](https://arxiv.org/abs/2506.10474)
- ![Visual Intelligence 2025](https://img.shields.io/badge/Visual%20Intelligence-2025-2e8b57?style=flat-square) **SHIELD: An Evaluation Benchmark for Face Spoofing and Forgery Detection with Multimodal Large Language Models** · [📄 Paper](https://arxiv.org/abs/2402.04178) · [💻 Code](https://github.com/laiyingxin2/SHIELD)
- ![arXiv 2025](https://img.shields.io/badge/arXiv-2025-b31b1b?style=flat-square) **Can Multi-Modal (Reasoning) LLMs Work as Deepfake Detectors** · [📄 Paper](https://arxiv.org/pdf/2503.20084)
- ![ICLR 2025](https://img.shields.io/badge/ICLR-2025-1f6feb?style=flat-square) **ILLUSION: Unveiling Truth with a Comprehensive Multi-Modal, Multi-Lingual Deepfake Dataset** · [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/08f9de0232c0b485110237f6e6cf88f1-Abstract-Conference.html) `Audio-Visual`
- ![CVPR 2025](https://img.shields.io/badge/CVPR-2025-1f6feb?style=flat-square) **Forensics-Bench: A Comprehensive Forgery Detection Benchmark Suite for Large Vision Language Models** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2025/html/Wang_Forensics-Bench_A_Comprehensive_Forgery_Detection_Benchmark_Suite_for_Large_Vision_CVPR_2025_paper.html) · [💻 Code](https://github.com/Forensics-Bench/Forensics-Bench) `Explainable` `General AIGI`
- ![ACM MM 2025](https://img.shields.io/badge/ACM%20MM-2025-1f6feb?style=flat-square) **Multiverse Through Deepfakes: The MultiFakeVerse Dataset of Person-Centric Visual and Conceptual Manipulations** · [📄 Paper](https://doi.org/10.1145/3746027.3758283) · [💻 Code](https://github.com/Parul-Gupta/MultiFakeVerse)
- ![ACM MM 2025](https://img.shields.io/badge/ACM%20MM-2025-1f6feb?style=flat-square) **A Large-scale Universal Evaluation Benchmark For Face Forgery Detection** · [📄 Paper](https://doi.org/10.1145/3746027.3758194) · [💻 Code](https://github.com/HengruiLou/DeepFaceGen)
- ![ACM MM 2025](https://img.shields.io/badge/ACM%20MM-2025-1f6feb?style=flat-square) **MFFI: Multi-Dimensional Face Forgery Image Dataset for Real-World Scenarios** · [📄 Paper](https://doi.org/10.1145/3746027.3758280)
- ![TIFS 2025](https://img.shields.io/badge/TIFS-2025-2e8b57?style=flat-square) **Semantic Contextualization of Face Forgery: A New Definition, Dataset, and Detection Method** · [📄 Paper](https://doi.org/10.1109/TIFS.2025.3557667)
- ![ACM MM 2025](https://img.shields.io/badge/ACM%20MM-2025-1f6feb?style=flat-square) **AV-Deepfake1M++: A Large-Scale Audio-Visual Deepfake Benchmark with Real-World Perturbations** · [📄 Paper](https://doi.org/10.1145/3746027.3761979) · [💻 Code](https://github.com/ControlNet/AV-Deepfake1M) `Audio-Visual`
- ![arXiv 2024](https://img.shields.io/badge/arXiv-2024-b31b1b?style=flat-square) **Nearly Solved? Robust Deepfake Detection Requires More than Visual Forensics** · [📄 Paper](https://arxiv.org/abs/2412.05676)
- ![CVPRW 2024](https://img.shields.io/badge/CVPRW-2024-8a8f98?style=flat-square) **Can ChatGPT Detect DeepFakes? A Study of Using Multimodal Large Language Models for Media Forensics** · [📄 Paper](https://arxiv.org/abs/2403.14077)
- ![ACM ICMRW 2024](https://img.shields.io/badge/ACM%20ICMRW-2024-8a8f98?style=flat-square) **Towards Quantitative Evaluation of Explainable AI Methods for Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2404.18649) · [💻 Code](https://github.com/IDT-ITI/XAI-Deepfakes)
- ![ACM MM 2024](https://img.shields.io/badge/ACM%20MM-2024-1f6feb?style=flat-square) **Diffusion Facial Forgery Detection** · [📄 Paper](https://arxiv.org/abs/2401.15859)
- ![ACM MM 2024](https://img.shields.io/badge/ACM%20MM-2024-1f6feb?style=flat-square) **1M-Deepfakes Detection Challenge** · [📄 Paper](https://arxiv.org/abs/2409.06991) · [💻 Code](https://github.com/ControlNet/AV-Deepfake1M)
- ![NeurIPS 2024](https://img.shields.io/badge/NeurIPS-2024-1f6feb?style=flat-square) **DF40: Toward Next-Generation Deepfake Detection** · [📄 Paper](https://neurips.cc/virtual/2024/poster/97670) · [💻 Code](https://github.com/YZY-stack/DF40)
- ![NeurIPS 2024](https://img.shields.io/badge/NeurIPS-2024-1f6feb?style=flat-square) **A Hitchhiker's Guide to Fine-Grained Face Forgery Detection Using Common Sense Reasoning** · [📄 Paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/059d2b9188cdb7ae00f4d78cc9469704-Abstract-Datasets_and_Benchmarks_Track.html) · [💻 Code](https://github.com/NickyFot/HitchhikersGuide) `Explainable`
- ![AAAI 2023](https://img.shields.io/badge/AAAI-2023-1f6feb?style=flat-square) **The Value of AI Guidance in Human Examination of Synthetically-Generated Faces** · [📄 Paper](https://ojs.aaai.org/index.php/AAAI/article/view/25734) `Explainable`
- ![ACM MM 2023](https://img.shields.io/badge/ACM%20MM-2023-1f6feb?style=flat-square) **RetouchingFFHQ: A Large-scale Dataset for Fine-grained Face Retouching Detection** · [📄 Paper](https://doi.org/10.1145/3581783.3611843)
- ![TCSVT 2023](https://img.shields.io/badge/TCSVT-2023-2e8b57?style=flat-square) **FakePoI: A Large-Scale Fake Person of Interest Video Detection Benchmark and a Strong Baseline** · [📄 Paper](https://doi.org/10.1109/tcsvt.2023.3269742) · [💻 Code](https://github.com/cslltian/deepfake-detection)
- ![ACM MMW 2021](https://img.shields.io/badge/ACM%20MMW-2021-8a8f98?style=flat-square) **Evaluation of an Audio-Video Multimodal Deepfake Dataset using Unimodal and Multimodal Detectors** · [📄 Paper](https://arxiv.org/abs/2109.02993) · [💻 Code](https://github.com/DASH-Lab/FakeAVCeleb)
- ![ICCV 2019](https://img.shields.io/badge/ICCV-2019-1f6feb?style=flat-square) **FaceForensics++: Learning to Detect Manipulated Facial Images** · [📄 Paper](https://arxiv.org/abs/1901.08971) · [💻 Code](https://github.com/ondyari/FaceForensics)

<p align="right"><a href="#readme-top">⬆ back to top</a></p>

---

## 🔍 Passive Detection

### Low-level Artifacts

- ![TDSC 2026](https://img.shields.io/badge/TDSC-2026-2e8b57?style=flat-square) 🔥 **Unveiling Deepfakes: A Frequency-Aware Triple Branch Network for Deepfake Detection** · [📄 Paper](https://arxiv.org/pdf/2604.17477) · [💻 Code](https://github.com/injooker/Unveiling_Deepfake)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **Phase4DFD: Multi-Domain Phase-Aware Attention for Deepfake Detection** · [📄 Paper](https://arxiv.org/pdf/2601.05861)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **Deepfake Detection Generalization with Diffusion Noise** · [📄 Paper](https://arxiv.org/pdf/2604.14570)
- ![PLOS ONE 2026](https://img.shields.io/badge/PLOS%20ONE-2026-2e8b57?style=flat-square) 🔥 **Multiple Contexts and Frequencies Aggregation Network for Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2408.01668v1)
- ![AAAI 2026](https://img.shields.io/badge/AAAI-2026-1f6feb?style=flat-square) 🔥 **Exposing DeepFakes via Hyperspectral Domain Mapping** · [📄 Paper](https://arxiv.org/abs/2511.11732)
- ![TIFS 2026](https://img.shields.io/badge/TIFS-2026-2e8b57?style=flat-square) 🔥 **Deepfake Detection via Exploring Degradation Inconsistency** · [📄 Paper](https://doi.org/10.1109/TIFS.2026.3695433)
- ![IJCV 2026](https://img.shields.io/badge/IJCV-2026-2e8b57?style=flat-square) 🔥 **Cascaded Cross-Attention Vision Transformers with Wavelet-Based Encodings for DeepFake Detection** · [📄 Paper](https://doi.org/10.1007/s11263-026-02806-2)
- ![NeurIPS 2025](https://img.shields.io/badge/NeurIPS-2025-1f6feb?style=flat-square) **From Specificity to Generality: Revisiting Generalizable Artifacts in Detecting Face Deepfakes** · [📄 Paper](https://arxiv.org/pdf/2504.04827)
- ![ACM MM 2025](https://img.shields.io/badge/ACM%20MM-2025-1f6feb?style=flat-square) **SpecXNet: A Dual-Domain Convolutional Network for Robust Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2509.22070) · [💻 Code](https://github.com/tanvirnwu/SpecXNet_ACM_MM_2025)
- ![arXiv 2025](https://img.shields.io/badge/arXiv-2025-b31b1b?style=flat-square) **Forgery Guided Learning Strategy with Dual Perception Network for Deepfake Cross-domain Detection** · [📄 Paper](https://arxiv.org/pdf/2508.10741)
- ![arXiv 2025](https://img.shields.io/badge/arXiv-2025-b31b1b?style=flat-square) **Towards Generalizable Deepfake Detection with Spatial-Frequency Collaborative Learning and Hierarchical Cross-Modal Fusion** · [📄 Paper](https://arxiv.org/abs/2504.17223)
- ![ACM MM 2025](https://img.shields.io/badge/ACM%20MM-2025-1f6feb?style=flat-square) **WMamba: Wavelet-based Mamba for Face Forgery Detection** · [📄 Paper](https://arxiv.org/abs/2501.09617)
- ![WACVW 2025](https://img.shields.io/badge/WACVW-2025-8a8f98?style=flat-square) **Wavelet-Driven Generalizable Framework for Deepfake Face Forgery Detection** · [📄 Paper](https://arxiv.org/pdf/2409.18301) · [💻 Code](https://github.com/lalithbharadwajbaru/Wavelet-CLIP)
- ![PR 2025](https://img.shields.io/badge/PR-2025-2e8b57?style=flat-square) **Distilled Transformers with Locally Enhanced Global Representations for Face Forgery Detection** · [📄 Paper](https://www.sciencedirect.com/science/article/abs/pii/S0031320324010045)
- ![WIFS 2025](https://img.shields.io/badge/WIFS-2025-7b61b8?style=flat-square) **ADD: An Automated Neural Architecture Search Baseline for Deepfake Detection** · [📄 Paper](https://ieeexplore.ieee.org/document/11458560) `NAS`
- ![ICML 2025](https://img.shields.io/badge/ICML-2025-1f6feb?style=flat-square) **STD-FD: Spatio-Temporal Distribution Fitting Deviation for AIGC Forgery Identification** · [📄 Paper](https://icml.cc/virtual/2025/poster/45231) · [💻 Code](https://github.com/HengruiLou/STDFD) `General AIGI`
- ![TCSVT 2025](https://img.shields.io/badge/TCSVT-2025-2e8b57?style=flat-square) **LGDF-Net: Local and Global Feature-Based Dual-Branch Fusion Networks for Deepfake Detection** · [📄 Paper](https://doi.org/10.1109/tcsvt.2025.3530402)
- ![CVPR 2024](https://img.shields.io/badge/CVPR-2024-1f6feb?style=flat-square) **Rethinking the Up-Sampling Operations in CNN-based Generative Network for Generalizable Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2312.10461) · [💻 Code](https://github.com/chuangchuangtan/NPR-DeepfakeDetection) `General AIGI`
- ![CVPR 2024](https://img.shields.io/badge/CVPR-2024-1f6feb?style=flat-square) **LAA-Net: Localized Artifact Attention Network for Quality-Agnostic and Generalizable Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2401.13856) · [💻 Code](https://github.com/10Ring/LAA-Net)
- ![arXiv 2024](https://img.shields.io/badge/arXiv-2024-b31b1b?style=flat-square) **Data-Independent Operator: A Training-Free Artifact Representation Extractor for Generalizable Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2403.06803)
- ![TIFS 2024](https://img.shields.io/badge/TIFS-2024-2e8b57?style=flat-square) **GenFace: A Large-Scale Fine-Grained Face Forgery Benchmark and Cross Appearance-Edge Learning** · [📄 Paper](https://arxiv.org/abs/2402.02003) · [💻 Code](https://github.com/Jenine-321/GenFace)
- ![AAAI 2024](https://img.shields.io/badge/AAAI-2024-1f6feb?style=flat-square) **Frequency-Aware Deepfake Detection: Improving Generalizability through Frequency Space Learning** · [📄 Paper](https://arxiv.org/abs/2403.07240) · [💻 Code](https://github.com/chuangchuangtan/FreqNet-DeepfakeDetection)
- ![arXiv 2024](https://img.shields.io/badge/arXiv-2024-b31b1b?style=flat-square) **FakeFormer: Efficient Vulnerability-Driven Transformers for Generalisable Deepfake Detection** · [📄 Paper](https://arxiv.org/pdf/2410.21964) · [💻 Code](https://github.com/10Ring/FakeFormer)
- ![TMM 2024](https://img.shields.io/badge/TMM-2024-2e8b57?style=flat-square) **GLFF: Global and Local Feature Fusion for AI-synthesized Image Detection** · [📄 Paper](https://arxiv.org/abs/2211.08615) · [💻 Code](https://github.com/littlejuyan/GLFF)
- ![TIFS 2024](https://img.shields.io/badge/TIFS-2024-2e8b57?style=flat-square) **ForensicsForest Family: A Series of Multi-Scale Hierarchical Cascade Forests for Detecting GAN-Generated Faces** · [📄 Paper](https://doi.org/10.1109/tifs.2024.3395013)
- ![TIFS 2024](https://img.shields.io/badge/TIFS-2024-2e8b57?style=flat-square) **Attention Consistency Refined Masked Frequency Forgery Representation for Generalizing Face Forgery Detection** · [📄 Paper](https://doi.org/10.1109/tifs.2024.3516561) · [💻 Code](https://github.com/chenboluo/ACMF)
- ![IJCV 2024](https://img.shields.io/badge/IJCV-2024-2e8b57?style=flat-square) **WATCHER: Wavelet-Guided Texture-Content Hierarchical Relation Learning for Deepfake Detection** · [📄 Paper](https://doi.org/10.1007/s11263-024-02116-5)
- ![IJCV 2024](https://img.shields.io/badge/IJCV-2024-2e8b57?style=flat-square) **SA3WT: Adaptive Wavelet-Based Transformer with Self-Paced Auto Augmentation for Face Forgery Detection** · [📄 Paper](https://doi.org/10.1007/s11263-024-02091-x)
- ![TCSVT 2024](https://img.shields.io/badge/TCSVT-2024-2e8b57?style=flat-square) **Face Forgery Detection via Multi-Feature Fusion and Local Enhancement** · [📄 Paper](https://doi.org/10.1109/tcsvt.2024.3390945) · [💻 Code](https://github.com/jhchen1998/DeepfakeDetection)
- ![TCSVT 2024](https://img.shields.io/badge/TCSVT-2024-2e8b57?style=flat-square) **A Detail-Aware Transformer to Generalizable Face Forgery Detection** · [📄 Paper](https://doi.org/10.1109/tcsvt.2024.3509693)
- ![AAAI 2023](https://img.shields.io/badge/AAAI-2023-1f6feb?style=flat-square) **Noise based deepfake detection via multi-head relative-interaction** · [📄 Paper](https://ojs.aaai.org/index.php/AAAI/article/view/26701/26473)
- ![CVPR 2023](https://img.shields.io/badge/CVPR-2023-1f6feb?style=flat-square) **Dynamic Graph Learning with Content-guided Spatial-Frequency Relation Reasoning for Deepfake Detection** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Wang_Dynamic_Graph_Learning_With_Content-Guided_Spatial-Frequency_Relation_Reasoning_for_Deepfake_CVPR_2023_paper.pdf)
- ![ICCV 2023](https://img.shields.io/badge/ICCV-2023-1f6feb?style=flat-square) **DIRE for Diffusion-Generated Image Detection** · [📄 Paper](https://arxiv.org/pdf/2303.09295) · [💻 Code](https://github.com/ZhendongWang6/DIRE) `General AIGI`
- ![ICASSP 2023](https://img.shields.io/badge/ICASSP-2023-7b61b8?style=flat-square) **On the detection of synthetic images generated by diffusion models** · [📄 Paper](https://arxiv.org/abs/2211.00680) · [💻 Code](https://github.com/grip-unina/DMimageDetection) `General AIGI`
- ![IJCAI 2023](https://img.shields.io/badge/IJCAI-2023-1f6feb?style=flat-square) **Discrepancy-Guided Reconstruction Learning for Image Forgery Detection** · [📄 Paper](https://www.ijcai.org/proceedings/2023/154)
- ![TIFS 2023](https://img.shields.io/badge/TIFS-2023-2e8b57?style=flat-square) **F2Trans: High-Frequency Fine-Grained Transformer for Face Forgery Detection** · [📄 Paper](https://doi.org/10.1109/tifs.2022.3233774)
- ![TIFS 2023](https://img.shields.io/badge/TIFS-2023-2e8b57?style=flat-square) **Constructing New Backbone Networks via Space-Frequency Interactive Convolution for Deepfake Detection** · [📄 Paper](https://doi.org/10.1109/tifs.2023.3324739) · [💻 Code](https://github.com/EricGzq/SFIConv)
- ![TIFS 2023](https://img.shields.io/badge/TIFS-2023-2e8b57?style=flat-square) **Adaptive Texture and Spectrum Clue Mining for Generalizable Face Forgery Detection** · [📄 Paper](https://doi.org/10.1109/tifs.2023.3344293)
- ![TMM 2023](https://img.shields.io/badge/TMM-2023-2e8b57?style=flat-square) **Exposing Deepfake Face Forgeries With Guided Residuals** · [📄 Paper](https://doi.org/10.1109/tmm.2023.3237169)
- ![TMM 2023](https://img.shields.io/badge/TMM-2023-2e8b57?style=flat-square) **MCS-GAN: A Different Understanding for Generalization of Deep Forgery Detection** · [📄 Paper](https://doi.org/10.1109/tmm.2023.3279993)
- ![TMM 2023](https://img.shields.io/badge/TMM-2023-2e8b57?style=flat-square) **Hierarchical Forgery Classifier on Multi-Modality Face Forgery Clues** · [📄 Paper](https://doi.org/10.1109/tmm.2023.3304913) · [💻 Code](https://github.com/EdWhites/HFC-MFFD)
- ![TCSVT 2023](https://img.shields.io/badge/TCSVT-2023-2e8b57?style=flat-square) **Interactive Two-Stream Network Across Modalities for Deepfake Detection** · [📄 Paper](https://doi.org/10.1109/tcsvt.2023.3269841)
- ![TCSVT 2023](https://img.shields.io/badge/TCSVT-2023-2e8b57?style=flat-square) **Spatial-Temporal Frequency Forgery Clue for Video Forgery Detection in VIS and NIR Scenario** · [📄 Paper](https://doi.org/10.1109/tcsvt.2023.3281475)
- ![AAAI 2022](https://img.shields.io/badge/AAAI-2022-1f6feb?style=flat-square) **FrePGAN: Robust Deepfake Detection Using Frequency-level Perturbations** · [📄 Paper](https://arxiv.org/abs/2202.03347)
- ![AAAI 2022](https://img.shields.io/badge/AAAI-2022-1f6feb?style=flat-square) **ADD: Frequency Attention and Multi-View based Knowledge Distillation to Detect Low-Quality Compressed Deepfake Images** · [📄 Paper](https://arxiv.org/abs/2112.03553) · [💻 Code](https://github.com/Leminhbinh0209/ADD)
- ![CVPR 2021](https://img.shields.io/badge/CVPR-2021-1f6feb?style=flat-square) **Multi-attentional Deepfake Detection** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2021/papers/Zhao_Multi-Attentional_Deepfake_Detection_CVPR_2021_paper.pdf) · [💻 Code](https://github.com/yoctta/multiple-attention)
- ![CVPR 2021](https://img.shields.io/badge/CVPR-2021-1f6feb?style=flat-square) **Spatial-Phase Shallow Learning: Rethinking Face Forgery Detection in Frequency Domain** · [📄 Paper](https://arxiv.org/abs/2103.01856)
- ![CVPR 2021](https://img.shields.io/badge/CVPR-2021-1f6feb?style=flat-square) **Generalizing Face Forgery Detection with High-frequency Features** · [📄 Paper](https://arxiv.org/abs/2103.12376)
- ![CVPR 2021](https://img.shields.io/badge/CVPR-2021-1f6feb?style=flat-square) **Frequency-aware Discriminative Feature Learning Supervised by Single-Center Loss for Face Forgery Detection** · [📄 Paper](https://arxiv.org/abs/2103.09096)
- ![AAAI 2021](https://img.shields.io/badge/AAAI-2021-1f6feb?style=flat-square) **Local Relation Learning for Face Forgery Detection** · [📄 Paper](https://arxiv.org/pdf/2105.02577)
- ![IJCAI 2021](https://img.shields.io/badge/IJCAI-2021-1f6feb?style=flat-square) **Beyond the Spectrum: Detecting Deepfakes via Re-Synthesis** · [📄 Paper](https://arxiv.org/abs/2105.14376) · [💻 Code](https://github.com/SSAW14/BeyondtheSpectrum)
- ![CVPR 2020](https://img.shields.io/badge/CVPR-2020-1f6feb?style=flat-square) **Global Texture Enhancement for Fake Face Detection In the Wild** · [📄 Paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Liu_Global_Texture_Enhancement_for_Fake_Face_Detection_in_the_Wild_CVPR_2020_paper.pdf) · [💻 Code](https://github.com/liuzhengzhe/Global_Texture_Enhancement_for_Fake_Face_Detection_in_the-Wild)
- ![ECCV 2020](https://img.shields.io/badge/ECCV-2020-1f6feb?style=flat-square) **Thinking in Frequency: Face Forgery Detection by Mining Frequency-aware Clues** · [📄 Paper](https://arxiv.org/abs/2007.09355)
- ![WIFS 2018](https://img.shields.io/badge/WIFS-2018-7b61b8?style=flat-square) **Mesonet: a compact facial video forgery detection network** · [📄 Paper](https://ieeexplore.ieee.org/document/8630761/) · [💻 Code](https://github.com/DariusAf/MesoNet)

### Spatiotemporal and Physical Consistency

- ![ICLR 2026](https://img.shields.io/badge/ICLR-2026-1f6feb?style=flat-square) 🔥 **Exploring specular reflection inconsistency for generalizable face forgery detection** · [📄 Paper](https://arxiv.org/pdf/2602.06452)
- ![ICML 2026](https://img.shields.io/badge/ICML-2026-1f6feb?style=flat-square) 🔥 **Ariadne's Thread of LipSync: Unraveling Forgeries via Inconsistency between Lip Motions and Head Poses** · [📄 Paper](https://proceedings.mlr.press/v306/she26a.html) `Audio-Visual`
- ![TPAMI 2026](https://img.shields.io/badge/TPAMI-2026-2e8b57?style=flat-square) 🔥 **Delving Deep Into Unraveling Spatio-Temporal Forgery Cues for Face Forgery Video Detection** · [📄 Paper](https://doi.org/10.1109/tpami.2026.3739838)
- ![TBIOM 2026](https://img.shields.io/badge/TBIOM-2026-2e8b57?style=flat-square) 🔥 **Do You See What I Say? Generalizable Deepfake Detection based on Visual Speech Recognition** · [📄 Paper](https://arxiv.org/pdf/2511.22443)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **Can a World Model Predict a Deepfake Video? A Consistency Margin Prior for Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2611.21846)
- ![CVPR 2025](https://img.shields.io/badge/CVPR-2025-1f6feb?style=flat-square) **Face Forgery Video Detection via Temporal Forgery Cue Unraveling** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Face_Forgery_Video_Detection_via_Temporal_Forgery_Cue_Unraveling_CVPR_2025_paper.pdf) · [💻 Code](https://github.com/zhenglab/TFCU)
- ![arXiv 2025](https://img.shields.io/badge/arXiv-2025-b31b1b?style=flat-square) **VoD: Learning Volume of Differences for Video-Based Deepfake Detection** · [📄 Paper](https://arxiv.org/pdf/2503.07607) · [💻 Code](https://github.com/xuyingzhongguo/VoD)
- ![ICME 2025](https://img.shields.io/badge/ICME-2025-7b61b8?style=flat-square) **GC-ConsFlow: Leveraging Optical Flow Residuals and Global Context for Robust Deepfake Detection** · [📄 Paper](https://arxiv.org/pdf/2501.13435)
- ![ICCV 2025](https://img.shields.io/badge/ICCV-2025-1f6feb?style=flat-square) **Vulnerability-Aware Spatio-Temporal Learning for Generalizable and Interpretable Deepfake Video Detection** · [📄 Paper](https://arxiv.org/pdf/2501.01184) · [💻 Code](https://github.com/10Ring/FakeSTormer)
- ![ICCV 2025](https://img.shields.io/badge/ICCV-2025-1f6feb?style=flat-square) **Beyond Spatial Frequency: Pixel-wise Temporal Frequency-based Deepfake Video Detection** · [📄 Paper](https://arxiv.org/abs/2507.02398) · [💻 Code](https://github.com/rama0126/PwTF-DVD)
- ![arXiv 2025](https://img.shields.io/badge/arXiv-2025-b31b1b?style=flat-square) **Detecting Lip-Syncing Deepfakes: Vision Temporal Transformer for Analyzing Mouth Inconsistencies** · [📄 Paper](https://arxiv.org/pdf/2504.01470) · [💻 Code](https://github.com/skrantidatta/LIPINC-V2)
- ![TMM 2025](https://img.shields.io/badge/TMM-2025-2e8b57?style=flat-square) **DIP: Diffusion Learning of Inconsistency Pattern for General DeepFake Detection** · [📄 Paper](https://arxiv.org/pdf/2410.23663)
- ![ICCV 2025](https://img.shields.io/badge/ICCV-2025-1f6feb?style=flat-square) **DeepShield: Fortifying Deepfake Video Detection with Local and Global Forgery Analysis** · [📄 Paper](https://arxiv.org/abs/2510.25237) · [💻 Code](https://github.com/lijichang/DeepShield)
- ![TIFS 2025](https://img.shields.io/badge/TIFS-2025-2e8b57?style=flat-square) **Within 3DMM Space: Exploring Inherent 3D Artifact for Video Forgery Detection** · [📄 Paper](https://doi.org/10.1109/TIFS.2025.3592557)
- ![NeurIPS 2024](https://img.shields.io/badge/NeurIPS-2024-1f6feb?style=flat-square) **SpeechForensics: Audio-Visual Speech Representation Learning for Face Forgery Detection** · [📄 Paper](https://arxiv.org/pdf/2508.09913) · [💻 Code](https://github.com/Eleven4AI/SpeechForensics)
- ![ECCV 2024](https://img.shields.io/badge/ECCV-2024-1f6feb?style=flat-square) **Learning Natural Consistency Representation for Face Forgery Video Detection** · [📄 Paper](https://arxiv.org/abs/2407.10550v1)
- ![IJCV 2024](https://img.shields.io/badge/IJCV-2024-2e8b57?style=flat-square) **Learning Spatiotemporal Inconsistency via Thumbnail Layout for Face Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2403.10261)
- ![CVPR 2024](https://img.shields.io/badge/CVPR-2024-1f6feb?style=flat-square) **Exploiting Style Latent Flows for Generalizing Deepfake Video Detection** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2024/html/Choi_Exploiting_Style_Latent_Flows_for_Generalizing_Deepfake_Video_Detection_CVPR_2024_paper.html) · [💻 Code](https://github.com/jongwook-Choi/StyleFlow)
- ![APSIPA ASC 2024](https://img.shields.io/badge/APSIPA%20ASC-2024-7b61b8?style=flat-square) **Compressed Deepfake Video Detection Based on 3D Spatiotemporal Trajectories** · [📄 Paper](https://arxiv.org/abs/2404.18149)
- ![TIFS 2024](https://img.shields.io/badge/TIFS-2024-2e8b57?style=flat-square) **Where Deepfakes Gaze at? Spatial-Temporal Gaze Inconsistency Analysis for Video Face Forgery Detection** · [📄 Paper](https://doi.org/10.1109/tifs.2024.3381823) · [💻 Code](https://github.com/ziminMIAO/DFGaze)
- ![TIFS 2024](https://img.shields.io/badge/TIFS-2024-2e8b57?style=flat-square) **MINTIME: Multi-Identity Size-Invariant Video Deepfake Detection** · [📄 Paper](https://doi.org/10.1109/tifs.2024.3409054) · [💻 Code](https://github.com/davide-coccomini/MINTIME-Multi-Identity-size-iNvariant-TIMEsformer-for-Video-Deepfake-Detection)
- ![IJCV 2024](https://img.shields.io/badge/IJCV-2024-2e8b57?style=flat-square) **Mining Generalized Multi-timescale Inconsistency for Detecting Deepfake Videos** · [📄 Paper](https://doi.org/10.1007/s11263-024-02249-7)
- ![TIP 2024](https://img.shields.io/badge/TIP-2024-2e8b57?style=flat-square) **Generalizable Deepfake Detection With Phase-Based Motion Analysis** · [📄 Paper](https://doi.org/10.1109/TIP.2024.3441821)
- ![TCSVT 2024](https://img.shields.io/badge/TCSVT-2024-2e8b57?style=flat-square) **Temporal Diversified Self-Contrastive Learning for Generalized Face Forgery Detection** · [📄 Paper](https://doi.org/10.1109/tcsvt.2024.3436554)
- ![TCSVT 2024](https://img.shields.io/badge/TCSVT-2024-2e8b57?style=flat-square) **Distilling Multi-Level Semantic Cues Across Multi-Modalities for Face Forgery Detection** · [📄 Paper](https://doi.org/10.1109/tcsvt.2024.3524602) · [💻 Code](https://github.com/TianXie834/M2SD) `Audio-Visual`
- ![WACVW 2024](https://img.shields.io/badge/WACVW-2024-8a8f98?style=flat-square) **Deepfake Detection by Exploiting Surface Anomalies: The SurFake Approach** · [📄 Paper](https://openaccess.thecvf.com/content/WACV2024W/MAP-A/html/Ciamarra_Deepfake_Detection_by_Exploiting_Surface_Anomalies_The_SurFake_Approach_WACVW_2024_paper.html) `Physics`
- ![ICCV 2023](https://img.shields.io/badge/ICCV-2023-1f6feb?style=flat-square) **TALL: Thumbnail Layout for Deepfake Video Detection** · [📄 Paper](https://arxiv.org/abs/2307.07494) · [💻 Code](https://github.com/rainy-xu/TALL4Deepfake)
- ![CVPR 2023](https://img.shields.io/badge/CVPR-2023-1f6feb?style=flat-square) **AltFreezing for More General Video Face Forgery Detection** · [📄 Paper](https://arxiv.org/abs/2307.08317) · [💻 Code](https://github.com/ZhendongWang6/AltFreezing)
- ![TCSVT 2023](https://img.shields.io/badge/TCSVT-2023-2e8b57?style=flat-square) **MRE-Net: Multi-Rate Excitation Network for Deepfake Video Detection** · [📄 Paper](https://ieeexplore.ieee.org/document/10025759)
- ![AAAI 2023](https://img.shields.io/badge/AAAI-2023-1f6feb?style=flat-square) **Self-Supervised Learning for Multilevel Skeleton-Based Forgery Detection via Temporal-Causal Consistency of Actions** · [📄 Paper](https://ojs.aaai.org/index.php/AAAI/article/view/25163) `Human Motion`
- ![TIFS 2023](https://img.shields.io/badge/TIFS-2023-2e8b57?style=flat-square) **ISTVT: Interpretable Spatial-Temporal Video Transformer for Deepfake Detection** · [📄 Paper](https://doi.org/10.1109/tifs.2023.3239223) `Explainable`
- ![TIFS 2023](https://img.shields.io/badge/TIFS-2023-2e8b57?style=flat-square) **Masked Relation Learning for DeepFake Detection** · [📄 Paper](https://doi.org/10.1109/tifs.2023.3249566) · [💻 Code](https://github.com/zimyang/MaskRelation)
- ![TIFS 2023](https://img.shields.io/badge/TIFS-2023-2e8b57?style=flat-square) **Dynamic Difference Learning With Spatio-Temporal Correlation for Deepfake Video Detection** · [📄 Paper](https://doi.org/10.1109/tifs.2023.3290752)
- ![TMM 2023](https://img.shields.io/badge/TMM-2023-2e8b57?style=flat-square) **Augmented Multi-Scale Spatiotemporal Inconsistency Magnifier for Generalized DeepFake Detection** · [📄 Paper](https://doi.org/10.1109/tmm.2023.3237322)
- ![TMM 2023](https://img.shields.io/badge/TMM-2023-2e8b57?style=flat-square) **Unsupervised Learning-Based Framework for Deepfake Video Detection** · [📄 Paper](https://doi.org/10.1109/tmm.2022.3182509)
- ![TCSVT 2023](https://img.shields.io/badge/TCSVT-2023-2e8b57?style=flat-square) **Exploiting Complementary Dynamic Incoherence for DeepFake Video Detection** · [📄 Paper](https://doi.org/10.1109/tcsvt.2023.3238517)
- ![WACVW 2023](https://img.shields.io/badge/WACVW-2023-8a8f98?style=flat-square) **Face Forgery Detection Based on Facial Region Displacement Trajectory Series** · [📄 Paper](https://openaccess.thecvf.com/content/WACV2023W/MAP-A/html/Sun_Face_Forgery_Detection_Based_on_Facial_Region_Displacement_Trajectory_Series_WACVW_2023_paper.html)
- ![ACM MM Asia 2021](https://img.shields.io/badge/ACM%20MM%20Asia-2021-7b61b8?style=flat-square) **Latent pattern sensing: Deepfake video detection via predictive representation learning** · [📄 Paper](https://doi.org/10.1145/3469877.3490586)
- ![CVPR 2021](https://img.shields.io/badge/CVPR-2021-1f6feb?style=flat-square) **Lips don’t lie: A generalisable and robust approach to face forgery detection** · [📄 Paper](https://arxiv.org/abs/2012.07657) · [💻 Code](https://github.com/ahaliassos/LipForensics)
- ![ICCV 2021](https://img.shields.io/badge/ICCV-2021-1f6feb?style=flat-square) **Exploring Temporal Coherence for More General Video Face Forgery Detection** · [📄 Paper](https://arxiv.org/abs/2108.06693) · [💻 Code](https://github.com/yinglinzheng/FTCN)
- ![ACM MM 2020](https://img.shields.io/badge/ACM%20MM-2020-1f6feb?style=flat-square) **DeepRhythm: Exposing DeepFakes with Attentional Visual Heartbeat Rhythms** · [📄 Paper](https://arxiv.org/abs/2006.07634)
- ![WIFS 2018](https://img.shields.io/badge/WIFS-2018-7b61b8?style=flat-square) **In Ictu Oculi: Exposing AI Created Fake Videos by Detecting Eye Blinking** · [📄 Paper](https://ieeexplore.ieee.org/document/8630787/) · [💻 Code](https://github.com/yuezunli/WIFS2018_In_Ictu_Oculi)

### Identity and Facial Semantic Consistency

- ![AAAI 2026](https://img.shields.io/badge/AAAI-2026-1f6feb?style=flat-square) 🔥 **Identity-Aware Vision-Language Model for Explainable Face Forgery Detection** · [📄 Paper](https://arxiv.org/abs/2504.09439) `Explainable`
- ![WACVW 2026](https://img.shields.io/badge/WACVW-2026-8a8f98?style=flat-square) 🔥 **Detecting Deepfake Talking Heads from Facial Biometric Anomalies** · [📄 Paper](https://openaccess.thecvf.com/content/WACV2026W/SAFE-2026/html/Norman_Detecting_Deepfake_Talking_Heads_from_Facial_Biometric_Anomalies_WACVW_2026_paper.html)
- ![ICASSP 2026](https://img.shields.io/badge/ICASSP-2026-7b61b8?style=flat-square) 🔥 **LAKAN: Landmark-Assisted Adaptive Kolmogorov-Arnold Network for Face Forgery Detection** · [📄 Paper](https://arxiv.org/abs/2510.00634)
- ![TIFS 2026](https://img.shields.io/badge/TIFS-2026-2e8b57?style=flat-square) 🔥 **DFREC: DeepFake Identity Recovery Based on Identity-Aware Masked Autoencoder** · [📄 Paper](https://doi.org/10.1109/TIFS.2026.3683283)
- ![WACVW 2025](https://img.shields.io/badge/WACVW-2025-8a8f98?style=flat-square) **DiffFake: Exposing Deepfakes using Differential Anomaly Detection** · [📄 Paper](https://arxiv.org/pdf/2502.16247) · [💻 Code](https://github.com/sotossta/DiffFake)
- ![ICCV 2025](https://img.shields.io/badge/ICCV-2025-1f6feb?style=flat-square) **Seeing Through Deepfakes: A Human-Inspired Framework for Multi-Face Detection** · [📄 Paper](https://arxiv.org/pdf/2507.14807)
- ![CVPRW 2025](https://img.shields.io/badge/CVPRW-2025-8a8f98?style=flat-square) **Detecting Localized Deepfake Manipulations Using Action Unit-Guided Video Representations** · [📄 Paper](https://arxiv.org/pdf/2503.22121) · [💻 Code](https://github.com/Tharun-Anand/Localised-Deepfake-Detection)
- ![arXiv 2025](https://img.shields.io/badge/arXiv-2025-b31b1b?style=flat-square) **SELFI: Selective Fusion of Identity for Generalizable Deepfake Detection** · [📄 Paper](https://arxiv.org/pdf/2506.17592) · [💻 Code](https://github.com/dudgjs0915/SELFI-Selective-Fusion-of-Identity-for-Generalizable-Deepfake-Detection)
- ![NeurIPS 2025](https://img.shields.io/badge/NeurIPS-2025-1f6feb?style=flat-square) **Guard Me If You Know Me: Protecting Specific Face-Identity from Deepfakes** · [📄 Paper](https://arxiv.org/pdf/2505.19582) · [💻 Code](https://github.com/KQL11/VIPGuard)
- ![NeurIPS 2025](https://img.shields.io/badge/NeurIPS-2025-1f6feb?style=flat-square) **Unmasking Puppeteers: Leveraging Biometric Leakage to Expose Impersonation in AI-Based Videoconferencing** · [📄 Paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/a34308d616e3193199cfc7e82801a19f-Abstract-Conference.html)
- ![TPAMI 2025](https://img.shields.io/badge/TPAMI-2025-2e8b57?style=flat-square) **FaceTracer: Unveiling Source Identities From Swapped Face Images and Videos for Fraud Prevention** · [📄 Paper](https://doi.org/10.1109/tpami.2025.3601141) · [💻 Code](https://github.com/zzy224/FaceTracer)
- ![TMM 2025](https://img.shields.io/badge/TMM-2025-2e8b57?style=flat-square) **DeepFake Detection With Multi-View Fusion and Graph Convolutional Network** · [📄 Paper](https://doi.org/10.1109/tmm.2025.3618565)
- ![TMM 2025](https://img.shields.io/badge/TMM-2025-2e8b57?style=flat-square) **Critical Contour Prior-Guided Graph Learning With Pose Calibration for Identity-Aware Deepfake Detection** · [📄 Paper](https://doi.org/10.1109/tmm.2025.3613159)
- ![TCSVT 2025](https://img.shields.io/badge/TCSVT-2025-2e8b57?style=flat-square) **Deepfake Detection Leveraging Self-Blended Artifacts Guided by Facial Embedding Discrepancy** · [📄 Paper](https://doi.org/10.1109/tcsvt.2025.3585724)
- ![WACVW 2025](https://img.shields.io/badge/WACVW-2025-8a8f98?style=flat-square) **GrDT: Towards Robust Deepfake Detection using Geometric Representation Distribution and Texture** · [📄 Paper](https://openaccess.thecvf.com/content/WACV2025W/AI4MFDD/html/Xie_GrDT_Towards_Robust_Deepfake_Detection_using_Geometric_Representation_Distribution_and_WACVW_2025_paper.html) · [💻 Code](https://github.com/SIPLab24/GrDT)
- ![TCSS 2025](https://img.shields.io/badge/TCSS-2025-2e8b57?style=flat-square) **Generalized Deepfake Detection Using Identity, Behavioral, and Geometric Signatures** · [📄 Paper](https://arxiv.org/pdf/2412.05487)
- ![NeurIPS 2024](https://img.shields.io/badge/NeurIPS-2024-1f6feb?style=flat-square) **DiffusionFake: Enhancing Generalization in Deepfake Detection via Guided Stable Diffusion** · [📄 Paper](https://arxiv.org/abs/2410.04372) · [💻 Code](https://github.com/skJack/DiffusionFake)
- ![ACM MM 2024](https://img.shields.io/badge/ACM%20MM-2024-1f6feb?style=flat-square) **Identity-Driven Multimedia Forgery Detection via Reference Assistance** · [📄 Paper](https://arxiv.org/abs/2401.11764) `Audio-Visual`
- ![TIFS 2024](https://img.shields.io/badge/TIFS-2024-2e8b57?style=flat-square) **Exploiting Facial Relationships and Feature Aggregation for Multi-Face Forgery Detection** · [📄 Paper](https://doi.org/10.1109/tifs.2024.3461469)
- ![TMM 2024](https://img.shields.io/badge/TMM-2024-2e8b57?style=flat-square) **IEIRNet: Inconsistency Exploiting Based Identity Rectification for Face Forgery Detection** · [📄 Paper](https://doi.org/10.1109/tmm.2024.3453066)
- ![TCSVT 2024](https://img.shields.io/badge/TCSVT-2024-2e8b57?style=flat-square) **COMICS: End-to-End Bi-Grained Contrastive Learning for Multi-Face Forgery Detection** · [📄 Paper](https://doi.org/10.1109/tcsvt.2024.3405563)
- ![WACV 2023](https://img.shields.io/badge/WACV-2023-7b61b8?style=flat-square) **TI2Net: Temporal Identity Inconsistency Network for Deepfake Detection** · [📄 Paper](https://openaccess.thecvf.com/content/WACV2023/papers/Liu_TI2Net_Temporal_Identity_Inconsistency_Network_for_Deepfake_Detection_WACV_2023_paper.pdf)
- ![CVPR 2023](https://img.shields.io/badge/CVPR-2023-1f6feb?style=flat-square) **AUNet: Learning Relations Between Action Units for Face Forgery Detection** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Bai_AUNet_Learning_Relations_Between_Action_Units_for_Face_Forgery_Detection_CVPR_2023_paper.pdf)
- ![CVPR 2023](https://img.shields.io/badge/CVPR-2023-1f6feb?style=flat-square) **Implicit Identity Leakage: The Stumbling Block to Improving Deepfake Detection Generalization** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Dong_Implicit_Identity_Leakage_The_Stumbling_Block_to_Improving_Deepfake_Detection_CVPR_2023_paper.pdf) · [💻 Code](https://github.com/megvii-research/CADDM)
- ![CVPR 2023](https://img.shields.io/badge/CVPR-2023-1f6feb?style=flat-square) **Implicit Identity Driven Deepfake Face Swapping Detection** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Huang_Implicit_Identity_Driven_Deepfake_Face_Swapping_Detection_CVPR_2023_paper.pdf)
- ![AAAI 2023](https://img.shields.io/badge/AAAI-2023-1f6feb?style=flat-square) **Deepfake Video Detection via Facial Action Dependencies Estimation** · [📄 Paper](https://ojs.aaai.org/index.php/AAAI/article/view/25658)
- ![ACM MM 2023](https://img.shields.io/badge/ACM%20MM-2023-1f6feb?style=flat-square) **RAIRNet: Region-Aware Identity Rectification for Face Forgery Detection** · [📄 Paper](https://doi.org/10.1145/3581783.3612321)
- ![TIFS 2023](https://img.shields.io/badge/TIFS-2023-2e8b57?style=flat-square) **Forensic Symmetry for DeepFakes** · [📄 Paper](https://doi.org/10.1109/tifs.2023.3235579)
- ![TPAMI 2023](https://img.shields.io/badge/TPAMI-2023-2e8b57?style=flat-square) **Face Forgery Detection by 3D Decomposition and Composition Search** · [📄 Paper](https://doi.org/10.1109/tpami.2022.3233586)
- ![WACV 2023](https://img.shields.io/badge/WACV-2023-7b61b8?style=flat-square) **Watch Those Words: Video Falsification Detection Using Word-Conditioned Facial Motion** · [📄 Paper](https://openaccess.thecvf.com/content/WACV2023/html/Agarwal_Watch_Those_Words_Video_Falsification_Detection_Using_Word-Conditioned_Facial_Motion_WACV_2023_paper.html) `Audio-Visual` `Explainable`
- ![CVPR 2022](https://img.shields.io/badge/CVPR-2022-1f6feb?style=flat-square) **Protecting Celebrities from DeepFake with Identity Consistency Transformer** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2022/papers/Dong_Protecting_Celebrities_From_DeepFake_With_Identity_Consistency__CVPR_2022_paper.pdf) · [💻 Code](https://github.com/LightDXY/ICT_DeepFake)
- ![TPAMI 2021](https://img.shields.io/badge/TPAMI-2021-2e8b57?style=flat-square) **DeepFake Detection Based on Discrepancies Between Faces and Their Context** · [📄 Paper](https://ieeexplore.ieee.org/document/9468380)
- ![ICCV 2021](https://img.shields.io/badge/ICCV-2021-1f6feb?style=flat-square) **ID-Reveal: Identity-aware DeepFake Video Detection** · [📄 Paper](https://openaccess.thecvf.com/content/ICCV2021/papers/Cozzolino_ID-Reveal_Identity-Aware_DeepFake_Video_Detection_ICCV_2021_paper.pdf) · [💻 Code](https://github.com/grip-unina/id-reveal)

### Synthetic Training Data and Forgery Augmentation

- ![CVPR 2026](https://img.shields.io/badge/CVPR-2026-1f6feb?style=flat-square) 🔥 **Agent4FaceForgery: Multi-Agent LLM Framework for Realistic Face Forgery Detection** · [📄 Paper](https://arxiv.org/pdf/2509.12546)
- ![AAAI 2026](https://img.shields.io/badge/AAAI-2026-1f6feb?style=flat-square) 🔥 **Improving Deepfake Detection with Reinforcement Learning-Based Adaptive Data Augmentation** · [📄 Paper](https://arxiv.org/abs/2511.07051)
- ![TIFS 2026](https://img.shields.io/badge/TIFS-2026-2e8b57?style=flat-square) 🔥 **MAP-Mamba: Multi-Artifacts Perception Mamba for Generalizable Face Forgery Detection** · [📄 Paper](https://doi.org/10.1109/TIFS.2026.3651948)
- ![TPAMI 2026](https://img.shields.io/badge/TPAMI-2026-2e8b57?style=flat-square) 🔥 **Suppressing Gradient Conflict for Generalizable Deepfake Detection** · [📄 Paper](https://doi.org/10.1109/tpami.2026.3687009)
- ![TCSVT 2026](https://img.shields.io/badge/TCSVT-2026-2e8b57?style=flat-square) 🔥 **Adaptive Learning With Augmentation Robustness Validation: Toward Generalizable Face Forgery Detection** · [📄 Paper](https://doi.org/10.1109/tcsvt.2026.3678982)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **TwinD: Generalizing Deepfake Detection from Blending to Entire Face Synthesis** · [📄 Paper](https://arxiv.org/abs/2611.25935) · [💻 Code](https://github.com/yermandy/TwinD) · [🤗 Dataset](https://huggingface.co/datasets/yermandy/TwinD)
- ![CVPR 2025](https://img.shields.io/badge/CVPR-2025-1f6feb?style=flat-square) **Generalizing Deepfake Video Detection with Plug-and-Play: Video-Level Blending and Spatiotemporal Adapter Tuning** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Yan_Generalizing_Deepfake_Video_Detection_with_Plug-and-Play_Video-Level_Blending_and_Spatiotemporal_CVPR_2025_paper.pdf)
- ![ICCVW 2025](https://img.shields.io/badge/ICCVW-2025-8a8f98?style=flat-square) **Practical Manipulation Model for Robust Deepfake Detection** · [📄 Paper](https://www.arxiv.org/abs/2506.05119) · [💻 Code](https://github.com/BenediktHopf/PMM)
- ![Image and Vision Computing 2025](https://img.shields.io/badge/Image%20and%20Vision%20Computing-2025-2e8b57?style=flat-square) **FSBI: Deepfake Detection with Frequency Enhanced Self-Blended Images** · [📄 Paper](https://arxiv.org/html/2406.08625v1) · [💻 Code](https://github.com/gufranSabri/FSBI)
- ![TIP 2025](https://img.shields.io/badge/TIP-2025-2e8b57?style=flat-square) **Faces Blind Your Eyes: Unveiling the Content-Irrelevant Synthetic Artifacts for Deepfake Detection** · [📄 Paper](https://doi.org/10.1109/TIP.2025.3592576)
- ![arXiv 2024](https://img.shields.io/badge/arXiv-2024-b31b1b?style=flat-square) **A Quality-Centric Framework for Generic Deepfake Detection** · [📄 Paper](https://arxiv.org/pdf/2411.05335)
- ![ECCV 2024](https://img.shields.io/badge/ECCV-2024-1f6feb?style=flat-square) **Fake It till You Make It: Curricular Dynamic Forgery Augmentations towards General Deepfake Detection** · [📄 Paper](https://arxiv.org/pdf/2409.14444)
- ![NeurIPS 2024](https://img.shields.io/badge/NeurIPS-2024-1f6feb?style=flat-square) **Can We Leave Deepfake Data Behind in Training Deepfake Detector?** · [📄 Paper](https://arxiv.org/pdf/2408.17052) · [💻 Code](https://github.com/beautyremain/ProDet)
- ![NeurIPS 2024](https://img.shields.io/badge/NeurIPS-2024-1f6feb?style=flat-square) **FreqBlender: Enhancing DeepFake Detection by Blending Frequency Knowledge** · [📄 Paper](https://arxiv.org/abs/2404.13872)
- ![CVPR 2024](https://img.shields.io/badge/CVPR-2024-1f6feb?style=flat-square) **Transcending Forgery Specificity with Latent Space Augmentation for Generalizable Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2311.11278)
- ![ECCV 2024](https://img.shields.io/badge/ECCV-2024-1f6feb?style=flat-square) **Real Appearance Modeling for More General Deepfake Detection** · [📄 Paper](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/6913_ECCV_2024_paper.php)
- ![TIFS 2024](https://img.shields.io/badge/TIFS-2024-2e8b57?style=flat-square) **Exploring Bi-Level Inconsistency via Blended Images for Generalizable Face Forgery Detection** · [📄 Paper](https://doi.org/10.1109/tifs.2024.3417266)
- ![IJCV 2024](https://img.shields.io/badge/IJCV-2024-2e8b57?style=flat-square) **FD-GAN: Generalizable and Robust Forgery Detection via Generative Adversarial Networks** · [📄 Paper](https://doi.org/10.1007/s11263-024-02136-1)
- ![ICCV 2023](https://img.shields.io/badge/ICCV-2023-1f6feb?style=flat-square) **SeeABLE: Soft Discrepancies and Bounded Contrastive Learning for Exposing Deepfakes** · [📄 Paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Larue_SeeABLE_Soft_Discrepancies_and_Bounded_Contrastive_Learning_for_Exposing_Deepfakes_ICCV_2023_paper.pdf) · [💻 Code](https://github.com/anonymous-author-sub/seeable)
- ![ACM MM 2023](https://img.shields.io/badge/ACM%20MM-2023-1f6feb?style=flat-square) **Spatio-Temporal Catcher: A Self-Supervised Transformer for Deepfake Video Detection** · [📄 Paper](https://doi.org/10.1145/3581783.3613842)
- ![TMM 2023](https://img.shields.io/badge/TMM-2023-2e8b57?style=flat-square) **Narrowing Domain Gaps With Bridging Samples for Generalized Face Forgery Detection** · [📄 Paper](https://doi.org/10.1109/tmm.2023.3310341)
- ![PR 2023](https://img.shields.io/badge/PR-2023-2e8b57?style=flat-square) **Few-shot forgery detection via Guided Adversarial Interpolation** · [📄 Paper](https://doi.org/10.1016/j.patcog.2023.109863)
- ![TCSVT 2023](https://img.shields.io/badge/TCSVT-2023-2e8b57?style=flat-square) **Learning Features of Intra-Consistency and Inter-Diversity: Keys Toward Generalizable Deepfake Detection** · [📄 Paper](https://doi.org/10.1109/TCSVT.2022.3209336)
- ![CVPR 2022](https://img.shields.io/badge/CVPR-2022-1f6feb?style=flat-square) **Detecting Deepfakes with Self-Blended Images** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2022/papers/Shiohara_Detecting_Deepfakes_With_Self-Blended_Images_CVPR_2022_paper.pdf) · [💻 Code](https://github.com/mapooon/SelfBlendedImages)
- ![CVPR 2022](https://img.shields.io/badge/CVPR-2022-1f6feb?style=flat-square) **Self-supervised Learning of Adversarial Example: Towards Good Generalizations for Deepfake Detection** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2022/papers/Chen_Self-Supervised_Learning_of_Adversarial_Example_Towards_Good_Generalizations_for_Deepfake_CVPR_2022_paper.pdf) · [💻 Code](https://github.com/liangchen527/SLADD)
- ![CVPR 2021](https://img.shields.io/badge/CVPR-2021-1f6feb?style=flat-square) **Representative Forgery Mining for Fake Face Detection** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2021/papers/Wang_Representative_Forgery_Mining_for_Fake_Face_Detection_CVPR_2021_paper.pdf) · [💻 Code](https://github.com/crywang/RFM)
- ![ICCV 2021](https://img.shields.io/badge/ICCV-2021-1f6feb?style=flat-square) **Learning Self-Consistency for Deepfake Detection** · [📄 Paper](https://openaccess.thecvf.com/content/ICCV2021/papers/Zhao_Learning_Self-Consistency_for_Deepfake_Detection_ICCV_2021_paper.pdf)
- ![CVPR 2020](https://img.shields.io/badge/CVPR-2020-1f6feb?style=flat-square) **Face X-ray for More General Face Forgery Detection** · [📄 Paper](https://arxiv.org/abs/1912.13458)

### Fully Synthetic Human-centric Video

- ![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-1f6feb?style=flat-square) 🔥 **SynthForensics: Benchmarking and Evaluating People-Centric Synthetic Video Deepfakes** · [📄 Paper](https://arxiv.org/abs/2602.04939)
- ![CVPR 2025](https://img.shields.io/badge/CVPR-2025-1f6feb?style=flat-square) **Towards a Universal Synthetic Video Detector: From Face or Background Manipulations to Fully AI-Generated Content** · [📄 Paper](https://arxiv.org/pdf/2412.12278)
- ![ICCV 2025](https://img.shields.io/badge/ICCV-2025-1f6feb?style=flat-square) **HumanSAM: Classifying Human-centric Forgery Videos in Human Spatial, Appearance, and Motion Anomaly** · [📄 Paper](https://openaccess.thecvf.com/content/ICCV2025/html/Liu_HumanSAM_Classifying_Human-centric_Forgery_Videos_in_Human_Spatial_Appearance_and_ICCV_2025_paper.html) · [💻 Code](https://github.com/dejian-lc/humansam) `Human Motion`

> 🌱 This section is new and still sparse. Suggestions are welcome.

<p align="right"><a href="#readme-top">⬆ back to top</a></p>

---

## 🧭 Generalization Strategies

### Foundation Model Adaptation

- ![WACV 2027](https://img.shields.io/badge/WACV-2027-7b61b8?style=flat-square) 🔥 **MoSTE: Mixture of Spatio-Temporal Experts for Deepfake Detection in Videos** · [📄 Paper](https://arxiv.org/abs/2611.12443)
- ![BMVC 2027](https://img.shields.io/badge/BMVC-2027-7b61b8?style=flat-square) 🔥 **Paired Geometric Supervision for Generalizable Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2611.14851)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **DBCF: Dual-Branch Complementary Fusion of Foundation Models for Generalized Deepfake Detection** · [📄 Paper](https://arxiv.org/pdf/2609.34720)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **Harnessing CLIP and DINO: An Uncertainty-Aware Cascaded Fusion Network for Generalizable Deepfake Image Detection** · [📄 Paper](https://arxiv.org/pdf/2609.07670)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **GLID: Gated Local Intrinsic Dimension Repairs the Blind Spots of Face-Forgery Detectors** · [📄 Paper](https://arxiv.org/pdf/2607.18770)
- ![WACV 2026](https://img.shields.io/badge/WACV-2026-7b61b8?style=flat-square) 🔥 **Deepfake Detection that Generalizes Across Benchmarks** · [📄 Paper](https://arxiv.org/abs/2508.06248) · [💻 Code](https://github.com/yermandy/GenD)
- ![CVPR 2026](https://img.shields.io/badge/CVPR-2026-1f6feb?style=flat-square) 🔥 **Unleashing Vision-Language Semantics for Deepfake Video Detection** · [📄 Paper](https://arxiv.org/pdf/2603.24454) · [💻 Code](https://github.com/mala-lab/VLAForge)
- ![AAAI 2026](https://img.shields.io/badge/AAAI-2026-1f6feb?style=flat-square) 🔥 **Fine-Grained DINO Tuning with Dual Supervision for Face Forgery Detection** · [📄 Paper](https://arxiv.org/pdf/2511.12107)
- ![CVPR 2026](https://img.shields.io/badge/CVPR-2026-1f6feb?style=flat-square) 🔥 **Beyond [CLS] Token: Query-Driven Token-Level Forgery Purification for Generalizable Deepfake Detection** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_Beyond_CLS_Token_Query-Driven_Token-Level_Forgery_Purification_for_Generalizable_Deepfake_CVPR_2026_paper.html)
- ![AAAI 2026](https://img.shields.io/badge/AAAI-2026-1f6feb?style=flat-square) 🔥 **ResProto-FD: Visual-Language Residual Prototype Sets for Generalized Face Forgery Detection** · [📄 Paper](https://ojs.aaai.org/index.php/AAAI/article/view/37473)
- ![ECCV 2026](https://img.shields.io/badge/ECCV-2026-1f6feb?style=flat-square) 🔥 **Break Visual-Linguistic Asymmetry: Unleashing VLM's Cross-Modal Potential for General Face Forgery Detection** · [📄 Paper](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/7845.pdf)
- ![CVPR 2026](https://img.shields.io/badge/CVPR-2026-1f6feb?style=flat-square) 🔥 **DFD-HR: Generalizable Deepfake Detection via Hierarchical Routing Learning** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2026/html/Sun_DFD-HR_Generalizable_Deepfake_Detection_via_Hierarchical_Routing_Learning_CVPR_2026_paper.html)
- ![ICLR 2026](https://img.shields.io/badge/ICLR-2026-1f6feb?style=flat-square) 🔥 **A Rich Knowledge Space for Scalable Deepfake Detection** · [📄 Paper](https://openreview.net/forum?id=hNd5L7WnjC)
- ![AAAI 2026](https://img.shields.io/badge/AAAI-2026-1f6feb?style=flat-square) 🔥 **SAFE: Semantic- and Frequency-Enhanced Curriculum for Cross-Domain Deepfake Detection** · [📄 Paper](https://ojs.aaai.org/index.php/AAAI/article/view/38179) · [💻 Code](https://github.com/kingkongs7/SAFE)
- ![ICML 2026](https://img.shields.io/badge/ICML-2026-1f6feb?style=flat-square) 🔥 **BPL: Generalizable Deepfake Detection via Bias-only Pair-aware Learning** · [📄 Paper](https://proceedings.mlr.press/v306/xu26s.html)
- ![TMM 2026](https://img.shields.io/badge/TMM-2026-2e8b57?style=flat-square) 🔥 **Patch-Discontinuity Mining for Generalized Deepfake Detection** · [📄 Paper](https://arxiv.org/pdf/2512.22027)
- ![TIFS 2026](https://img.shields.io/badge/TIFS-2026-2e8b57?style=flat-square) 🔥 **Component-Specific Prompt Tuning for Deepfake Detection** · [📄 Paper](https://doi.org/10.1109/TIFS.2026.3678021) `Explainable`
- ![TPAMI 2026](https://img.shields.io/badge/TPAMI-2026-2e8b57?style=flat-square) 🔥 **Forensics Adapter: Unleashing CLIP for Generalizable Face Forgery Detection** · [📄 Paper](https://doi.org/10.1109/tpami.2026.3706492) · [💻 Code](https://github.com/OUC-VAS/ForensicsAdapter)
- ![IJCV 2026](https://img.shields.io/badge/IJCV-2026-2e8b57?style=flat-square) 🔥 **UniAttack: Unified Physical-Digital Face Attack Detection** · [📄 Paper](https://doi.org/10.1007/s11263-025-02673-3)
- ![PR 2026](https://img.shields.io/badge/PR-2026-2e8b57?style=flat-square) 🔥 **Refining forgery-aware prompts for deepfake detection with pattern blended samples** · [📄 Paper](https://doi.org/10.1016/j.patcog.2026.113659) · [💻 Code](https://github.com/von-exia/FAPL)
- ![PR 2026](https://img.shields.io/badge/PR-2026-2e8b57?style=flat-square) 🔥 **Improving face forgery detection via hierarchical mixture of experts and fine-grained visual-text alignment** · [📄 Paper](https://doi.org/10.1016/j.patcog.2026.113939)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **Venus-DefakerOne2: A Vision-Forensics Foundation Model with Broader Coverage** · [📄 Paper](https://arxiv.org/abs/2610.37918) · [💻 Code](https://github.com/inclusionAI/DefakerOne2) `General AIGI`
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **PairCLIP-SWA: Similarity-Guided Balancing and Stochastic Weight Averaging for Generalized Deepfake Image Detection with OpenCLIP** · [📄 Paper](https://arxiv.org/abs/2610.37874)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **Spatiotemporal Message Flow Adapter for Generalizable Face Forgery Detection** · [📄 Paper](https://arxiv.org/abs/2611.35885)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **Two Views, One Truth: Dual Visual Representation for Video Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2612.19530)
- ![ICDF2C 2025](https://img.shields.io/badge/ICDF2C-2025-7b61b8?style=flat-square) **Deepfake Forensics Adapter: A Dual-Stream Network for Generalizable Deepfake Detection** · [📄 Paper](https://arxiv.org/pdf/2603.01450) · [💻 Code](https://github.com/Liao330/DFA)
- ![arXiv 2025](https://img.shields.io/badge/arXiv-2025-b31b1b?style=flat-square) **Revisiting Simple Baselines for In-The-Wild Deepfake Detection** · [📄 Paper](https://arxiv.org/pdf/2509.04150) · [💻 Code](https://github.com/Deepfake-Detection-KKO/deepfake-detection)
- ![CVPR 2025](https://img.shields.io/badge/CVPR-2025-1f6feb?style=flat-square) **Towards More General Video-based Deepfake Detection through Facial Component Guided Adaptation for Foundation Model** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Han_Towards_More_General_Video-based_Deepfake_Detection_through_Facial_Component_Guided_CVPR_2025_paper.pdf) · [💻 Code](https://github.com/aiiu-lab/DFD-FCG)
- ![arXiv 2025](https://img.shields.io/badge/arXiv-2025-b31b1b?style=flat-square) **Unlocking the Hidden Potential of CLIP in Generalizable Deepfake Detection** · [📄 Paper](https://arxiv.org/pdf/2503.19683) · [💻 Code](https://github.com/yermandy/deepfake-detection)
- ![arXiv 2025](https://img.shields.io/badge/arXiv-2025-b31b1b?style=flat-square) **Deepfake Detection via Knowledge Injection** · [📄 Paper](https://arxiv.org/pdf/2503.02503)
- ![AAAI 2025](https://img.shields.io/badge/AAAI-2025-1f6feb?style=flat-square) **Standing on the Shoulders of Giants: Reprogramming Visual-Language Model for General Deepfake Detection** · [📄 Paper](https://arxiv.org/pdf/2409.02664)
- ![CVPR 2025](https://img.shields.io/badge/CVPR-2025-1f6feb?style=flat-square) **Forensics Adapter: Adapting CLIP for Generalizable Face Forgery Detection** · [📄 Paper](https://arxiv.org/abs/2411.19715) · [💻 Code](https://github.com/OUC-VAS/ForensicsAdapter)
- ![IJCV 2025](https://img.shields.io/badge/IJCV-2025-2e8b57?style=flat-square) **DeepFake-Adapter: Dual-Level Adapter for DeepFake Detection** · [📄 Paper](https://arxiv.org/abs/2306.00863) · [💻 Code](https://github.com/rshaojimmy/DeepFake-Adapter)
- ![TDSC 2025](https://img.shields.io/badge/TDSC-2025-2e8b57?style=flat-square) **MoE-FFD: Mixture of Experts for Generalized and Parameter-Efficient Face Forgery Detection** · [📄 Paper](https://arxiv.org/abs/2404.08452) · [💻 Code](https://github.com/LoveSiameseCat/MoE-FFD)
- ![CVPR 2025](https://img.shields.io/badge/CVPR-2025-1f6feb?style=flat-square) **Towards General Visual-Linguistic Face Forgery Detection** · [📄 Paper](https://arxiv.org/pdf/2502.20698) · [💻 Code](https://github.com/skJack/VLFFD)
- ![arXiv 2025](https://img.shields.io/badge/arXiv-2025-b31b1b?style=flat-square) **Knowledge-Guided Prompt Learning for Deepfake Facial Image Detection** · [📄 Paper](https://arxiv.org/pdf/2501.00700)
- ![ICML 2025](https://img.shields.io/badge/ICML-2025-1f6feb?style=flat-square) **Orthogonal Subspace Decomposition for Generalizable AI-Generated Image Detection** · [📄 Paper](https://arxiv.org/abs/2411.15633) · [💻 Code](https://github.com/YZY-stack/Effort-AIGI-Detection)
- ![TIFS 2025](https://img.shields.io/badge/TIFS-2025-2e8b57?style=flat-square) **MFCLIP: Multi-modal Fine-grained CLIP for Generalizable Diffusion Face Forgery Detection** · [📄 Paper](https://www.arxiv.org/abs/2409.09724) · [💻 Code](https://github.com/Jenine-321/MFCLIP)
- ![ACM MM 2025](https://img.shields.io/badge/ACM%20MM-2025-1f6feb?style=flat-square) **GM-DF: Generalized Multi-Scenario Deepfake Detection** · [📄 Paper](https://arxiv.org/pdf/2406.20078)
- ![ACM MM 2025](https://img.shields.io/badge/ACM%20MM-2025-1f6feb?style=flat-square) **HAMLET-FFD: Hierarchical Adaptive Multi-modal Learning Embeddings Transformation for Face Forgery Detection** · [📄 Paper](https://doi.org/10.1145/3746027.3755137)
- ![TIFS 2025](https://img.shields.io/badge/TIFS-2025-2e8b57?style=flat-square) **FA3-CLIP: Frequency-Aware Cues Fusion and Attack-Agnostic Prompt Learning for Unified Face Attack Detection** · [📄 Paper](https://doi.org/10.1109/TIFS.2025.3593167)
- ![TIFS 2025](https://img.shields.io/badge/TIFS-2025-2e8b57?style=flat-square) **Gradient-Aware Adaptive Meta-Prompt Learner for Generalizable Face Forgery Detection** · [📄 Paper](https://doi.org/10.1109/TIFS.2025.3622981)
- ![TIP 2025](https://img.shields.io/badge/TIP-2025-2e8b57?style=flat-square) **Face Forgery Detection With CLIP-Enhanced Multi-Encoder Distillation** · [📄 Paper](https://doi.org/10.1109/TIP.2025.3644125)
- ![TCSVT 2024](https://img.shields.io/badge/TCSVT-2024-2e8b57?style=flat-square) **Forgery-aware Adaptive Learning with Vision Transformer for Generalized Face Forgery Detection** · [📄 Paper](https://ieeexplore.ieee.org/abstract/document/10813581) · [💻 Code](https://github.com/LoveSiameseCat/FAViT)
- ![arXiv 2024](https://img.shields.io/badge/arXiv-2024-b31b1b?style=flat-square) **Understanding and Improving Training-Free AI-Generated Image Detections with Vision Foundation Models** · [📄 Paper](https://arxiv.org/pdf/2411.19117)
- ![IJCB 2024](https://img.shields.io/badge/IJCB-2024-7b61b8?style=flat-square) **Exploring Self-Supervised Vision Transformers for Deepfake Detection: A Comparative Analysis** · [📄 Paper](https://arxiv.org/abs/2405.00355)
- ![MIPR 2023](https://img.shields.io/badge/MIPR-2023-7b61b8?style=flat-square) **Enhancing General Face Forgery Detection via Vision Transformer with Low-Rank Adaptation** · [📄 Paper](https://ieeexplore.ieee.org/document/10254409)

### Disentanglement, Debiasing and Representation Learning

- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **EviStress: Evidence Stress Learning for Generalizable Face Forgery Detection with Textual Explanations** · [📄 Paper](https://arxiv.org/abs/2610.16879) `Explainable`
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **Learning Unified Video and Image Representation for Video Face Forgery Detection** · [📄 Paper](https://arxiv.org/pdf/2608.13064) · [💻 Code](https://github.com/haotianll/UVIF)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **Uncertainty-Aware Deepfake Detection via Multi-View Structural Learning** · [📄 Paper](https://arxiv.org/pdf/2607.28769)
- ![TPAMI 2026](https://img.shields.io/badge/TPAMI-2026-2e8b57?style=flat-square) 🔥 **Revisiting Face Forgery Detection: From Facial Representation to Forgery Detection** · [📄 Paper](https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=11435922) · [💻 Code](https://github.com/zhenglab/FFDBackbone)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **From Spurious to Causal: Low-rank Orthogonal Subspace Intervention for Generalizable Face Forgery Detection** · [📄 Paper](https://arxiv.org/pdf/2601.11915)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **Fusion-SSAT: Unleashing the Potential of Self-supervised Auxiliary Task by Feature Fusion for Generalized Deepfake Detection** · [📄 Paper](https://arxiv.org/pdf/2601.00789)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **Environment-Invariant Subspace Learning for Generalizable Deepfake Detection** · [📄 Paper](https://arxiv.org/pdf/2608.17700)
- ![CVPR 2026](https://img.shields.io/badge/CVPR-2026-1f6feb?style=flat-square) 🔥 **Tutor-Student Reinforcement Learning: A Dynamic Curriculum for Robust Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2603.24139) · [💻 Code](https://github.com/wannac1/TSRL)
- ![ICML 2026](https://img.shields.io/badge/ICML-2026-1f6feb?style=flat-square) 🔥 **Divide and Conquer: Reliable Multi-View Evidential Learning for Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2606.01885) · [💻 Code](https://github.com/kxl0825/DiCoME)
- ![ICML 2026](https://img.shields.io/badge/ICML-2026-1f6feb?style=flat-square) 🔥 **Breaking Manifold Continuity: Vector Quantized Modeling for Real-Centric Deepfake Detection** · [📄 Paper](https://proceedings.mlr.press/v306/wang26it.html)
- ![TIFS 2026](https://img.shields.io/badge/TIFS-2026-2e8b57?style=flat-square) 🔥 **Dual-Granularity Contrastive Learning for DeepFake Detection** · [📄 Paper](https://doi.org/10.1109/TIFS.2026.3653569)
- ![TCSVT 2026](https://img.shields.io/badge/TCSVT-2026-2e8b57?style=flat-square) 🔥 **Adaptive Consensus Multi-Teacher Distillation for Generalizable Face Forgery Detection** · [📄 Paper](https://doi.org/10.1109/tcsvt.2026.3668432)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **Beyond Shortcut Learning: Hierarchical Spatial Prototype Regularization for Face Forgery Detection** · [📄 Paper](https://arxiv.org/abs/2610.29442)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **EASSA: Environment-Adaptive Shared Subspace Alignment for Generalizable Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2612.32159)
- ![TIP 2025](https://img.shields.io/badge/TIP-2025-2e8b57?style=flat-square) **ED4: Explicit Data-level Debiasing for Deepfake Detection** · [📄 Paper](https://doi.org/10.1109/TIP.2025.3588323) · [💻 Code](https://github.com/beautyremain/ED4)
- ![CVPR 2025](https://img.shields.io/badge/CVPR-2025-1f6feb?style=flat-square) **FreqDebias: Towards Generalizable Deepfake Detection via Consistency-Driven Frequency Debiasing** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Kashiani_FreqDebias_Towards_Generalizable_Deepfake_Detection_via_Consistency-Driven_Frequency_Debiasing_CVPR_2025_paper.pdf)
- ![MIPR 2025](https://img.shields.io/badge/MIPR-2025-7b61b8?style=flat-square) **Robust AI-Generated Face Detection with Imbalanced Data** · [📄 Paper](https://arxiv.org/pdf/2505.02182) · [💻 Code](https://github.com/Purdue-M2/SP_CUP)
- ![AAAI 2025](https://img.shields.io/badge/AAAI-2025-1f6feb?style=flat-square) **Exploring Unbiased Deepfake Detection via Token-Level Shuffling and Mixing** · [📄 Paper](https://arxiv.org/pdf/2501.04376)
- ![ICCV 2025](https://img.shields.io/badge/ICCV-2025-1f6feb?style=flat-square) **Bi-Level Optimization for Self-Supervised AI-Generated Face Detection** · [📄 Paper](https://arxiv.org/pdf/2507.22824) · [💻 Code](https://github.com/MZMMSEC/AIGFD_BLO)
- ![CVPR 2025](https://img.shields.io/badge/CVPR-2025-1f6feb?style=flat-square) **FSFM: A Generalizable Face Security Foundation Model via Self-Supervised Facial Representation Learning** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2025/html/Wang_FSFM_A_Generalizable_Face_Security_Foundation_Model_via_Self-Supervised_Facial_CVPR_2025_paper.html) · [💻 Code](https://github.com/wolo-wolo/FSFM-CVPR25)
- ![IJCAI 2025](https://img.shields.io/badge/IJCAI-2025-1f6feb?style=flat-square) **Learning Real Facial Concepts for Independent Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2505.04460)
- ![TCSVT 2025](https://img.shields.io/badge/TCSVT-2025-2e8b57?style=flat-square) **Semantics-Oriented Multitask Learning for DeepFake Detection: A Joint Embedding Approach** · [📄 Paper](https://arxiv.org/pdf/2408.16305)
- ![AAAI 2025](https://img.shields.io/badge/AAAI-2025-1f6feb?style=flat-square) **FakeDiffer: Distributional Disparity Learning on Differentiated Reconstruction for Face Forgery Detection** · [📄 Paper](https://ojs.aaai.org/index.php/AAAI/article/view/32809)
- ![AAAI 2025](https://img.shields.io/badge/AAAI-2025-1f6feb?style=flat-square) **Critical Forgetting-Based Multi-Scale Disentanglement for Deepfake Detection** · [📄 Paper](https://ojs.aaai.org/index.php/AAAI/article/view/32021)
- ![AAAI 2025](https://img.shields.io/badge/AAAI-2025-1f6feb?style=flat-square) **Mixture-of-Attack-Experts with Class Regularization for Unified Physical-Digital Face Attack Detection** · [📄 Paper](https://ojs.aaai.org/index.php/AAAI/article/view/32218)
- ![TIFS 2025](https://img.shields.io/badge/TIFS-2025-2e8b57?style=flat-square) **Semantic Token Transformer for Face Forgery Detection** · [📄 Paper](https://doi.org/10.1109/TIFS.2025.3567110)
- ![TIFS 2025](https://img.shields.io/badge/TIFS-2025-2e8b57?style=flat-square) **IDCNet: Image Decomposition and Cross-View Distillation for Generalizable Deepfake Detection** · [📄 Paper](https://doi.org/10.1109/TIFS.2025.3593353)
- ![PR 2025](https://img.shields.io/badge/PR-2025-2e8b57?style=flat-square) **Multi-definition Deepfake detection via semantics reduction and cross-domain training** · [📄 Paper](https://doi.org/10.1016/j.patcog.2025.111469)
- ![TCSVT 2025](https://img.shields.io/badge/TCSVT-2025-2e8b57?style=flat-square) **DeepFidelity: Perceptual Forgery Fidelity Assessment for Deepfake Detection** · [📄 Paper](https://doi.org/10.1109/tcsvt.2025.3621207)
- ![WACVW 2025](https://img.shields.io/badge/WACVW-2025-8a8f98?style=flat-square) **Unified Face Matching and Physical-Digital Spoofing Attack Detection** · [📄 Paper](https://openaccess.thecvf.com/content/WACV2025W/SynRDinBAS/html/Kunwar_Unified_Face_Matching_and_Physical-Digital_Spoofing_Attack_Detection_WACVW_2025_paper.html)
- ![TDSC 2025](https://img.shields.io/badge/TDSC-2025-2e8b57?style=flat-square) **UniForensics: Face Forgery Detection via General Facial Representation** · [📄 Paper](https://arxiv.org/pdf/2407.19079)
- ![Frontiers in Big Data 2025](https://img.shields.io/badge/Frontiers%20in%20Big%20Data-2025-2e8b57?style=flat-square) **CrossDF: Improving Cross-Domain Deepfake Detection with Deep Information Decomposition** · [📄 Paper](https://arxiv.org/abs/2310.00359)
- ![ACCV 2024](https://img.shields.io/badge/ACCV-2024-7b61b8?style=flat-square) **DPL: Cross-quality DeepFake Detection via Dual Progressive Learning** · [📄 Paper](https://arxiv.org/pdf/2410.07633)
- ![ToMM 2024](https://img.shields.io/badge/ToMM-2024-2e8b57?style=flat-square) **Domain-invariant and Patch-discriminative Feature Learning for General Deepfake Detection** · [📄 Paper](https://dl.acm.org/doi/10.1145/3657297)
- ![arXiv 2024](https://img.shields.io/badge/arXiv-2024-b31b1b?style=flat-square) **Capture Artifacts via Progressive Disentangling and Purifying Blended Identities for Deepfake Detection** · [📄 Paper](https://arxiv.org/pdf/2410.10244)
- ![BMVC 2024](https://img.shields.io/badge/BMVC-2024-7b61b8?style=flat-square) **Decoupling Forgery Semantics for Generalizable Deepfake Detection** · [📄 Paper](https://arxiv.org/pdf/2406.09739) · [💻 Code](https://github.com/leaffeall/DFS-GDD)
- ![TIFS 2024](https://img.shields.io/badge/TIFS-2024-2e8b57?style=flat-square) **Beyond the Prior Forgery Knowledge: Mining Critical Clues for General Face Forgery Detection** · [📄 Paper](https://arxiv.org/abs/2304.12489) · [💻 Code](https://github.com/LoveSiameseCat/CFM)
- ![AAAI 2024](https://img.shields.io/badge/AAAI-2024-1f6feb?style=flat-square) **Exposing the Deception: Uncovering More Forgery Clues for Deepfake Detection** · [📄 Paper](https://ojs.aaai.org/index.php/AAAI/article/view/27829) · [💻 Code](https://github.com/QingyuLiu/Exposing-the-Deception)
- ![TIFS 2024](https://img.shields.io/badge/TIFS-2024-2e8b57?style=flat-square) **Improving Generalization of Deepfake Detectors by Imposing Gradient Regularization** · [📄 Paper](https://doi.org/10.1109/tifs.2024.3396064)
- ![TIFS 2024](https://img.shields.io/badge/TIFS-2024-2e8b57?style=flat-square) **Using Graph Neural Networks to Improve Generalization Capability of the Models for Deepfake Detection** · [📄 Paper](https://doi.org/10.1109/tifs.2024.3451356)
- ![TPAMI 2024](https://img.shields.io/badge/TPAMI-2024-2e8b57?style=flat-square) **Fully Unsupervised Deepfake Video Detection Via Enhanced Contrastive Learning** · [📄 Paper](https://doi.org/10.1109/tpami.2024.3356814) · [💻 Code](https://github.com/bestalllen/Unsupervised_DF_Detection)
- ![IJCV 2024](https://img.shields.io/badge/IJCV-2024-2e8b57?style=flat-square) **Towards Unified Defense for Face Forgery and Spoofing Attacks via Dual Space Reconstruction Learning** · [📄 Paper](https://doi.org/10.1007/s11263-024-02151-2)
- ![TMM 2024](https://img.shields.io/badge/TMM-2024-2e8b57?style=flat-square) **Improving Deepfake Detection Generalization by Invariant Risk Minimization** · [📄 Paper](https://doi.org/10.1109/tmm.2024.3355651)
- ![PR 2024](https://img.shields.io/badge/PR-2024-2e8b57?style=flat-square) **Real face foundation representation learning for generalized deepfake detection** · [📄 Paper](https://doi.org/10.1016/j.patcog.2024.111299) · [💻 Code](https://github.com/shiliang26/RFFR)
- ![ICME 2023](https://img.shields.io/badge/ICME-2023-7b61b8?style=flat-square) **Domain-Invariant Feature Learning for General Face Forgery Detection** · [📄 Paper](https://ieeexplore.ieee.org/document/10219778/)
- ![ICDM 2023](https://img.shields.io/badge/ICDM-2023-7b61b8?style=flat-square) **Concentric Ring Loss for Face Forgery Detection** · [📄 Paper](https://www.computer.org/csdl/proceedings-article/icdm/2023/078800b505/1Ui3cRpq3ug)
- ![ICCV 2023](https://img.shields.io/badge/ICCV-2023-1f6feb?style=flat-square) **UCF: Uncovering Common Features for Generalizable Deepfake Detection** · [📄 Paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Yan_UCF_Uncovering_Common_Features_for_Generalizable_Deepfake_Detection_ICCV_2023_paper.pdf)
- ![CVPR 2023](https://img.shields.io/badge/CVPR-2023-1f6feb?style=flat-square) **MARLIN: Masked Autoencoder for facial video Representation LearnINg** · [📄 Paper](https://arxiv.org/abs/2211.06627) · [💻 Code](https://github.com/ControlNet/MARLIN)
- ![ICCV 2023](https://img.shields.io/badge/ICCV-2023-1f6feb?style=flat-square) **Controllable Guide-Space for Generalizable Face Forgery Detection** · [📄 Paper](https://arxiv.org/abs/2307.14039)
- ![ACM MM 2023](https://img.shields.io/badge/ACM%20MM-2023-1f6feb?style=flat-square) **Generalizing Face Forgery Detection via Uncertainty Learning** · [📄 Paper](https://doi.org/10.1145/3581783.3612102)
- ![TCSVT 2023](https://img.shields.io/badge/TCSVT-2023-2e8b57?style=flat-square) **Bi-Source Reconstruction-Based Classification Network for Face Forgery Video Detection** · [📄 Paper](https://doi.org/10.1109/tcsvt.2023.3330390) · [💻 Code](https://github.com/cccvl/BRCNet)
- ![WACV 2023](https://img.shields.io/badge/WACV-2023-7b61b8?style=flat-square) **CYBORG: Blending Human Saliency Into the Loss Improves Deep Learning-Based Synthetic Face Detection** · [📄 Paper](https://openaccess.thecvf.com/content/WACV2023/html/Boyd_CYBORG_Blending_Human_Saliency_Into_the_Loss_Improves_Deep_Learning-Based_WACV_2023_paper.html) · [💻 Code](https://github.com/BoydAidan/CYBORG-Loss) `Explainable`
- ![WACVW 2023](https://img.shields.io/badge/WACVW-2023-8a8f98?style=flat-square) **Learning Pairwise Interaction for Generalizable DeepFake Detection** · [📄 Paper](https://openaccess.thecvf.com/content/WACV2023W/XAI4B/html/Xu_Learning_Pairwise_Interaction_for_Generalizable_DeepFake_Detection_WACVW_2023_paper.html)
- ![TCSVT 2023](https://img.shields.io/badge/TCSVT-2023-2e8b57?style=flat-square) **Artifacts-Disentangled Adversarial Learning for Deepfake Detection** · [📄 Paper](https://doi.org/10.1109/TCSVT.2022.3217950)
- ![ECCV 2022](https://img.shields.io/badge/ECCV-2022-1f6feb?style=flat-square) **Exploring Disentangled Content Information for Face Forgery Detection** · [📄 Paper](https://arxiv.org/abs/2207.09202)
- ![CVPR 2022](https://img.shields.io/badge/CVPR-2022-1f6feb?style=flat-square) **End-to-End Reconstruction-Classification Learning for Face Forgery Detection** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2022/papers/Cao_End-to-End_Reconstruction-Classification_Learning_for_Face_Forgery_Detection_CVPR_2022_paper.pdf) · [💻 Code](https://github.com/VISION-SJTU/RECCE)
- ![AAAI 2022](https://img.shields.io/badge/AAAI-2022-1f6feb?style=flat-square) **Dual Contrastive Learning for General Face Forgery Detection** · [📄 Paper](https://arxiv.org/abs/2112.13522)

### Domain and Test-time Adaptation, Open-set Detection and Attribution

- ![AAAI 2026](https://img.shields.io/badge/AAAI-2026-1f6feb?style=flat-square) 🔥 **Open-World Deepfake Attribution via Confidence-Aware Asymmetric Learning** · [📄 Paper](https://arxiv.org/pdf/2512.12667) · [💻 Code](https://github.com/HaiyangZheng/OWDFA-CAL)
- ![ECCV 2026](https://img.shields.io/badge/ECCV-2026-1f6feb?style=flat-square) 🔥 **μFlow: Leveraging Average Images for Improving Generalisation of Deepfake Faces Detectors** · [📄 Paper](https://arxiv.org/abs/2606.30528v1) · [💻 Code](https://github.com/opontorno/MuFlow)
- ![CVPR Findings 2026](https://img.shields.io/badge/CVPR%20Findings-2026-1f6feb?style=flat-square) 🔥 **Leveraging Unlabeled Data from Unknown Sources via Dual-Path Guidance for Deepfake Face Detection** · [📄 Paper](https://arxiv.org/pdf/2508.09022)
- ![CVPR 2026](https://img.shields.io/badge/CVPR-2026-1f6feb?style=flat-square) 🔥 **Learning Forgery-Aware Lip Representations Without Forgery Priors** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2026/html/Chen_Learning_Forgery-Aware_Lip_Representations_Without_Forgery_Priors_CVPR_2026_paper.html) · [💻 Code](https://github.com/blair00822/VSA)
- ![CVPRW 2026](https://img.shields.io/badge/CVPRW-2026-8a8f98?style=flat-square) 🔥 **Beyond Deepfake vs Real: Facial Deepfake Detection in the Open-Set Paradigm** · [📄 Paper](https://arxiv.org/abs/2503.08055)
- ![AAAI 2026](https://img.shields.io/badge/AAAI-2026-1f6feb?style=flat-square) 🔥 **Leveraging Failed Samples: A Few-Shot and Training-Free Framework for Generalized Deepfake Detection** · [📄 Paper](https://arxiv.org/pdf/2508.09475)
- ![TIP 2026](https://img.shields.io/badge/TIP-2026-2e8b57?style=flat-square) 🔥 **Unsupervised Domain Adaptation-Based Cross-Type Deepfake Image Detection** · [📄 Paper](https://doi.org/10.1109/TIP.2026.3685445) · [💻 Code](https://github.com/QinQin741/DTA-DFA-DA-model)
- ![TCSVT 2026](https://img.shields.io/badge/TCSVT-2026-2e8b57?style=flat-square) 🔥 **Open-Set Deepfake Detection: A Parameter-Efficient Adaptation Method with Forgery Style Mixture** · [📄 Paper](https://arxiv.org/abs/2408.12791v1)
- ![FG 2026](https://img.shields.io/badge/FG-2026-7b61b8?style=flat-square) 🔥 **Open Set Face Forgery Detection via Dual-Level Evidence Collection** · [📄 Paper](https://arxiv.org/pdf/2512.04331) · [💻 Code](https://github.com/zhyczy/DLED)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **Iterative Collaborative Source-free Adaptation for Unseen Face Forgery Detection** · [📄 Paper](https://arxiv.org/abs/2611.35425)
- ![ICCV 2025](https://img.shields.io/badge/ICCV-2025-1f6feb?style=flat-square) **FakeRadar:Probing Forgery Outliers to Detect Unknown Deepfake Videos** · [📄 Paper](https://arxiv.org/pdf/2512.14601)
- ![IJCAI 2025](https://img.shields.io/badge/IJCAI-2025-1f6feb?style=flat-square) **THINK TWICE BEFORE ADAPTATION: IMPROVING ADAPTABILITY OF DEEPFAKE DETECTION VIA ONLINE TEST-TIME ADAPTATION** · [📄 Paper](https://arxiv.org/pdf/2505.18787)
- ![ACM MM 2025](https://img.shields.io/badge/ACM%20MM-2025-1f6feb?style=flat-square) **Towards Open-world Generalized Deepfake Detection: General Feature Extraction via Unsupervised Domain Adaptation** · [📄 Paper](https://doi.org/10.1145/3746027.3755495)
- ![TIFS 2025](https://img.shields.io/badge/TIFS-2025-2e8b57?style=flat-square) **BOSC: A Backdoor-Based Framework for Open Set Synthetic Image Attribution** · [📄 Paper](https://doi.org/10.1109/TIFS.2025.3592531) `General AIGI`
- ![TMM 2025](https://img.shields.io/badge/TMM-2025-2e8b57?style=flat-square) **DATA: Multi-Disentanglement Based Contrastive Learning for Open-World Semi-Supervised Deepfake Attribution** · [📄 Paper](https://doi.org/10.1109/tmm.2025.3604932)
- ![PR 2025](https://img.shields.io/badge/PR-2025-2e8b57?style=flat-square) **Anisotropic multiresolution analyses for deepfake detection** · [📄 Paper](https://doi.org/10.1016/j.patcog.2025.111551) `General AIGI`
- ![TCSVT 2025](https://img.shields.io/badge/TCSVT-2025-2e8b57?style=flat-square) **UZSDD: Universal Zero-Shot Deepfake Detection via Domain-Invariant Meta-Learning** · [📄 Paper](https://doi.org/10.1109/tcsvt.2025.3642749) · [💻 Code](https://github.com/QinQin741/DIML) `General AIGI`
- ![WACVW 2025](https://img.shields.io/badge/WACVW-2025-8a8f98?style=flat-square) **Enhancing Synthetic Generated-Images Detection through Post-Hoc Calibration** · [📄 Paper](https://openaccess.thecvf.com/content/WACV2025W/AI4MFDD/html/Dimitri_Enhancing_Synthetic_Generated-Images_Detection_through_Post-Hoc_Calibration_WACVW_2025_paper.html) `General AIGI`
- ![ICME 2024](https://img.shields.io/badge/ICME-2024-7b61b8?style=flat-square) **AdaForensics: Learning A Characteristic-aware Adaptive Deepfake Detector** · [📄 Paper](https://arxiv.org/pdf/2608.02160)
- ![TIFS 2024](https://img.shields.io/badge/TIFS-2024-2e8b57?style=flat-square) **DomainForensics: Exposing Face Forgery across Domains via Bi-directional Adaptation** · [📄 Paper](https://arxiv.org/pdf/2312.10680)
- ![ToMM 2024](https://img.shields.io/badge/ToMM-2024-2e8b57?style=flat-square) **Mastering Deepfake Detection: A Cutting-Edge Approach to Distinguish GAN and Diffusion-Model Images** · [📄 Paper](https://dl.acm.org/doi/10.1145/3652027)
- ![ACM MM 2024](https://img.shields.io/badge/ACM%20MM-2024-1f6feb?style=flat-square) **Boosting Non-causal Semantic Elimination: An Unconventional Harnessing of LVM for Open-World Deepfake Interpretation** · [📄 Paper](https://doi.org/10.1145/3664647.3680737) `Explainable`
- ![TIFS 2024](https://img.shields.io/badge/TIFS-2024-2e8b57?style=flat-square) **Fine-Grained Open-Set Deepfake Detection via Unsupervised Domain Adaptation** · [📄 Paper](https://doi.org/10.1109/tifs.2024.3435440)
- ![IJCV 2024](https://img.shields.io/badge/IJCV-2024-2e8b57?style=flat-square) **Rethinking Open-World DeepFake Attribution with Multi-perspective Sensory Learning** · [📄 Paper](https://doi.org/10.1007/s11263-024-02184-7) · [💻 Code](https://github.com/TencentYoutuResearch/OpenWorld-DeepFakeAttribution)
- ![IJCV 2024](https://img.shields.io/badge/IJCV-2024-2e8b57?style=flat-square) **Test-time Forgery Detection with Spatial-Frequency Prompt Learning** · [📄 Paper](https://doi.org/10.1007/s11263-024-02208-2)
- ![WACV 2024](https://img.shields.io/badge/WACV-2024-7b61b8?style=flat-square) **How Do Deepfakes Move? Motion Magnification for Deepfake Source Detection** · [📄 Paper](https://openaccess.thecvf.com/content/WACV2024/html/Demir_How_Do_Deepfakes_Move_Motion_Magnification_for_Deepfake_Source_Detection_WACV_2024_paper.html)
- ![WACVW 2024](https://img.shields.io/badge/WACVW-2024-8a8f98?style=flat-square) **Semi-Supervised Deep Domain Adaptation for Deepfake Detection** · [📄 Paper](https://openaccess.thecvf.com/content/WACV2024W/MAP-A/html/Seraj_Semi-Supervised_Deep_Domain_Adaptation_for_Deepfake_Detection_WACVW_2024_paper.html)
- ![ICCV 2023](https://img.shields.io/badge/ICCV-2023-1f6feb?style=flat-square) **Contrastive Pseudo Learning for Open-World DeepFake Attribution** · [📄 Paper](https://openaccess.thecvf.com/content/ICCV2023/html/Sun_Contrastive_Pseudo_Learning_for_Open-World_DeepFake_Attribution_ICCV_2023_paper.html) · [💻 Code](https://github.com/TencentYoutuResearch/OpenWorld-DeepFakeAttribution)
- ![TIFS 2023](https://img.shields.io/badge/TIFS-2023-2e8b57?style=flat-square) **FCD-Net: Learning to Detect Multiple Types of Homologous Deepfake Face Images** · [📄 Paper](https://doi.org/10.1109/tifs.2023.3269152)
- ![TIP 2023](https://img.shields.io/badge/TIP-2023-2e8b57?style=flat-square) **Discrepancy-Aware Meta-Learning for Zero-Shot Face Manipulation Detection** · [📄 Paper](https://doi.org/10.1109/TIP.2023.3289321)
- ![CVPRW 2020](https://img.shields.io/badge/CVPRW-2020-8a8f98?style=flat-square) **OC-FakeDect: Classifying Deepfakes Using One-class Variational Autoencoder** · [📄 Paper](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w39/Khalid_OC-FakeDect_Classifying_Deepfakes_Using_One-Class_Variational_Autoencoder_CVPRW_2020_paper.pdf)

<p align="right"><a href="#readme-top">⬆ back to top</a></p>

---

## 🧩 Detection Tasks and Settings

### Explainable and Reasoning-based Detection

- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **Not Every Cue Is Evidence: Cue Supportability for Forensic Distillation in Face Forgery Detection** · [📄 Paper](https://arxiv.org/abs/2610.16452)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **Look Before You Judge: Training-Free Region Mining for Grounded and Explainable Deepfake Detection** · [📄 Paper](https://arxiv.org/pdf/2609.35536)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **PATE-Forensics: Perception-as-Tool for Explainable Deepfake Forensics with General-Purpose MLLMs** · [📄 Paper](https://arxiv.org/pdf/2608.18573) · [💻 Code](https://github.com/yqli00000/PATE-Forensics)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **Multi-Agent Forensic Reasoning for Generalizable Deepfake Video Detection** · [📄 Paper](https://arxiv.org/pdf/2608.06865) · [💻 Code](https://github.com/XavierJiezou/ARGUS)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **VIGIL: Part-Grounded Structured Reasoning for Generalizable Deepfake Detection** · [📄 Paper](https://arxiv.org/pdf/2603.21526)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **EvolveReason: Self-Evolving Reasoning Paradigm for Explainable Deepfake Facial Image Identification** · [📄 Paper](https://arxiv.org/pdf/2603.07515)
- ![ACM MM 2026](https://img.shields.io/badge/ACM%20MM-2026-1f6feb?style=flat-square) 🔥 **MARE: Multimodal Alignment and Reinforcement for Explainable Deepfake Detection via Vision-Language Models** · [📄 Paper](https://arxiv.org/pdf/2601.20433)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **DF-CBM: Region-Aware Concept Bottleneck Models for Deepfake Detection** · [📄 Paper](https://arxiv.org/pdf/2609.35096) · [💻 Code](https://github.com/GeorgeTsoumplekas/DF-CBM)
- ![ICASSP 2026](https://img.shields.io/badge/ICASSP-2026-7b61b8?style=flat-square) 🔥 **Leveraging large multimodal models for audio-video deepfake detection: a pilot study** · [📄 Paper](https://arxiv.org/abs/2602.23393)
- ![CVPR Findings 2026](https://img.shields.io/badge/CVPR%20Findings-2026-1f6feb?style=flat-square) 🔥 **VRAG-DFD: Verifiable Retrieval-Augmentation for MLLM-based Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2604.13660) · [💻 Code](https://github.com/abigcatcat/VRAG-DFD)
- ![ACM MM 2026](https://img.shields.io/badge/ACM%20MM-2026-1f6feb?style=flat-square) 🔥 **Explainable Deepfake Detection with Feature-robust Augmentation and Evidence-grounded Explanation Optimization** · [📄 Paper](https://arxiv.org/abs/2608.20913) · [💻 Code](https://github.com/oceanflowlab/EDD)
- ![CVPR Findings 2026](https://img.shields.io/badge/CVPR%20Findings-2026-1f6feb?style=flat-square) 🔥 **Deepfake-Agent: Aggregating Semantic Forgery Clues for Generalizable Detection** · [📄 Paper](https://cvpr.thecvf.com/virtual/2026/poster/40986)
- ![ICLR 2026](https://img.shields.io/badge/ICLR-2026-1f6feb?style=flat-square) 🔥 **Veritas: Generalizable Deepfake Detection via Pattern-Aware Reasoning** · [📄 Paper](https://arxiv.org/abs/2508.21048) · [💻 Code](https://github.com/EricTan7/Veritas)
- ![ICML 2026](https://img.shields.io/badge/ICML-2026-1f6feb?style=flat-square) 🔥 **PRPO: Paragraph-level Policy Optimization for Vision-Language Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2509.26272) · [💻 Code](https://github.com/tuanrpt/PRPO)
- ![WACV 2026](https://img.shields.io/badge/WACV-2026-7b61b8?style=flat-square) 🔥 **AuthGuard: Generalizable Deepfake Detection via Language Guidance** · [📄 Paper](https://openaccess.thecvf.com/content/WACV2026/html/Shen_AuthGuard_Generalizable_Deepfake_Detection_via_Language_Guidance_WACV_2026_paper.html)
- ![ICASSP 2026](https://img.shields.io/badge/ICASSP-2026-7b61b8?style=flat-square) 🔥 **Explainable Deepfake Detection with RL Enhanced Self-Blended Images** · [📄 Paper](https://arxiv.org/abs/2601.15624)
- ![WWW 2026](https://img.shields.io/badge/WWW-2026-7b61b8?style=flat-square) 🔥 **MGFFD-VLM: Multi-Granularity Prompt Learning for Face Forgery Detection with VLM** · [📄 Paper](https://arxiv.org/pdf/2507.12232)
- ![IJCV 2026](https://img.shields.io/badge/IJCV-2026-2e8b57?style=flat-square) 🔥 **AvatarShield: Visual Reinforcement Learning for Human-Centric Synthetic Video Detection** · [📄 Paper](https://arxiv.org/pdf/2505.15173)
- ![ACM MMW 2026](https://img.shields.io/badge/ACM%20MMW-2026-8a8f98?style=flat-square) 🔥 **Metric-Aligned Group Relative Policy Optimization for Explainable Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2611.14436) `Explainable`
- ![ACM MM 2026](https://img.shields.io/badge/ACM%20MM-2026-1f6feb?style=flat-square) 🔥 **MSU Team at the Explainable Deepfake Detection Challenge 2026: Grounded Artifact Evidence for Deepfake Detection** · [📄 Paper](https://doi.org/10.1145/3767308.3838609)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **FaceJev: Direct Visual Decisions for Face Forgery Detection** · [📄 Paper](https://arxiv.org/abs/2611.21604) `Explainable`
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **Explaining Without Forgetting: Bridging Off-the-Shelf Detectors with a Multimodal LLM for Explainable Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2611.35875)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **ConFD: Concept-Driven Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2612.24462)
- ![ACM MM 2025](https://img.shields.io/badge/ACM%20MM-2025-1f6feb?style=flat-square) **From Prediction to Explanation: Multimodal, Explainable, and Class (Real/Fake) Interactive Deepfake Detection Framework for Non-Expert Users** · [📄 Paper](https://zenodo.org/records/15198666)
- ![arXiv 2025](https://img.shields.io/badge/arXiv-2025-b31b1b?style=flat-square) **Fake-in-Facext: Towards Fine-Grained Explainable DeepFake Analysis** · [📄 Paper](https://arxiv.org/pdf/2510.20531)
- ![ICMLW 2025](https://img.shields.io/badge/ICMLW-2025-8a8f98?style=flat-square) **Visual Language Models as Zero-Shot Deepfake Detectors** · [📄 Paper](https://arxiv.org/pdf/2507.22469)
- ![IJCAI 2025](https://img.shields.io/badge/IJCAI-2025-1f6feb?style=flat-square) **CorrDetail: Visual Detail Enhanced Self-Correction for Face Forgery Detection** · [📄 Paper](https://arxiv.org/pdf/2507.05302)
- ![ICML 2025](https://img.shields.io/badge/ICML-2025-1f6feb?style=flat-square) **Unlocking the Capabilities of Vision-Language Models for Generalizable and Explainable Deepfake Detection** · [📄 Paper](https://arxiv.org/pdf/2503.14853) · [💻 Code](https://github.com/botianzhe/LVLM-DFD)
- ![arXiv 2025](https://img.shields.io/badge/arXiv-2025-b31b1b?style=flat-square) **MLLM-Enhanced Face Forgery Detection: A Vision-Language Fusion Solution** · [📄 Paper](https://arxiv.org/pdf/2505.02013)
- ![CVPR 2025](https://img.shields.io/badge/CVPR-2025-1f6feb?style=flat-square) **Rethinking Vision-Language Model in Face Forensics: Multi-Modal Interpretable Forged Face Detector** · [📄 Paper](https://arxiv.org/pdf/2503.20188) · [💻 Code](https://github.com/CHELSEA234/M2F2_Det)
- ![ICMLW 2025](https://img.shields.io/badge/ICMLW-2025-8a8f98?style=flat-square) **TruthLens: Training-Free Data Verification for Deepfake Images via VQA-style Probing** · [📄 Paper](https://arxiv.org/pdf/2503.15342)
- ![arXiv 2025](https://img.shields.io/badge/arXiv-2025-b31b1b?style=flat-square) **Towards Interactive Deepfake Analysis** · [📄 Paper](https://arxiv.org/pdf/2501.01164)
- ![NeurIPS 2025](https://img.shields.io/badge/NeurIPS-2025-1f6feb?style=flat-square) **X2-DFD: A Framework for eXplainable and eXtendable Deepfake Detection** · [📄 Paper](https://arxiv.org/pdf/2410.06126) · [💻 Code](https://github.com/chenyize111/X2DFD)
- ![ICML 2025](https://img.shields.io/badge/ICML-2025-1f6feb?style=flat-square) **Unlocking the Capabilities of Large Vision-Language Models for Generalizable and Explainable Deepfake Detection** · [📄 Paper](https://proceedings.mlr.press/v267/yu25d.html)
- ![NeurIPS 2025](https://img.shields.io/badge/NeurIPS-2025-1f6feb?style=flat-square) **VLForgery Face Triad: Detection, Localization and Attribution via Multimodal Large Language Models** · [📄 Paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/ee94bf235482e4c1f689c04c81656dbf-Abstract-Conference.html)
- ![TIFS 2025](https://img.shields.io/badge/TIFS-2025-2e8b57?style=flat-square) **DDL: Effective and Comprehensible Interpretation Framework for Diverse Deepfake Detectors** · [📄 Paper](https://doi.org/10.1109/TIFS.2025.3553803) `Explainable`
- ![WACVW 2025](https://img.shields.io/badge/WACVW-2025-8a8f98?style=flat-square) **Extracting Local Information from Global Representations for Interpretable Deepfake Detection** · [📄 Paper](https://openaccess.thecvf.com/content/WACV2025W/MAPA/html/Soltandoost_Extracting_Local_Information_from_Global_Representations_for_Interpretable_Deepfake_Detection_WACVW_2025_paper.html) `Explainable`
- ![WACVW 2025](https://img.shields.io/badge/WACVW-2025-8a8f98?style=flat-square) **Improving the Perturbation-Based Explanation of Deepfake Detectors Through the Use of Adversarially-Generated Samples** · [📄 Paper](https://openaccess.thecvf.com/content/WACV2025W/AI4MFDD/html/Tsigos_Improving_the_Perturbation-Based_Explanation_of_Deepfake_Detectors_Through_the_Use_WACVW_2025_paper.html) · [💻 Code](https://github.com/IDT-ITI/Adv-XAI-Deepfakes) `Explainable`
- ![arXiv 2024](https://img.shields.io/badge/arXiv-2024-b31b1b?style=flat-square) **FFAA: Multimodal Large Language Model based Explainable Open-World Face Forgery Analysis Assistant** · [📄 Paper](https://www.arxiv.org/abs/2408.10072) · [💻 Code](https://github.com/thu-huangzc/FFAA)
- ![ECCV 2024](https://img.shields.io/badge/ECCV-2024-1f6feb?style=flat-square) **Common Sense Reasoning for Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2402.00126)
- ![ICME 2024](https://img.shields.io/badge/ICME-2024-7b61b8?style=flat-square) **Counterfactual Explanations for Face Forgery Detection via Adversarial Removal of Artifacts** · [📄 Paper](https://arxiv.org/abs/2404.08341) · [💻 Code](https://github.com/yangli-lab/Artifact-Eraser)
- ![ToMM 2023](https://img.shields.io/badge/ToMM-2023-2e8b57?style=flat-square) **Multimodal Neurosymbolic Approach for Explainable Deepfake Detection** · [📄 Paper](https://dl.acm.org/doi/10.1145/3624748)
- ![ICCV 2023](https://img.shields.io/badge/ICCV-2023-1f6feb?style=flat-square) **Towards Understanding the Generalization of Deepfake Detectors from a Game-Theoretical View** · [📄 Paper](https://openaccess.thecvf.com/content/ICCV2023/html/Yao_Towards_Understanding_the_Generalization_of_Deepfake_Detectors_from_a_Game-Theoretical_ICCV_2023_paper.html) `Explainable`
- ![TIP 2023](https://img.shields.io/badge/TIP-2023-2e8b57?style=flat-square) **Learning Patch-Channel Correspondence for Interpretable Face Forgery Detection** · [📄 Paper](https://doi.org/10.1109/TIP.2023.3246793) · [💻 Code](https://github.com/Jae35/IFFD) `Explainable`

### Continual and Incremental Detection

- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **InfoDense: Density-Aware Regional Decisive Replay for Memory-Efficient Incremental Face Forgery Detection** · [📄 Paper](https://arxiv.org/pdf/2607.16873)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **Continuously Evolving Deepfake Detection: An Architecture and Public-Benchmark Evaluation of a Dynamic Detection System** · [📄 Paper](https://arxiv.org/pdf/2607.13234)
- ![ICMR 2026](https://img.shields.io/badge/ICMR-2026-7b61b8?style=flat-square) 🔥 **AIFIND: Artifact-Aware Interpreting Fine-Grained Alignment for Incremental Face Forgery Detection** · [📄 Paper](https://arxiv.org/pdf/2604.16207)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **Face-D2CL: Multi-Domain Synergistic Representation with Dual Continual Learning for Facial DeepFake Detection** · [📄 Paper](https://arxiv.org/pdf/2604.08159)
- ![ECCV 2026](https://img.shields.io/badge/ECCV-2026-1f6feb?style=flat-square) 🔥 **Preserving Knowledge across Space and Time for Continual Video Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2609.03446) · [💻 Code](https://github.com/rama0126/MSFD)
- ![ICLR 2026](https://img.shields.io/badge/ICLR-2026-1f6feb?style=flat-square) 🔥 **HSIC Bottleneck for Cross-Generator and Domain-Incremental Synthetic Image Detection** · [📄 Paper](https://openreview.net/forum?id=msLnKDvhBx)
- ![AAAI 2026](https://img.shields.io/badge/AAAI-2026-1f6feb?style=flat-square) 🔥 **Unifying Locality of KANs and Feature Drift Compensation Projection for Data-Free Replay Based Continual Face Forgery Detection** · [📄 Paper](https://arxiv.org/abs/2508.03189)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **Continual Facial Deepfake Detection Using Relative Representations** · [📄 Paper](https://arxiv.org/abs/2612.18270)
- ![NeurIPS 2025](https://img.shields.io/badge/NeurIPS-2025-1f6feb?style=flat-square) **DevFD: Developmental Face Forgery Detection by Learning Shared and Orthogonal LoRA Subspaces** · [📄 Paper](https://arxiv.org/pdf/2509.19230)
- ![CVPR 2025](https://img.shields.io/badge/CVPR-2025-1f6feb?style=flat-square) **Stacking Brick by Brick: Aligned Feature Isolation for Incremental Face Forgery Detection** · [📄 Paper](https://arxiv.org/pdf/2411.11396) · [💻 Code](https://github.com/beautyremain/SUR-LID)
- ![ICCV 2025](https://img.shields.io/badge/ICCV-2025-1f6feb?style=flat-square) **Generalization-Preserved Learning: Closing the Backdoor to Catastrophic Forgetting in Continual Deepfake Detection** · [📄 Paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Zhang_Generalization-Preserved_Learning_Closing_the_Backdoor_to_Catastrophic_Forgetting_in_Continual_ICCV_2025_paper.pdf)
- ![arXiv 2025](https://img.shields.io/badge/arXiv-2025-b31b1b?style=flat-square) **When Generative Replay Meets Evolving Deepfakes: Domain-Aware Relative Weighting for Incremental Face Forgery Detection** · [📄 Paper](https://arxiv.org/pdf/2511.18436)
- ![IJCV 2024](https://img.shields.io/badge/IJCV-2024-2e8b57?style=flat-square) **Continual Face Forgery Detection via Historical Distribution Preserving** · [📄 Paper](https://doi.org/10.1007/s11263-024-02160-1)
- ![ACM MM 2023](https://img.shields.io/badge/ACM%20MM-2023-1f6feb?style=flat-square) **DFIL: Deepfake Incremental Learning by Exploiting Domain-invariant Forgery Clues** · [📄 Paper](https://doi.org/10.1145/3581783.3612377) · [💻 Code](https://github.com/DeepFakeIL/DFIL)
- ![WACV 2023](https://img.shields.io/badge/WACV-2023-7b61b8?style=flat-square) **A Continual Deepfake Detection Benchmark: Dataset, Methods, and Essentials** · [📄 Paper](https://openaccess.thecvf.com/content/WACV2023/html/Li_A_Continual_Deepfake_Detection_Benchmark_Dataset_Methods_and_Essentials_WACV_2023_paper.html) · [💻 Code](https://github.com/Coral79/CDDB) `General AIGI`
- ![ACM MM 2021](https://img.shields.io/badge/ACM%20MM-2021-1f6feb?style=flat-square) **CoReD: Generalizing Fake Media Detection with Continual Representation using Distillation** · [📄 Paper](https://arxiv.org/abs/2107.02408) · [💻 Code](https://github.com/alsgkals2/CoReD)
- ![CVPRW 2021](https://img.shields.io/badge/CVPRW-2021-8a8f98?style=flat-square) **FReTAL: Generalizing Deepfake Detection using Knowledge Distillation and Representation Learning** · [📄 Paper](https://arxiv.org/abs/2105.13617)

### Sequential Manipulation Detection

- ![CIKM 2025](https://img.shields.io/badge/CIKM-2025-7b61b8?style=flat-square) **FakeChain: Exposing Shallow Cues in Multi-Step Deepfake Detection** · [📄 Paper](https://arxiv.org/pdf/2509.16602) · [💻 Code](https://github.com/minjihh/FakeChain)
- ![arXiv 2025](https://img.shields.io/badge/arXiv-2025-b31b1b?style=flat-square) **SEED: A Benchmark Dataset for Sequential Facial Attribute Editing with Diffusion Models** · [📄 Paper](https://arxiv.org/abs/2506.00562)
- ![IJCV 2025](https://img.shields.io/badge/IJCV-2025-2e8b57?style=flat-square) **Robust Sequential DeepFake Detection** · [📄 Paper](https://arxiv.org/abs/2309.14991) · [💻 Code](https://github.com/rshaojimmy/SeqDeepFake)
- ![WACV 2025](https://img.shields.io/badge/WACV-2025-7b61b8?style=flat-square) **Texture, Shape and Order Matter: A New Transformer Design for Sequential DeepFake Detection** · [📄 Paper](https://openaccess.thecvf.com/content/WACV2025/html/Li_Texture_Shape_and_Order_Matter_A_New_Transformer_Design_for_WACV_2025_paper.html) · [💻 Code](https://github.com/OUC-VAS/TSOM)
- ![CVPR 2024](https://img.shields.io/badge/CVPR-2024-1f6feb?style=flat-square) **Contrastive Learning for DeepFake Classification and Localization via Multi-Label Ranking** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Hong_Contrastive_Learning_for_DeepFake_Classification_and_Localization_via_Multi-Label_Ranking_CVPR_2024_paper.pdf)
- ![TIFS 2024](https://img.shields.io/badge/TIFS-2024-2e8b57?style=flat-square) **MMNet: Multi-Collaboration and Multi-Supervision Network for Sequential Deepfake Detection** · [📄 Paper](http://ieeexplore.ieee.org/document/10418195)
- ![TCE 2024](https://img.shields.io/badge/TCE-2024-2e8b57?style=flat-square) **Detecting Sequential Deepfake Manipulation via Spectral Transformer With Pyramid Attention in Consumer IoT** · [📄 Paper](https://ieeexplore.ieee.org/abstract/document/10556749/)
- ![ECCV 2022](https://img.shields.io/badge/ECCV-2022-1f6feb?style=flat-square) **Detecting and Recovering Sequential DeepFake Manipulation** · [📄 Paper](https://arxiv.org/abs/2207.02204) · [💻 Code](https://github.com/rshaojimmy/SeqDeepFake)

### Localization and Grounding

- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **Segmentation-Guided Spatial Indexing for Generalizable and Explainable Deepfake Detection** · [📄 Paper](https://arxiv.org/pdf/2606.00098)
- ![WACV 2026](https://img.shields.io/badge/WACV-2026-7b61b8?style=flat-square) 🔥 **AuViRe: Audio-visual Speech Representation Reconstruction for Deepfake Temporal Localization** · [📄 Paper](https://arxiv.org/pdf/2511.18993) · [💻 Code](https://github.com/mever-team/auvire)
- ![ECCV 2026](https://img.shields.io/badge/ECCV-2026-1f6feb?style=flat-square) 🔥 **MG-RWKV: Multi-Grained Context-Aware RWKV for Temporal Forgery Localization** · [📄 Paper](https://arxiv.org/abs/2607.00902) `Audio-Visual`
- ![CVPR 2026](https://img.shields.io/badge/CVPR-2026-1f6feb?style=flat-square) 🔥 **DiffusionFF: A Diffusion-based Framework for Joint Face Forgery Detection and Fine-Grained Artifact Localization** · [📄 Paper](https://arxiv.org/pdf/2508.01873)
- ![CVPR 2026](https://img.shields.io/badge/CVPR-2026-1f6feb?style=flat-square) 🔥 **Inconsistency-aware Multimodal Schrödinger Bridge for Deepfake Localization** · [📄 Paper](https://arxiv.org/abs/2605.23113) `Audio-Visual`
- ![CVPR 2026](https://img.shields.io/badge/CVPR-2026-1f6feb?style=flat-square) 🔥 **Structural-Semantic Perception for Diffusion-Guided Temporal Forgery Localization** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2026/html/Cao_Structural-Semantic_Perception_for_Diffusion-Guided_Temporal_Forgery_Localization_CVPR_2026_paper.html)
- ![CVPR 2026](https://img.shields.io/badge/CVPR-2026-1f6feb?style=flat-square) 🔥 **GEM-TFL: Bridging Weak and Full Supervision for Forgery Localization through EM-Guided Decomposition and Temporal Refinement** · [📄 Paper](https://arxiv.org/abs/2603.05095) `Audio-Visual`
- ![CVPR 2026](https://img.shields.io/badge/CVPR-2026-1f6feb?style=flat-square) 🔥 **ActivityForensics: A Comprehensive Benchmark for Localizing Manipulated Activity in Videos** · [📄 Paper](https://arxiv.org/abs/2604.03819) · [💻 Code](https://github.com/ActivityForensics/activityforensics) `Human Motion`
- ![AAAI 2026](https://img.shields.io/badge/AAAI-2026-1f6feb?style=flat-square) 🔥 **DeformTrace: A Deformable State Space Model with Relay Tokens for Temporal Forgery Localization** · [📄 Paper](https://arxiv.org/abs/2603.04882) `Audio-Visual`
- ![TPAMI 2026](https://img.shields.io/badge/TPAMI-2026-2e8b57?style=flat-square) 🔥 **MFVLR: Multi-Domain Fine-Grained Vision-Language Reconstruction for Generalizable Diffusion Face Forgery Detection and Localization** · [📄 Paper](https://doi.org/10.1109/tpami.2026.3692791) `Explainable`
- ![arXiv 2025](https://img.shields.io/badge/arXiv-2025-b31b1b?style=flat-square) **OmniFD: A Unified Model for Versatile Face Forgery Detection** · [📄 Paper](https://arxiv.org/pdf/2512.01128) · [💻 Code](https://github.com/haotianll/OmniFD)
- ![WACV 2025](https://img.shields.io/badge/WACV-2025-7b61b8?style=flat-square) **DeCLIP: Decoding CLIP representations for deepfake localization** · [📄 Paper](https://arxiv.org/pdf/2409.08849v1) · [💻 Code](https://github.com/bit-ml/DeCLIP)
- ![arXiv 2025](https://img.shields.io/badge/arXiv-2025-b31b1b?style=flat-square) **Localizing Audio-Visual Deepfakes via Hierarchical Boundary Modeling** · [📄 Paper](https://arxiv.org/pdf/2508.02000)
- ![ACM MM 2025](https://img.shields.io/badge/ACM%20MM-2025-1f6feb?style=flat-square) **A Multimodal Deviation Perceiving Framework for Weakly-Supervised Temporal Forgery Localization** · [📄 Paper](https://arxiv.org/pdf/2507.16596) · [💻 Code](https://github.com/wenboxu98/MDP)
- ![arXiv 2025](https://img.shields.io/badge/arXiv-2025-b31b1b?style=flat-square) **Weakly Supervised Multimodal Temporal Forgery Localization via Multitask Learning** · [📄 Paper](https://arxiv.org/pdf/2508.02179)
- ![ACM MM 2025](https://img.shields.io/badge/ACM%20MM-2025-1f6feb?style=flat-square) **Mixture-of-Noises Enhanced Forgery-Aware Predictor for Multi-Face Manipulation Detection and Localization** · [📄 Paper](https://doi.org/10.1145/3746027.3755231) · [💻 Code](https://github.com/miaoct/MoNFAP)
- ![ACM MM 2025](https://img.shields.io/badge/ACM%20MM-2025-1f6feb?style=flat-square) **Query-Based Audio-Visual Temporal Forgery Localization with Register-Enhanced Representation Learning** · [📄 Paper](https://doi.org/10.1145/3746027.3755563) `Audio-Visual`
- ![WACV 2024](https://img.shields.io/badge/WACV-2024-7b61b8?style=flat-square) **Weakly-supervised deepfake localization in diffusion-generated images** · [📄 Paper](https://arxiv.org/pdf/2311.04584) · [💻 Code](https://github.com/bit-ml/dolos)
- ![IJCAI 2024](https://img.shields.io/badge/IJCAI-2024-1f6feb?style=flat-square) **Delocate: Detection and Localization for Deepfake Videos with Randomly-Located Tampered Traces** · [📄 Paper](https://arxiv.org/abs/2401.13516)
- ![TIFS 2024](https://img.shields.io/badge/TIFS-2024-2e8b57?style=flat-square) **Learning to Discover Forgery Cues for Face Forgery Detection** · [📄 Paper](https://doi.org/10.1109/tifs.2024.3372773) `Explainable`
- ![IJCV 2024](https://img.shields.io/badge/IJCV-2024-2e8b57?style=flat-square) **Language-Guided Hierarchical Fine-Grained Image Forgery Detection and Localization** · [📄 Paper](https://doi.org/10.1007/s11263-024-02255-9) · [💻 Code](https://github.com/CHELSEA234/HiFi_IFDL)
- ![ACM MM 2023](https://img.shields.io/badge/ACM%20MM-2023-1f6feb?style=flat-square) **UMMAFormer: A Universal Multimodal-adaptive Transformer Framework for Temporal Forgery Localization** · [📄 Paper](https://dl.acm.org/doi/abs/10.1145/3581783.3613767?casa_token=4_UWCDtymB8AAAAA%3AUxF0VgXIUNp7IWSXOTP1RFz5H-lVZIIUgEpxs4h7uoy20fBuR_Ygt_rB_dIrqoy6ari5DY92_TaFuQ) · [💻 Code](https://github.com/ymhzyj/UMMAFormer)
- ![ICCVW 2023](https://img.shields.io/badge/ICCVW-2023-8a8f98?style=flat-square) **Undercover Deepfakes: Detecting Fake Segments in Videos** · [📄 Paper](https://openaccess.thecvf.com/content/ICCV2023W/DFAD/papers/Saha_Undercover_Deepfakes_Detecting_Fake_Segments_in_Videos_ICCVW_2023_paper.pdf) · [💻 Code](https://github.com/sanjaysaha1311/temporal-deepfake-segmentation)
- ![ACM MM 2023](https://img.shields.io/badge/ACM%20MM-2023-1f6feb?style=flat-square) **Locate and Verify: A Two-Stream Network for Improved Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2309.11131) · [💻 Code](https://github.com/sccsok/Locate-and-Verify)
- ![CVPR 2023](https://img.shields.io/badge/CVPR-2023-1f6feb?style=flat-square) **Hierarchical Fine-Grained Image Forgery Detection and Localization** · [📄 Paper](https://arxiv.org/abs/2303.17111) · [💻 Code](https://github.com/CHELSEA234/HiFi_IFDL)
- ![TCSVT 2023](https://img.shields.io/badge/TCSVT-2023-2e8b57?style=flat-square) **Audio-Visual Temporal Forgery Detection Using Embedding-Level Fusion and Multi-Dimensional Contrastive Loss** · [📄 Paper](https://doi.org/10.1109/tcsvt.2023.3326694) `Audio-Visual`
- ![DICTA 2022](https://img.shields.io/badge/DICTA-2022-7b61b8?style=flat-square) **Do You Really Mean That? Content Driven Audio-Visual Deepfake Dataset and Multimodal Method for Temporal Forgery Localization** · [📄 Paper](https://arxiv.org/abs/2204.06228) · [💻 Code](https://github.com/ControlNet/LAV-DF)
- ![CVPR 2020](https://img.shields.io/badge/CVPR-2020-1f6feb?style=flat-square) **On the Detection of Digital Face Manipulation** · [📄 Paper](https://arxiv.org/abs/1910.01717) · [💻 Code](https://github.com/JStehouwer/FFD_CVPR2020)

<p align="right"><a href="#readme-top">⬆ back to top</a></p>

---

## 🎙️ Multi-modal Detection

### Audio-Visual: Unimodal Ensemble

- ![ACM MM 2025](https://img.shields.io/badge/ACM%20MM-2025-1f6feb?style=flat-square) **KLASSify to Verify: Audio-Visual Deepfake Detection Using SSL-based Audio and Handcrafted Visual Features** · [📄 Paper](https://arxiv.org/pdf/2508.07337)
- ![ACM MM 2025](https://img.shields.io/badge/ACM%20MM-2025-1f6feb?style=flat-square) **Pindrop it! Audio and Visual Deepfake Countermeasures for Robust Detection and Fine Grained-Localization** · [📄 Paper](https://arxiv.org/pdf/2508.08141)
- ![Applied Soft Computing 2023](https://img.shields.io/badge/Applied%20Soft%20Computing-2023-2e8b57?style=flat-square) **AVFakeNet: A unified end-to-end Dense Swin  deep learning model for audio-visual​ deepfakes detection** · [📄 Paper](https://www.sciencedirect.com/science/article/abs/pii/S1568494623001424)
- ![APSIPA ASC 2022](https://img.shields.io/badge/APSIPA%20ASC-2022-7b61b8?style=flat-square) **Multimodal Forgery Detection Using Ensemble Learning** · [📄 Paper](https://ieeexplore.ieee.org/document/9980255)

### Audio-Visual: Feature Fusion

- ![BMVC 2026](https://img.shields.io/badge/BMVC-2026-7b61b8?style=flat-square) 🔥 **DF-MoE: Generalizable Deepfake Detection via Multimodal Sparse Mixture-of-Experts** · [📄 Paper](https://arxiv.org/abs/2608.23363) · [💻 Code](https://github.com/vladhondru25/DF-MoE)
- ![ICASSP 2026](https://img.shields.io/badge/ICASSP-2026-7b61b8?style=flat-square) 🔥 **MSCT: Differential Cross-Modal Attention for Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2604.07741)
- ![TIFS 2026](https://img.shields.io/badge/TIFS-2026-2e8b57?style=flat-square) 🔥 **Towards Generalizable Deepfake Detection via Forgery-aware Audio-Visual Adaptation: A Variational Bayesian Approach** · [📄 Paper](https://arxiv.org/html/2511.19080v1)
- ![TIFS 2026](https://img.shields.io/badge/TIFS-2026-2e8b57?style=flat-square) 🔥 **FauForensics: Boosting Audio-Visual Deepfake Detection with Facial Action Units** · [📄 Paper](https://arxiv.org/abs/2505.08294)
- ![ACM MM 2025](https://img.shields.io/badge/ACM%20MM-2025-1f6feb?style=flat-square) **HOLA: Enhancing Audio-visual Deepfake Detection via Hierarchical Contextual Aggregations and Efficient Pre-training** · [📄 Paper](https://arxiv.org/abs/2507.22781)
- ![AAAI 2025](https://img.shields.io/badge/AAAI-2025-1f6feb?style=flat-square) **Multi-modal Deepfake Detection via Multi-task Audio-Visual Prompt Learning** · [📄 Paper](https://ojs.aaai.org/index.php/AAAI/article/view/32042)
- ![ICMR 2025](https://img.shields.io/badge/ICMR-2025-7b61b8?style=flat-square) **Multiscale Adaptive Conflict-Balancing Model For Multimedia Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2505.12966)
- ![AAAI 2025](https://img.shields.io/badge/AAAI-2025-1f6feb?style=flat-square) **GLCF: A Global-Local Multimodal Coherence Analysis Framework for Talking Face Generation Detection** · [📄 Paper](https://ojs.aaai.org/index.php/AAAI/article/view/31982)
- ![ACM MM 2024](https://img.shields.io/badge/ACM%20MM-2024-1f6feb?style=flat-square) **FRADE: Forgery-aware Audio-distilled Multimodal Learning for Deepfake Detection** · [📄 Paper](https://dl.acm.org/doi/abs/10.1145/3664647.3681672)
- ![IJCB 2024](https://img.shields.io/badge/IJCB-2024-7b61b8?style=flat-square) **Contextual Cross-Modal Attention for Audio-Visual Deepfake Detection and Localization** · [📄 Paper](https://arxiv.org/abs/2408.01532v1) · [💻 Code](https://github.com/vcbsl/audio-visual-deepfake)
- ![SPL 2024](https://img.shields.io/badge/SPL-2024-2e8b57?style=flat-square) **AVT2-DWF: Improving Deepfake Detection with Audio-Visual Fusion and Dynamic Weighting Strategies** · [📄 Paper](https://arxiv.org/abs/2403.14974)
- ![ICASSP 2024](https://img.shields.io/badge/ICASSP-2024-7b61b8?style=flat-square) **Cross-Modality and Within-Modality Regularization for Audio-Visual DeepFake Detection** · [📄 Paper](https://arxiv.org/abs/2401.05746) · [💻 Code](https://github.com/Vincent-ZHQ/MRDF)
- ![IJCV 2024](https://img.shields.io/badge/IJCV-2024-2e8b57?style=flat-square) **Fine-Grained Multimodal DeepFake Classification via Heterogeneous Graphs** · [📄 Paper](https://doi.org/10.1007/s11263-024-02128-1) · [💻 Code](https://github.com/yinql1995/Fine-grained-Multimodal-DeepFake-Classification)
- ![URTC 2023](https://img.shields.io/badge/URTC-2023-7b61b8?style=flat-square) **Integrating Audio-Visual Features for Multimodal Deepfake Detection** · [📄 Paper](https://arxiv.org/pdf/2310.03827)
- ![TIFS 2023](https://img.shields.io/badge/TIFS-2023-2e8b57?style=flat-square) **AVoiD-DF: Audio-Visual Joint Learning for Detecting Deepfake** · [📄 Paper](https://ieeexplore.ieee.org/document/10081373)
- ![Signal Process. Image Commun. 2023](https://img.shields.io/badge/Signal%20Process.%20Image%20Commun.-2023-2e8b57?style=flat-square) **Magnifying multimodal forgery clues for Deepfake detection** · [📄 Paper](https://dl.acm.org/doi/abs/10.1016/j.image.2023.117010)
- ![arXiv 2023](https://img.shields.io/badge/arXiv-2023-b31b1b?style=flat-square) **DF-TransFusion: Multimodal Deepfake Detection via Lip-Audio Cross-Attention and Facial Self-Attention** · [📄 Paper](https://arxiv.org/abs/2309.06511)
- ![ICMLA 2023](https://img.shields.io/badge/ICMLA-2023-7b61b8?style=flat-square) **MIS-AVoiDD: Modality Invariant and Specific Representation for Audio-Visual Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2310.02234)
- ![CVPRW 2023](https://img.shields.io/badge/CVPRW-2023-8a8f98?style=flat-square) **Multimodaltrace: Deepfake Detection using Audiovisual Representation Learning** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2023W/WMF/papers/Raza_Multimodaltrace_Deepfake_Detection_Using_Audiovisual_Representation_Learning_CVPRW_2023_paper.pdf)
- ![arXiv 2022](https://img.shields.io/badge/arXiv-2022-b31b1b?style=flat-square) **An Audio-Visual Attention Based Multimodal Network for Fake Talking Face Videos Detection** · [📄 Paper](https://arxiv.org/abs/2203.05178)
- ![ICCV 2021](https://img.shields.io/badge/ICCV-2021-1f6feb?style=flat-square) **Joint Audio-Visual Deepfake Detection** · [📄 Paper](https://openaccess.thecvf.com/content/ICCV2021/papers/Zhou_Joint_Audio-Visual_Deepfake_Detection_ICCV_2021_paper.pdf)

### Audio-Visual: Cross-modal Consistency and Matching

- ![Interspeech 2026](https://img.shields.io/badge/Interspeech-2026-7b61b8?style=flat-square) 🔥 **Physics-Aware Deepfake Detection via Distance-Speech Consistency** · [📄 Paper](https://arxiv.org/abs/2610.18485) · [💻 Code](https://byulharang.github.io/PADD/) `Physics`
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **PVSync: A Unified Lip-Sync Expert for Timing and Articulation** · [📄 Paper](https://arxiv.org/abs/2610.09223)
- ![CVPR Findings 2026](https://img.shields.io/badge/CVPR%20Findings-2026-1f6feb?style=flat-square) 🔥 **ExposeAnyone: Personalized Audio-to-Expression Diffusion Models Are Robust Zero-Shot Face Forgery Detectors** · [📄 Paper](https://arxiv.org/pdf/2601.02359)
- ![CVPR 2026](https://img.shields.io/badge/CVPR-2026-1f6feb?style=flat-square) 🔥 **X-AVDT: Audio-Visual Cross-Attention for Robust Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2603.08483) · [💻 Code](https://github.com/youngseo0526/X-AVDT)
- ![CVPRW 2026](https://img.shields.io/badge/CVPRW-2026-8a8f98?style=flat-square) 🔥 **EMO-BOOST: Emotion-Augmented Audio-Visual Features for Improved Generalization in Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2605.19630)
- ![ICML 2026](https://img.shields.io/badge/ICML-2026-1f6feb?style=flat-square) 🔥 **From Talking to Singing: A New Challenge for Audio-Visual Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2605.27944) `Audio-Visual`
- ![TIFS 2026](https://img.shields.io/badge/TIFS-2026-2e8b57?style=flat-square) 🔥 **Precise Temporal Forgery Localization via Quantified Audio-Visual Asynchrony** · [📄 Paper](https://doi.org/10.1109/TIFS.2026.3683280)
- ![ICASSP 2025](https://img.shields.io/badge/ICASSP-2025-7b61b8?style=flat-square) **Audio-Visual Deepfake Detection With Local Temporal Inconsistencies** · [📄 Paper](https://arxiv.org/pdf/2501.08137)
- ![ACM MM 2025](https://img.shields.io/badge/ACM%20MM-2025-1f6feb?style=flat-square) **Audio-Visual Asynchrony Mitigation: Cross-Modal Alignment and Feature Reconstruction for Deepfake Detection** · [📄 Paper](https://doi.org/10.1145/3746027.3755455)
- ![BMVC 2025](https://img.shields.io/badge/BMVC-2025-7b61b8?style=flat-square) **Unsupervised Multimodal Deepfake Detection Through Explicit Intra-Modal and Cross-Modal Inconsistency Discovery** · [📄 Paper](https://arxiv.org/abs/2311.17088)
- ![BMVC 2024](https://img.shields.io/badge/BMVC-2024-7b61b8?style=flat-square) **Detecting Audio-Visual Deepfakes with Fine-Grained Inconsistencies** · [📄 Paper](https://www.arxiv.org/abs/2408.06753)
- ![arXiv 2024](https://img.shields.io/badge/arXiv-2024-b31b1b?style=flat-square) **DiMoDif: Discourse Modality-information Differentiation for Audio-visual Deepfake Detection and Localization** · [📄 Paper](https://arxiv.org/pdf/2411.10193) · [💻 Code](https://github.com/mever-team/dimodif)
- ![ICME 2024](https://img.shields.io/badge/ICME-2024-7b61b8?style=flat-square) **Explicit Correlation Learning for Generalizable Cross-Modal Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2404.19171) · [💻 Code](https://github.com/ljj898/CMDFD-Dataset-and-Deepfake-Detection)
- ![ICIP 2024](https://img.shields.io/badge/ICIP-2024-7b61b8?style=flat-square) **Statistics-aware Audio-visual Deepfake Detector** · [📄 Paper](https://arxiv.org/pdf/2407.11650)
- ![NeurIPS 2024](https://img.shields.io/badge/NeurIPS-2024-1f6feb?style=flat-square) **Lips Are Lying: Spotting the Temporal Inconsistency between Audio and Visual in Lip-Syncing DeepFakes** · [📄 Paper](https://neurips.cc/virtual/2024/poster/93027) · [💻 Code](https://github.com/AaronComo/LipFD)
- ![TCSVT 2023](https://img.shields.io/badge/TCSVT-2023-2e8b57?style=flat-square) **MCL: Multimodal Contrastive Learning for Deepfake Detection** · [📄 Paper](https://doi.org/10.1109/TCSVT.2023.3312738)
- ![ToMM 2023](https://img.shields.io/badge/ToMM-2023-2e8b57?style=flat-square) **Voice-Face Homogeneity Tells Deepfake** · [📄 Paper](https://dl.acm.org/doi/10.1145/3625231) · [💻 Code](https://github.com/xaCheng1996/MVF)
- ![CVPRW 2023](https://img.shields.io/badge/CVPRW-2023-8a8f98?style=flat-square) **Audio-Visual Person-of-Interest DeepFake Detection** · [📄 Paper](https://arxiv.org/abs/2204.03083) · [💻 Code](https://github.com/grip-unina/poi-forensics)

### Audio-Visual: Self-supervised Representation

- ![CVPR Findings 2026](https://img.shields.io/badge/CVPR%20Findings-2026-1f6feb?style=flat-square) 🔥 **Leave No Stone Unturned: Uncovering Holistic Audio-Visual Intrinsic Coherence for Deepfake Detection** · [📄 Paper](https://arxiv.org/pdf/2603.23960) · [💻 Code](https://github.com/tuffy-studio/HAVIC)
- ![CVPR 2026](https://img.shields.io/badge/CVPR-2026-1f6feb?style=flat-square) 🔥 **Investigating Self-Supervised Representations for Audio-Visual Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2511.17181) · [💻 Code](https://github.com/bit-ml/ssr-dfd)
- ![WACV 2026](https://img.shields.io/badge/WACV-2026-7b61b8?style=flat-square) 🔥 **A-V Representation Learning via Audio Shift Prediction for Multimodal Deepfake Detection and Temporal Localization** · [📄 Paper](https://openaccess.thecvf.com/content/WACV2026/html/Anshul_A-V_Representation_Learning_via_Audio_Shift_Prediction_for_Multimodal_Deepfake_WACV_2026_paper.html)
- ![CVPR 2025](https://img.shields.io/badge/CVPR-2025-1f6feb?style=flat-square) **Circumventing shortcuts in audio-visual deepfake detection datasets with unsupervised learning** · [📄 Paper](https://arxiv.org/abs/2412.00175) · [💻 Code](https://github.com/bit-ml/AVH-Align)
- ![ICCV 2025](https://img.shields.io/badge/ICCV-2025-1f6feb?style=flat-square) **Intra-modal and Cross-modal Synchronization for Audio-visual Deepfake Detection and Temporal Localization** · [📄 Paper](https://openaccess.thecvf.com/content/ICCV2025/html/Anshul_Intra-modal_and_Cross-modal_Synchronization_for_Audio-visual_Deepfake_Detection_and_Temporal_ICCV_2025_paper.html)
- ![CVPR 2024](https://img.shields.io/badge/CVPR-2024-1f6feb?style=flat-square) **AVFF: Audio-Visual Feature Fusion for Video Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2406.02951)
- ![CVPR 2023](https://img.shields.io/badge/CVPR-2023-1f6feb?style=flat-square) **Self-Supervised Video Forensics by Audio-Visual Anomaly Detection** · [📄 Paper](https://arxiv.org/abs/2301.01767) · [💻 Code](https://github.com/cfeng16/audio-visual-forensics)
- ![TCSVT 2023](https://img.shields.io/badge/TCSVT-2023-2e8b57?style=flat-square) **PVASS-MDD: Predictive Visual-audio Alignment Self-supervision for Multimodal Deepfake Detection** · [📄 Paper](https://ieeexplore.ieee.org/document/10233898)

### Text-Visual Manipulation Detection

- ![CVPR 2026](https://img.shields.io/badge/CVPR-2026-1f6feb?style=flat-square) 🔥 **The Coherence Trap: When MLLM-Crafted Narratives Exploit Manipulated Visual Contexts** · [📄 Paper](https://arxiv.org/pdf/2505.17476) · [💻 Code](https://github.com/yczhangSing/AMD)
- ![ACL 2026](https://img.shields.io/badge/ACL-2026-1f6feb?style=flat-square) 🔥 **Cultivating Forensic Reasoning for Generalizable Multimodal Manipulation Detection** · [📄 Paper](https://arxiv.org/pdf/2603.01993) · [💻 Code](https://github.com/YcZhangSing/REFORM)
- ![ICML 2026](https://img.shields.io/badge/ICML-2026-1f6feb?style=flat-square) 🔥 **CORE: Conflict-Oriented Reasoning for General Multimodal Manipulation Detection** · [📄 Paper](https://arxiv.org/abs/2606.03066) · [💻 Code](https://github.com/shen8424/CORE) `Explainable`
- ![ICML 2026](https://img.shields.io/badge/ICML-2026-1f6feb?style=flat-square) 🔥 **OmniVL-Guard: Towards Unified Vision-Language Forgery Detection and Grounding via Balanced RL** · [📄 Paper](https://arxiv.org/abs/2602.10687) · [💻 Code](https://github.com/shen8424/OmniVL-Guard) `Explainable`
- ![ACM MM 2026](https://img.shields.io/badge/ACM%20MM-2026-1f6feb?style=flat-square) 🔥 **Evidence-Grounded Forensic Reasoning for Detecting and Grounding Multi-Modal Media Manipulation** · [📄 Paper](https://doi.org/10.1145/3767308.3835015) `Explainable`
- ![arXiv 2025](https://img.shields.io/badge/arXiv-2025-b31b1b?style=flat-square) **Fine-grained Multiple Supervisory Network for Multi-modal Manipulation Detecting and Grounding** · [📄 Paper](https://arxiv.org/pdf/2508.02479)
- ![arXiv 2025](https://img.shields.io/badge/arXiv-2025-b31b1b?style=flat-square) **M4-BLIP: Advancing Multi-Modal Media Manipulation Detection through Face-Enhanced Local Analysis** · [📄 Paper](https://arxiv.org/pdf/2512.01214)
- ![CVPR 2025](https://img.shields.io/badge/CVPR-2025-1f6feb?style=flat-square) **ASAP: Advancing Semantic Alignment Promotes Multi-Modal Manipulation Detecting and Grounding** · [📄 Paper](https://arxiv.org/pdf/2412.12718) · [💻 Code](https://github.com/CriliasMiller/ASAP)
- ![AAAI 2025](https://img.shields.io/badge/AAAI-2025-1f6feb?style=flat-square) **IDseq: Decoupled and Sequentially Detecting and Grounding Multi-Modal Media Manipulation** · [📄 Paper](https://ojs.aaai.org/index.php/AAAI/article/view/32029)
- ![CVPR 2025](https://img.shields.io/badge/CVPR-2025-1f6feb?style=flat-square) **Unleashing the Potential of Consistency Learning for Detecting and Grounding Multi-Modal Media Manipulation** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2025/html/Li_Unleashing_the_Potential_of_Consistency_Learning_for_Detecting_and_Grounding_CVPR_2025_paper.html) · [💻 Code](https://github.com/liyih/CSCL)
- ![ACM MM 2025](https://img.shields.io/badge/ACM%20MM-2025-1f6feb?style=flat-square) **Beyond Artificial Misalignment: Detecting and Grounding Semantic-Coordinated Multimodal Manipulations** · [📄 Paper](https://arxiv.org/abs/2509.12653) · [💻 Code](https://github.com/shen8424/SAMM-RamDG-CAP)
- ![IJCAI 2025](https://img.shields.io/badge/IJCAI-2025-1f6feb?style=flat-square) **Multimodal Fake News Detection: MFND Dataset and Shallow-Deep Multitask Learning** · [📄 Paper](https://www.ijcai.org/proceedings/2025/891)
- ![TPAMI 2024](https://img.shields.io/badge/TPAMI-2024-2e8b57?style=flat-square) **Detecting and Grounding Multi-Modal Media Manipulation and Beyond** · [📄 Paper](https://arxiv.org/abs/2309.14203) · [💻 Code](https://github.com/rshaojimmy/MultiModal-DeepFake)
- ![ICASSP 2024](https://img.shields.io/badge/ICASSP-2024-7b61b8?style=flat-square) **Exploiting Modality-Specific Features For Multi-Modal Manipulation Detection And Grounding** · [📄 Paper](https://arxiv.org/abs/2309.12657)
- ![IJCV 2024](https://img.shields.io/badge/IJCV-2024-2e8b57?style=flat-square) **Unified Frequency-Assisted Transformer Framework for Detecting and Grounding Multi-Modal Manipulation** · [📄 Paper](https://arxiv.org/abs/2309.09667)
- ![CVPR 2023](https://img.shields.io/badge/CVPR-2023-1f6feb?style=flat-square) **Detecting and Grounding Multi-Modal Media Manipulation** · [📄 Paper](https://arxiv.org/abs/2304.02556) · [💻 Code](https://github.com/rshaojimmy/MultiModal-DeepFake)

<p align="right"><a href="#readme-top">⬆ back to top</a></p>

---

## 🛡️ Proactive Defense

### Watermarking and Fingerprinting

- ![CVPR 2026](https://img.shields.io/badge/CVPR-2026-1f6feb?style=flat-square) 🔥 **All in One: Unifying Deepfake Detection, Tampering Localization, and Source Tracing with a Robust Landmark-Identity Watermark** · [📄 Paper](https://arxiv.org/abs/2602.23523) · [💻 Code](https://github.com/vpsg-research/LIDMark)
- ![CVPR 2026](https://img.shields.io/badge/CVPR-2026-1f6feb?style=flat-square) 🔥 **RecoverMark: Robust Watermarking for Localization and Recovery of Manipulated Faces** · [📄 Paper](https://arxiv.org/abs/2602.20618)
- ![CVPR Findings 2026](https://img.shields.io/badge/CVPR%20Findings-2026-1f6feb?style=flat-square) 🔥 **Watermarking Matters for Deepfake Detection: A Proactive Method for Detecting Forgeries under Conventional Attacks** · [📄 Paper](https://cvpr.thecvf.com/virtual/2026/poster/40675)
- ![TPAMI 2026](https://img.shields.io/badge/TPAMI-2026-2e8b57?style=flat-square) 🔥 **DeepForgeSeal: Latent Space-Driven Semi-Fragile Watermarking for Deepfake Detection Using Multi-Agent Adversarial Reinforcement Learning** · [📄 Paper](https://arxiv.org/pdf/2511.04949)
- ![TIFS 2026](https://img.shields.io/badge/TIFS-2026-2e8b57?style=flat-square) 🔥 **VocaLock: Watermark-Based Detection of Zero-Shot Voice Conversion Manipulation and Timbre Attribution** · [📄 Paper](https://doi.org/10.1109/TIFS.2026.3723197) `Voice`
- ![TPAMI 2026](https://img.shields.io/badge/TPAMI-2026-2e8b57?style=flat-square) 🔥 **SSD: Making Face Forgery Clues Evident Again With Self-Steganographic Detection** · [📄 Paper](https://doi.org/10.1109/tpami.2026.3667180)
- ![TIP 2026](https://img.shields.io/badge/TIP-2026-2e8b57?style=flat-square) 🔥 **Focus on Finding Deepfakes: A Robust Proactive Detection Method Based on Orthogonal Moment Watermarking** · [📄 Paper](https://doi.org/10.1109/TIP.2026.3678069)
- ![TCSVT 2026](https://img.shields.io/badge/TCSVT-2026-2e8b57?style=flat-square) 🔥 **One-Identity-One-Key: Region-Aware Watermark for Proactive Deepfake Detection and Robust Source Tracing** · [📄 Paper](https://doi.org/10.1109/tcsvt.2026.3700633) · [💻 Code](https://github.com/vpsg-research/Segfacemark)
- ![TCSVT 2026](https://img.shields.io/badge/TCSVT-2026-2e8b57?style=flat-square) 🔥 **A Semantic-Guided Watermarking for Portrait Images** · [📄 Paper](https://doi.org/10.1109/tcsvt.2026.3666100)
- ![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-1f6feb?style=flat-square) 🔥 **Face Deepfake-aware Recovery via Semantic-driven Facial Representation-based Watermarking** · [📄 Paper](https://neurips.cc/virtual/2026/poster/152471)
- ![ACM MM 2026](https://img.shields.io/badge/ACM%20MM-2026-1f6feb?style=flat-square) 🔥 **High-Fidelity Face Content Recovery via Tamper-Resilient Versatile Watermarking** · [📄 Paper](https://doi.org/10.1145/3767308.3835208)
- ![ACM MM 2026](https://img.shields.io/badge/ACM%20MM-2026-1f6feb?style=flat-square) 🔥 **LAVA: Layered Audio-Visual Anti-tampering Watermarking for Robust Deepfake Detection and Localization** · [📄 Paper](https://doi.org/10.1145/3767308.3836262) `Audio-Visual`
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **ISCMark: Semantic-Guided Watermarking for Proactive Deepfake Forensics in Image Semantic Communication** · [📄 Paper](https://arxiv.org/abs/2612.36707)
- ![arXiv 2025](https://img.shields.io/badge/arXiv-2025-b31b1b?style=flat-square) **Towards Generalized Proactive Defense against Face Swapping with Contour-Hybrid Watermark** · [📄 Paper](https://arxiv.org/pdf/2505.19081)
- ![SPL 2025](https://img.shields.io/badge/SPL-2025-2e8b57?style=flat-square) **Big Brother is Watching: Proactive Deepfake Detection via Learnable Hidden Face** · [📄 Paper](https://arxiv.org/abs/2504.11309)
- ![ACM MM 2025](https://img.shields.io/badge/ACM%20MM-2025-1f6feb?style=flat-square) **FractalForensics: Proactive Deepfake Detection and Localization via Fractal Watermarks** · [📄 Paper](https://arxiv.org/pdf/2504.09451)
- ![ICML 2025](https://img.shields.io/badge/ICML-2025-1f6feb?style=flat-square) **Robust Secure Swap: Responsible Face Swap With Persons of Interest Redaction and Provenance Traceability** · [📄 Paper](https://proceedings.mlr.press/v267/dai25f.html)
- ![ACM MM 2025](https://img.shields.io/badge/ACM%20MM-2025-1f6feb?style=flat-square) **Proactive Deepfake Detection via Self-Verifiable Semantic Watermarking** · [📄 Paper](https://doi.org/10.1145/3746027.3755587)
- ![ACM MM 2025](https://img.shields.io/badge/ACM%20MM-2025-1f6feb?style=flat-square) **Toward Robust Deepfake Detection: A Proactive Method Based on Watermarking and Knowledge Distillation** · [📄 Paper](https://doi.org/10.1145/3746027.3755621)
- ![ACM MM 2025](https://img.shields.io/badge/ACM%20MM-2025-1f6feb?style=flat-square) **SepVAMark: Deep Separable Visual-Audio Fusion Watermarking for Source Tracing and Deepfake Detection** · [📄 Paper](https://doi.org/10.1145/3746027.3755783) `Audio-Visual`
- ![TCSVT 2025](https://img.shields.io/badge/TCSVT-2025-2e8b57?style=flat-square) **WaveGuard: Robust Deepfake Detection and Source Tracing via Dual-Tree Complex Wavelet and Graph Neural Networks** · [📄 Paper](https://doi.org/10.1109/tcsvt.2025.3628951) · [💻 Code](https://github.com/vpsg-research/WaveGuard)
- ![arXiv 2024](https://img.shields.io/badge/arXiv-2024-b31b1b?style=flat-square) **Facial Features Matter: a Dynamic Watermark based Proactive Deepfake Detection Approach** · [📄 Paper](https://arxiv.org/pdf/2411.14798)
- ![IJCAI 2024](https://img.shields.io/badge/IJCAI-2024-1f6feb?style=flat-square) **Are Watermarks Bugs for Deepfake Detectors? Rethinking Proactive Forensics** · [📄 Paper](https://arxiv.org/abs/2404.17867) · [💻 Code](https://github.com/sh1newu/AdvMark)
- ![TIFS 2024](https://img.shields.io/badge/TIFS-2024-2e8b57?style=flat-square) **Dual Defense: Adversarial, Traceable, and Invisible Robust Watermarking against Face Swapping** · [📄 Paper](https://arxiv.org/abs/2310.16540)
- ![ICML 2024](https://img.shields.io/badge/ICML-2024-1f6feb?style=flat-square) **Proactive Detection of Voice Cloning with Localized Watermarking** · [📄 Paper](https://icml.cc/virtual/2024/poster/34713) · [💻 Code](https://github.com/facebookresearch/audioseal) `Voice`
- ![ACM MM 2024](https://img.shields.io/badge/ACM%20MM-2024-1f6feb?style=flat-square) **LampMark: Proactive Deepfake Detection via Training-Free Landmark Perceptual Watermarks** · [📄 Paper](https://doi.org/10.1145/3664647.3680869) · [💻 Code](https://github.com/wangty1/lampmark)
- ![IJCAI 2024](https://img.shields.io/badge/IJCAI-2024-1f6feb?style=flat-square) **Pluggable Watermarking of Deepfake Models for Deepfake Detection** · [📄 Paper](https://www.ijcai.org/proceedings/2024/37) · [💻 Code](https://github.com/GuaiZao/Pluggable-Watermarking)
- ![CVPR 2023](https://img.shields.io/badge/CVPR-2023-1f6feb?style=flat-square) **MaLP: Manipulation Localization Using a Proactive Scheme** · [📄 Paper](https://arxiv.org/abs/2303.16976) · [💻 Code](https://github.com/vishal3477/pro_loc)
- ![ACM MM 2023](https://img.shields.io/badge/ACM%20MM-2023-1f6feb?style=flat-square) **SepMark: Deep Separable Watermarking for Unified Source Tracing and Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2305.06321) · [💻 Code](https://github.com/sh1newu/SepMark)
- ![arXiv 2023](https://img.shields.io/badge/arXiv-2023-b31b1b?style=flat-square) **Robust Identity Perceptual Watermark Against Deepfake Face Swapping** · [📄 Paper](https://arxiv.org/abs/2311.01357)
- ![ICCV 2023](https://img.shields.io/badge/ICCV-2023-1f6feb?style=flat-square) **The Stable Signature: Rooting Watermarks in Latent Diffusion Models** · [📄 Paper](https://arxiv.org/abs/2303.15435) · [💻 Code](https://github.com/facebookresearch/stable_signature) `General AIGI`
- ![ACM MM 2023](https://img.shields.io/badge/ACM%20MM-2023-1f6feb?style=flat-square) **BiFPro: A Bidirectional Facial-data Protection Framework against DeepFake** · [📄 Paper](https://doi.org/10.1145/3581783.3613752)
- ![ACM MM 2023](https://img.shields.io/badge/ACM%20MM-2023-1f6feb?style=flat-square) **Who is Speaking Actually? Robust and Versatile Speaker Traceability for Voice Conversion** · [📄 Paper](https://doi.org/10.1145/3581783.3612333) `Voice`
- ![WACV 2023](https://img.shields.io/badge/WACV-2023-7b61b8?style=flat-square) **Proactive Deepfake Defence via Identity Watermarking** · [📄 Paper](https://openaccess.thecvf.com/content/WACV2023/html/Zhao_Proactive_Deepfake_Defence_via_Identity_Watermarking_WACV_2023_paper.html)
- ![CVPR 2022](https://img.shields.io/badge/CVPR-2022-1f6feb?style=flat-square) **Proactive Image Manipulation Detection** · [📄 Paper](https://arxiv.org/abs/2203.15880) · [💻 Code](https://github.com/vishal3477/proactive_IMD)
- ![ICLR 2022](https://img.shields.io/badge/ICLR-2022-1f6feb?style=flat-square) **Responsible Disclosure of Generative Models Using Scalable Fingerprinting** · [📄 Paper](https://arxiv.org/abs/2012.08726) · [💻 Code](https://github.com/ningyu1991/ScalableGANFingerprints)

### Disruption and Anti-forgery

- ![ICLR 2027](https://img.shields.io/badge/ICLR-2027-1f6feb?style=flat-square) 🔥 **DiTCloak: Protecting Facial Privacy Against Personalized Text-to-Image Diffusion Transformers via Unlearnable Examples** · [📄 Paper](https://arxiv.org/abs/2612.32968) · [💻 Code](https://github.com/wxldragon/DiTCloak)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **Can Tainted Pixels Expose Deepfake Videos?** · [📄 Paper](https://arxiv.org/pdf/2608.27492)
- ![CVPR Findings 2026](https://img.shields.io/badge/CVPR%20Findings-2026-1f6feb?style=flat-square) 🔥 **Phantom: A Unified Face-Swap Deepfake Protection Framework with Latent and Spatial Constraints** · [📄 Paper](https://arxiv.org/pdf/2606.31703)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **ID-Eraser:ProactiveDefenseAgainstFaceSwappingviaIdentity Perturbation** · [📄 Paper](https://arxiv.org/pdf/2604.21465)
- ![ECCV 2026](https://img.shields.io/badge/ECCV-2026-1f6feb?style=flat-square) 🔥 **FaceArmor: A Universal Facial Image Protection Against Diffusion-Based Manipulations** · [📄 Paper](https://eccv.ecva.net/virtual/2026/poster/5785)
- ![CVPR 2026](https://img.shields.io/badge/CVPR-2026-1f6feb?style=flat-square) 🔥 **No Way To Steal My Face: Proactive Defense Against Identity-Preserving Personalized Generation** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2026/html/Xiong_No_Way_To_Steal_My_Face_Proactive_Defense_Against_Identity-Preserving_CVPR_2026_paper.html) · [💻 Code](https://github.com/OpenAscent-L/IDGuardian)
- ![CVPR 2026](https://img.shields.io/badge/CVPR-2026-1f6feb?style=flat-square) 🔥 **DeepProtect: Proactive Face-Swapping Defense using Identity Blending and Attribute Distortion** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2026/html/Lee_DeepProtect_Proactive_Face-Swapping_Defense_using_Identity_Blending_and_Attribute_Distortion_CVPR_2026_paper.html) · [💻 Code](https://github.com/BACKAI/DeepProtect)
- ![ICLR 2026](https://img.shields.io/badge/ICLR-2026-1f6feb?style=flat-square) 🔥 **DiffVax: Optimization-Free Image Immunization Against Diffusion-Based Editing** · [📄 Paper](https://arxiv.org/abs/2411.17957) · [💻 Code](https://github.com/ozdentarikcan/DiffVax)
- ![AAAI 2026](https://img.shields.io/badge/AAAI-2026-1f6feb?style=flat-square) 🔥 **Anti-Avatar: Protect Against Unauthorized 3D Head Avatar Generation via Dual-Space Divergence** · [📄 Paper](https://ojs.aaai.org/index.php/AAAI/article/view/37744)
- ![AAAI 2026](https://img.shields.io/badge/AAAI-2026-1f6feb?style=flat-square) 🔥 **VoiceCloak: A Multi-Dimensional Defense Framework Against Unauthorized Diffusion-Based Voice Cloning** · [📄 Paper](https://arxiv.org/abs/2505.12332) `Voice`
- ![AAAI 2026](https://img.shields.io/badge/AAAI-2026-1f6feb?style=flat-square) 🔥 **Fragile by Design: On the Limits of Adversarial Defenses in Personalized DreamBooth Generation** · [📄 Paper](https://arxiv.org/abs/2511.10382) · [💻 Code](https://github.com/TrustAI/AntiDB_Purify)
- ![AAAI 2026](https://img.shields.io/badge/AAAI-2026-1f6feb?style=flat-square) 🔥 **Targeted Data Protection for Diffusion Model by Matching Training Trajectory** · [📄 Paper](https://arxiv.org/abs/2512.10433)
- ![AAAI 2026](https://img.shields.io/badge/AAAI-2026-1f6feb?style=flat-square) 🔥 **Visual-Friendly Concept Protection via Selective Adversarial Perturbations** · [📄 Paper](https://arxiv.org/abs/2408.08518)
- ![TIFS 2026](https://img.shields.io/badge/TIFS-2026-2e8b57?style=flat-square) 🔥 **Boosting Active Defense Persistence: A Two-Stage Defense Framework Combining Interruption and Poisoning Against Deepfake** · [📄 Paper](https://arxiv.org/pdf/2508.07795) · [💻 Code](https://github.com/vpsg-research/TSDF)
- ![TIFS 2026](https://img.shields.io/badge/TIFS-2026-2e8b57?style=flat-square) 🔥 **EA-APO: A Universal Proactive Defense Against Facial Manipulation** · [📄 Paper](https://doi.org/10.1109/TIFS.2026.3696574)
- ![TCSVT 2026](https://img.shields.io/badge/TCSVT-2026-2e8b57?style=flat-square) 🔥 **IdentityGuard: Disrupting Both Identity Aggregation and Binding Against Diffusion-Based Personalization** · [📄 Paper](https://doi.org/10.1109/tcsvt.2026.3674137)
- ![TCSVT 2026](https://img.shields.io/badge/TCSVT-2026-2e8b57?style=flat-square) 🔥 **A Meta-Learning-Based Active Defense Scheme Against Deep Facial Forgery Attacks** · [📄 Paper](https://doi.org/10.1109/tcsvt.2026.3685606)
- ![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-1f6feb?style=flat-square) 🔥 **Manifold-Aligned Adversarial Perturbation for Anti-Customization under Diffusion-based Purification** · [📄 Paper](https://neurips.cc/virtual/2026/poster/155861)
- ![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-1f6feb?style=flat-square) 🔥 **My Video Stays Mine: Temporally Consistent Universal Adversarial Perturbations against Video Customization** · [📄 Paper](https://arxiv.org/abs/2607.13336)
- ![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-1f6feb?style=flat-square) 🔥 **MUTE: Multi-Level Alignment Uncoupling Against Talking-Head Exploitation for Voice Protection** · [📄 Paper](https://openreview.net/forum?id=AlHi8J4Z6I) `Voice` `Audio-Visual`
- ![ACM MM 2026](https://img.shields.io/badge/ACM%20MM-2026-1f6feb?style=flat-square) 🔥 **Do Protective Perturbations Really Protect Portrait Privacy under Real-world Image Transformations?** · [📄 Paper](https://doi.org/10.1145/3767308.3836342) · [💻 Code](https://github.com/Richen7418/TIP-RSR)
- ![SMC 2025](https://img.shields.io/badge/SMC-2025-7b61b8?style=flat-square) **Defending Deepfake via Texture Feature Perturbation** · [📄 Paper](https://arxiv.org/pdf/2508.17315)
- ![ICCV 2025](https://img.shields.io/badge/ICCV-2025-1f6feb?style=flat-square) **NullSwap: Proactive Identity Cloaking Against Deepfake Face Swapping** · [📄 Paper](https://arxiv.org/pdf/2503.18678)
- ![arXiv 2025](https://img.shields.io/badge/arXiv-2025-b31b1b?style=flat-square) **FaceSwapGuard: Safeguarding Facial Privacy from DeepFake Threats through Identity Obfuscation** · [📄 Paper](https://arxiv.org/pdf/2502.10801)
- ![TDSC 2025](https://img.shields.io/badge/TDSC-2025-2e8b57?style=flat-square) **Hiding Faces in Plain Sight: Defending DeepFakes by Disrupting Face Detection** · [📄 Paper](https://arxiv.org/pdf/2412.01101) · [💻 Code](https://github.com/OUC-VAS/FacePoison)
- ![TPAMI 2025](https://img.shields.io/badge/TPAMI-2025-2e8b57?style=flat-square) **ID-Guard: A Universal Framework for Combating Facial Manipulation via Breaking Identification** · [📄 Paper](https://arxiv.org/pdf/2409.13349) · [💻 Code](https://github.com/ZOMIN28/ID-Guard)
- ![CVPR 2025](https://img.shields.io/badge/CVPR-2025-1f6feb?style=flat-square) **Silence is Golden: Leveraging Adversarial Examples to Nullify Audio Control in LDM-based Talking-Head Generation** · [📄 Paper](https://arxiv.org/abs/2506.01591) · [💻 Code](https://github.com/yuangan/Silencer)
- ![CVPR 2025](https://img.shields.io/badge/CVPR-2025-1f6feb?style=flat-square) **Edit Away and My Face Will not Stay: Personal Biometric Defense against Malicious Generative Editing** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2025/html/Wang_Edit_Away_and_My_Face_Will_not_Stay_Personal_Biometric_CVPR_2025_paper.html) · [💻 Code](https://github.com/taco-group/FaceLock)
- ![arXiv 2025](https://img.shields.io/badge/arXiv-2025-b31b1b?style=flat-square) **My Face Is Mine, Not Yours: Facial Protection Against Diffusion Model Face Swapping** · [📄 Paper](https://arxiv.org/pdf/2505.15336)
- ![ICCV 2025](https://img.shields.io/badge/ICCV-2025-1f6feb?style=flat-square) **FaceShield: Defending Facial Image against Deepfake Threats** · [📄 Paper](https://arxiv.org/pdf/2412.09921) · [💻 Code](https://github.com/kuai-lab/iccv25_faceshield)
- ![CVPR 2025](https://img.shields.io/badge/CVPR-2025-1f6feb?style=flat-square) **IDProtector: An Adversarial Noise Encoder to Protect Against ID-Preserving Image Generation** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2025/html/Song_IDProtector_An_Adversarial_Noise_Encoder_to_Protect_Against_ID-Preserving_Image_CVPR_2025_paper.html) · [💻 Code](https://github.com/showlab/IDProtector)
- ![ICCV 2025](https://img.shields.io/badge/ICCV-2025-1f6feb?style=flat-square) **Anti-Tamper Protection for Unauthorized Individual Image Generation** · [📄 Paper](https://openaccess.thecvf.com/content/ICCV2025/html/Li_Anti-Tamper_Protection_for_Unauthorized_Individual_Image_Generation_ICCV_2025_paper.html) · [💻 Code](https://github.com/Seeyn/Anti-Tamper-Perturbation)
- ![ICCV 2025](https://img.shields.io/badge/ICCV-2025-1f6feb?style=flat-square) **Towards Robust Defense against Customization via Protective Perturbation Resistant to Diffusion-based Purification** · [📄 Paper](https://openaccess.thecvf.com/content/ICCV2025/html/Yang_Towards_Robust_Defense_against_Customization_via_Protective_Perturbation_Resistant_to_ICCV_2025_paper.html)
- ![AAAI 2025](https://img.shields.io/badge/AAAI-2025-1f6feb?style=flat-square) **MYOPIA: Protecting Face Privacy from Malicious Personalized Text-to-Image Synthesis via Unlearnable Examples** · [📄 Paper](https://ojs.aaai.org/index.php/AAAI/article/view/32075) · [💻 Code](https://github.com/ZhihaoWu95/myopia)
- ![NeurIPS 2025](https://img.shields.io/badge/NeurIPS-2025-1f6feb?style=flat-square) **Perturb a Model, Not an Image: Towards Robust Privacy Protection via Anti-Personalized Diffusion Models** · [📄 Paper](https://openreview.net/forum?id=5XoqKCmkS7) · [💻 Code](https://github.com/KU-VGI/APDM)
- ![ICML 2025](https://img.shields.io/badge/ICML-2025-1f6feb?style=flat-square) **De-AntiFake: Rethinking the Protective Perturbations Against Voice Cloning Attacks** · [📄 Paper](https://proceedings.mlr.press/v267/fan25b.html) · [💻 Code](https://github.com/cyberrrange/de-antifake) `Voice`
- ![NeurIPS 2025](https://img.shields.io/badge/NeurIPS-2025-1f6feb?style=flat-square) **E2E-VGuard: Adversarial Prevention for Production LLM-based End-To-End Speech Synthesis** · [📄 Paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/281e9aa15d152fb9c1dbd99e49579c5c-Abstract-Conference.html) · [💻 Code](https://github.com/wxzyd123/E2E-VGuard) `Voice`
- ![ACM MM 2025](https://img.shields.io/badge/ACM%20MM-2025-1f6feb?style=flat-square) **Latent Diffusion Unlearning: Protecting Against Unauthorized Personalization Through Trajectory Shifted Perturbations** · [📄 Paper](https://doi.org/10.1145/3746027.3755112) · [💻 Code](https://github.com/naresh-ub/unlearnable_samples)
- ![ACM MM 2025](https://img.shields.io/badge/ACM%20MM-2025-1f6feb?style=flat-square) **An h-space Based Adversarial Attack for Protection Against Few-shot Personalization** · [📄 Paper](https://doi.org/10.1145/3746027.3755659)
- ![ACM MM 2025](https://img.shields.io/badge/ACM%20MM-2025-1f6feb?style=flat-square) **SCOL: Style Code Orchestration in Latent Space for Proactive Face-Swapping Defense** · [📄 Paper](https://doi.org/10.1145/3746027.3755344)
- ![ACM MM 2025](https://img.shields.io/badge/ACM%20MM-2025-1f6feb?style=flat-square) **DFPD: Dual-Forgery Proactive Defense against Both Deepfakes and Traditional Image Manipulations** · [📄 Paper](https://doi.org/10.1145/3746027.3755768)
- ![IJCAI 2025](https://img.shields.io/badge/IJCAI-2025-1f6feb?style=flat-square) **Preventing Latent Diffusion Model-Based Image Mimicry via Angle Shifting and Ensemble Learning** · [📄 Paper](https://www.ijcai.org/proceedings/2025/156) · [💻 Code](https://github.com/MinghaoLi01/cosattack)
- ![TIFS 2025](https://img.shields.io/badge/TIFS-2025-2e8b57?style=flat-square) **Robust and Unstigmatized Imperceptible Perturbations for Rendering Face Manipulation Ineffective** · [📄 Paper](https://doi.org/10.1109/TIFS.2025.3592565)
- ![TMM 2025](https://img.shields.io/badge/TMM-2025-2e8b57?style=flat-square) **Preemptive Defense Algorithm Based on Generalizable Black-Box Feedback Regulation Strategy Against Face-Swapping Deepfake Models** · [📄 Paper](https://doi.org/10.1109/tmm.2025.3543059)
- ![TCSVT 2025](https://img.shields.io/badge/TCSVT-2025-2e8b57?style=flat-square) **Compression-Resistant Adversarial Perturbation for Real-World Proactive Defense Against Deepfakes** · [📄 Paper](https://doi.org/10.1109/tcsvt.2025.3626505)
- ![WACVW 2025](https://img.shields.io/badge/WACVW-2025-8a8f98?style=flat-square) **Latent Diffusion Shield - Mitigating Malicious Use of Diffusion Models through Latent Space Adversarial Perturbations** · [📄 Paper](https://openaccess.thecvf.com/content/WACV2025W/SynRDinBAS/html/Phan_Latent_Diffusion_Shield_-_Mitigating_Malicious_Use_of_Diffusion_Models_WACVW_2025_paper.html)
- ![ESWA 2025](https://img.shields.io/badge/ESWA-2025-2e8b57?style=flat-square) **LEAT: Towards Robust Deepfake Disruption in Real-World Scenarios via Latent Ensemble Attack** · [📄 Paper](https://arxiv.org/abs/2307.01520)
- ![TIFS 2024](https://img.shields.io/badge/TIFS-2024-2e8b57?style=flat-square) **DF-RAP: A Robust Adversarial Perturbation for Defending Against Deepfakes in Real-World Social Network Scenarios** · [📄 Paper](https://ieeexplore.ieee.org/document/10458678)
- ![AAAI 2024](https://img.shields.io/badge/AAAI-2024-1f6feb?style=flat-square) **Adversarial Robust Safeguard for Evading Deep Facial Manipulation** · [📄 Paper](https://ojs.aaai.org/index.php/AAAI/article/view/27762)
- ![CVPR 2024](https://img.shields.io/badge/CVPR-2024-1f6feb?style=flat-square) **IDGuard: Robust General Identity-centric POI Proactive Defense Against Face Editing Abuse** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2024/html/Dai_IDGuard_Robust_General_Identity-centric_POI_Proactive_Defense_Against_Face_Editing_CVPR_2024_paper.html)
- ![CVPR 2024](https://img.shields.io/badge/CVPR-2024-1f6feb?style=flat-square) **SimAC: A Simple Anti-Customization Method for Protecting Face Privacy against Text-to-Image Synthesis of Diffusion Models** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2024/html/Wang_SimAC_A_Simple_Anti-Customization_Method_for_Protecting_Face_Privacy_against_CVPR_2024_paper.html) · [💻 Code](https://github.com/somuchtome/SimAC)
- ![CVPR 2024](https://img.shields.io/badge/CVPR-2024-1f6feb?style=flat-square) **Perturbing Attention Gives You More Bang for the Buck: Subtle Imaging Perturbations That Efficiently Fool Customized Diffusion Models** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2024/html/Xu_Perturbing_Attention_Gives_You_More_Bang_for_the_Buck_Subtle_CVPR_2024_paper.html)
- ![CVPR 2024](https://img.shields.io/badge/CVPR-2024-1f6feb?style=flat-square) **Can Protective Perturbation Safeguard Personal Data from Being Exploited by Stable Diffusion?** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2024/html/Zhao_Can_Protective_Perturbation_Safeguard_Personal_Data_from_Being_Exploited_by_CVPR_2024_paper.html) · [💻 Code](https://github.com/ZhengyueZhao/GrIDPure)
- ![TIFS 2024](https://img.shields.io/badge/TIFS-2024-2e8b57?style=flat-square) **Scalable Universal Adversarial Watermark Defending Against Facial Forgery** · [📄 Paper](https://doi.org/10.1109/tifs.2024.3460387)
- ![IJCV 2024](https://img.shields.io/badge/IJCV-2024-2e8b57?style=flat-square) **Anti-Fake Vaccine: Safeguarding Privacy Against Face Swapping via Visual-Semantic Dual Degradation** · [📄 Paper](https://doi.org/10.1007/s11263-024-02259-5)
- ![IJCV 2024](https://img.shields.io/badge/IJCV-2024-2e8b57?style=flat-square) **Multi-teacher Universal Distillation Based on Information Hiding for Defense Against Facial Manipulation** · [📄 Paper](https://doi.org/10.1007/s11263-024-02050-6)
- ![ToMM 2024](https://img.shields.io/badge/ToMM-2024-2e8b57?style=flat-square) **Feature Extraction Matters More: An Effective and Efficient Universal Deepfake Disruptor** · [📄 Paper](https://arxiv.org/abs/2303.00200)
- ![AAAI 2023](https://img.shields.io/badge/AAAI-2023-1f6feb?style=flat-square) **Practical Disruption of Image Translation Deepfake Networks** · [📄 Paper](https://ojs.aaai.org/index.php/AAAI/article/view/26693)
- ![ICCV 2023](https://img.shields.io/badge/ICCV-2023-1f6feb?style=flat-square) **Anti-DreamBooth: Protecting Users from Personalized Text-to-image Synthesis** · [📄 Paper](https://openaccess.thecvf.com/content/ICCV2023/html/Van_Le_Anti-DreamBooth_Protecting_Users_from_Personalized_Text-to-image_Synthesis_ICCV_2023_paper.html) · [💻 Code](https://github.com/VinAIResearch/Anti-DreamBooth)
- ![TIFS 2023](https://img.shields.io/badge/TIFS-2023-2e8b57?style=flat-square) **Information-Containing Adversarial Perturbation for Combating Facial Manipulation Systems** · [📄 Paper](https://doi.org/10.1109/tifs.2023.3262156)
- ![TIFS 2023](https://img.shields.io/badge/TIFS-2023-2e8b57?style=flat-square) **Restricted Black-Box Adversarial Attack Against DeepFake Face Swapping** · [📄 Paper](https://doi.org/10.1109/tifs.2023.3266702)
- ![ECCV 2022](https://img.shields.io/badge/ECCV-2022-1f6feb?style=flat-square) **TAFIM: Targeted Adversarial Attacks against Facial Image Manipulations** · [📄 Paper](https://arxiv.org/abs/2112.09151) · [💻 Code](https://github.com/shivangi-aneja/TAFIM)
- ![AAAI 2022](https://img.shields.io/badge/AAAI-2022-1f6feb?style=flat-square) **CMUA-Watermark: A Cross-Model Universal Adversarial Watermark for Combating Deepfake** · [📄 Paper](https://arxiv.org/pdf/2105.10872) · [💻 Code](https://github.com/VDIGPKU/CMUA-Watermark)
- ![IJCAI 2022](https://img.shields.io/badge/IJCAI-2022-1f6feb?style=flat-square) **Anti-Forgery: Towards a Stealthy and Robust DeepFake Disruption Attack via Adversarial Perceptual-aware Perturbations** · [📄 Paper](https://arxiv.org/abs/2206.00477) · [💻 Code](https://github.com/AbstractTeen/AntiForgery)
- ![AAAI 2021](https://img.shields.io/badge/AAAI-2021-1f6feb?style=flat-square) **Initiative Defense against Facial Manipulation** · [📄 Paper](https://ojs.aaai.org/index.php/AAAI/article/view/16254)
- ![CVPRW 2020](https://img.shields.io/badge/CVPRW-2020-8a8f98?style=flat-square) **Disrupting Deepfakes: Adversarial Attacks Against Conditional Image Translation Networks and Facial Manipulation Systems** · [📄 Paper](https://arxiv.org/abs/2003.01279) · [💻 Code](https://github.com/natanielruiz/disrupting-deepfakes)
- ![WACVW 2020](https://img.shields.io/badge/WACVW-2020-8a8f98?style=flat-square) **Disrupting Image-Translation-Based DeepFake Algorithms with Adversarial Attacks** · [📄 Paper](https://openaccess.thecvf.com/content_WACVW_2020/papers/w4/Yeh_Disrupting_Image-Translation-Based_DeepFake_Algorithms_with_Adversarial_Attacks_WACVW_2020_paper.pdf)

<p align="right"><a href="#readme-top">⬆ back to top</a></p>

---

## ⚖️ Trustworthy Detection

### Adversarial Evasion

- ![AAAI 2026](https://img.shields.io/badge/AAAI-2026-1f6feb?style=flat-square) 🔥 **Uncovering and Mitigating Destructive Multi-Embedding Attacks in Deepfake Proactive Forensics** · [📄 Paper](https://arxiv.org/pdf/2508.17247)
- ![ECCVW 2024](https://img.shields.io/badge/ECCVW-2024-8a8f98?style=flat-square) **Exploring Strengths and Weaknesses of Super-Resolution Attack in Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2410.04205)
- ![AAAI 2024](https://img.shields.io/badge/AAAI-2024-1f6feb?style=flat-square) **TraceEvader: Making DeepFakes More Untraceable via Evading the Forgery Model Attribution** · [📄 Paper](https://ojs.aaai.org/index.php/AAAI/article/view/29973)
- ![ICASSP 2024](https://img.shields.io/badge/ICASSP-2024-7b61b8?style=flat-square) **AdvShadow: Evading DeepFake Detection via Adversarial Shadow Attack** · [📄 Paper](https://ieeexplore.ieee.org/document/10448251/)
- ![IEEE S&P 2024](https://img.shields.io/badge/IEEE%20S%26P-2024-1f6feb?style=flat-square) **AVA: Inconspicuous Attribute Variation-based Adversarial Attack bypassing DeepFake Detection** · [📄 Paper](https://arxiv.org/abs/2312.08675)
- ![ECML PKDD Workshops 2023](https://img.shields.io/badge/ECML%20PKDD%20Workshops-2023-8a8f98?style=flat-square) **Adversarial Magnification to Deceive Deepfake Detection through Super Resolution** · [📄 Paper](https://arxiv.org/pdf/2407.02670) · [💻 Code](https://github.com/davide-coccomini/Adversarial-Magnification-to-Deceive-Deepfake-Detection-through-Super-Resolution)
- ![CVPR 2023](https://img.shields.io/badge/CVPR-2023-1f6feb?style=flat-square) **Evading Forensic Classifiers with Attribute-Conditioned Adversarial Faces** · [📄 Paper](https://arxiv.org/abs/2306.13091) · [💻 Code](https://github.com/koushiksrivats/face_attribute_attack)
- ![arXiv 2023](https://img.shields.io/badge/arXiv-2023-b31b1b?style=flat-square) **Exploring Decision-based Black-box Attacks on Face Forgery Detection** · [📄 Paper](https://arxiv.org/abs/2310.12017)
- ![arXiv 2023](https://img.shields.io/badge/arXiv-2023-b31b1b?style=flat-square) **Turn Fake into Real: Adversarial Head Turn Attacks Against Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2309.01104)
- ![CVPR 2022](https://img.shields.io/badge/CVPR-2022-1f6feb?style=flat-square) **Exploring Frequency Adversarial Attacks for Face Forgery Detection** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2022/papers/Jia_Exploring_Frequency_Adversarial_Attacks_for_Face_Forgery_Detection_CVPR_2022_paper.pdf)
- ![WDCW 2022](https://img.shields.io/badge/WDCW-2022-8a8f98?style=flat-square) **Evaluating Robustness of Sequence-based Deepfake Detector Models by Adversarial Perturbation** · [📄 Paper](https://dl.acm.org/doi/abs/10.1145/3494109.3527194)
- ![ICIP 2021](https://img.shields.io/badge/ICIP-2021-7b61b8?style=flat-square) **Imperceptible Adversarial Examples for Fake Image Detection** · [📄 Paper](https://arxiv.org/abs/2106.01615)
- ![CVPRW 2021](https://img.shields.io/badge/CVPRW-2021-8a8f98?style=flat-square) **Adversarial Threats to DeepFake Detection: A Practical Perspective** · [📄 Paper](https://arxiv.org/abs/2011.09957)
- ![WACV 2021](https://img.shields.io/badge/WACV-2021-7b61b8?style=flat-square) **Adversarial Deepfakes: Evaluating Vulnerability of Deepfake Detectors to Adversarial Examples** · [📄 Paper](https://doi.ieeecomputersociety.org/10.1109/WACV48630.2021.00339) · [💻 Code](https://github.com/paarthneekhara/AdversarialDeepFakes)
- ![CVPRW 2020](https://img.shields.io/badge/CVPRW-2020-8a8f98?style=flat-square) **Evading Deepfake-Image Detectors with White- and Black-Box Attacks** · [📄 Paper](https://arxiv.org/abs/2004.00622)
- ![ECCVW 2020](https://img.shields.io/badge/ECCVW-2020-8a8f98?style=flat-square) **Adversarial Attack on Deepfake Detection Using RL Based Texture Patches** · [📄 Paper](https://link.springer.com/chapter/10.1007/978-3-030-66415-2_14)
- ![IJCNN 2020](https://img.shields.io/badge/IJCNN-2020-7b61b8?style=flat-square) **Adversarial Perturbations Fool Deepfake Detectors** · [📄 Paper](https://arxiv.org/abs/2003.10596) · [💻 Code](https://github.com/ApGa/adversarial_deepfakes)

### Anti-forensics and Trace Removal

- ![AAAI 2024](https://img.shields.io/badge/AAAI-2024-1f6feb?style=flat-square) **Spectrum Translation for Refinement of Image Generation (STIG) Based on Contrastive Learning and Spectral Filter Profile** · [📄 Paper](https://arxiv.org/abs/2403.05093)
- ![WACVW 2024](https://img.shields.io/badge/WACVW-2024-8a8f98?style=flat-square) **On the Vulnerability of DeepFake Detectors to Attacks Generated by Denoising Diffusion Models** · [📄 Paper](https://arxiv.org/abs/2307.05397)
- ![ICCV 2023](https://img.shields.io/badge/ICCV-2023-1f6feb?style=flat-square) **Frequency-aware GAN for Adversarial Manipulation Generation** · [📄 Paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Zhu_Frequency-aware_GAN_for_Adversarial_Manipulation_Generation_ICCV_2023_paper.pdf)
- ![TCSVT 2023](https://img.shields.io/badge/TCSVT-2023-2e8b57?style=flat-square) **Dodging DeepFake Detection via Implicit Spatial-Domain Notch Filtering** · [📄 Paper](https://arxiv.org/abs/2009.09213)
- ![CVPR 2023](https://img.shields.io/badge/CVPR-2023-1f6feb?style=flat-square) **Evading DeepFake Detectors via Adversarial Statistical Consistency** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Hou_Evading_DeepFake_Detectors_via_Adversarial_Statistical_Consistency_CVPR_2023_paper.pdf)
- ![TDSC 2023](https://img.shields.io/badge/TDSC-2023-2e8b57?style=flat-square) **Making DeepFakes More Spurious: Evading Deep Face Forgery Detection via Trace Removal Attack** · [📄 Paper](https://ieeexplore.ieee.org/document/10035845)
- ![TCSVT 2023](https://img.shields.io/badge/TCSVT-2023-2e8b57?style=flat-square) **A Local Perturbation Generation Method for GAN-Generated Face Anti-Forensics** · [📄 Paper](https://doi.org/10.1109/TCSVT.2022.3207310)
- ![CVPR 2022](https://img.shields.io/badge/CVPR-2022-1f6feb?style=flat-square) **Think Twice Before Detecting GAN-generated Fake Images from their Spectral Domain Imprints** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2022/papers/Dong_Think_Twice_Before_Detecting_GAN-Generated_Fake_Images_From_Their_Spectral_CVPR_2022_paper.pdf) · [💻 Code](https://web.comp.polyu.edu.hk/csajaykr/deepdeepfake.htm)
- ![ACM MM 2022](https://img.shields.io/badge/ACM%20MM-2022-1f6feb?style=flat-square) **Defeating DeepFakes via Adversarial Visual Reconstruction** · [📄 Paper](https://dl.acm.org/doi/abs/10.1145/3503161.3547923)
- ![CVPR 2021](https://img.shields.io/badge/CVPR-2021-1f6feb?style=flat-square) **Exploring Adversarial Fake Images on Face Manifold** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2021/papers/Li_Exploring_Adversarial_Fake_Images_on_Face_Manifold_CVPR_2021_paper.pdf) · [💻 Code](https://github.com/ldz666666/Style-atk)
- ![ACM MM 2020](https://img.shields.io/badge/ACM%20MM-2020-1f6feb?style=flat-square) **FakePolisher: Making DeepFakes More Detection-Evasive by Shallow Reconstruction** · [📄 Paper](https://arxiv.org/abs/2006.07533)

### Backdoor Attacks

- ![CVPR 2025](https://img.shields.io/badge/CVPR-2025-1f6feb?style=flat-square) **Where the Devil Hides: Deepfake Detectors Can No Longer Be Trusted** · [📄 Paper](https://arxiv.org/pdf/2505.08255)
- ![ICLR 2024](https://img.shields.io/badge/ICLR-2024-1f6feb?style=flat-square) **Poisoned Forgery Face: Towards Backdoor Attacks on Face Forgery Detection** · [📄 Paper](https://arxiv.org/abs/2402.11473) · [💻 Code](https://github.com/JWLiang007/PFF)
- ![arXiv 2024](https://img.shields.io/badge/arXiv-2024-b31b1b?style=flat-square) **Is It Possible to Backdoor Face Forgery Detection with Natural Triggers?** · [📄 Paper](https://arxiv.org/pdf/2401.00414)
- ![BigDIA 2023](https://img.shields.io/badge/BigDIA-2023-7b61b8?style=flat-square) **Real is not True: Backdoor Attacks Against Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2403.06610)

### Robustness Defenses

- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **Deepfake detectors are DUMB: A benchmark to assess adversarial training robustness under transferability constraints** · [📄 Paper](https://arxiv.org/pdf/2601.05986)
- ![IJCV 2026](https://img.shields.io/badge/IJCV-2026-2e8b57?style=flat-square) 🔥 **UMCL: Unimodal-generated Multimodal Contrastive Learning for Cross-compression-rate Deepfake Detection** · [📄 Paper](https://doi.org/10.1007/s11263-025-02606-0)
- ![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-1f6feb?style=flat-square) 🔥 **Exposing and Mitigating Temporal Attack in Deepfake Video Detection** · [📄 Paper](https://arxiv.org/abs/2605.07398)
- ![WACV 2024](https://img.shields.io/badge/WACV-2024-7b61b8?style=flat-square) **D4: Detection of Adversarial Diffusion Deepfakes Using Disjoint Ensembles** · [📄 Paper](https://openaccess.thecvf.com/content/WACV2024/papers/Hooda_D4_Detection_of_Adversarial_Diffusion_Deepfakes_Using_Disjoint_Ensembles_WACV_2024_paper.pdf)
- ![ICMM 2024](https://img.shields.io/badge/ICMM-2024-7b61b8?style=flat-square) **Adversarially Robust Deepfake Detection via Adversarial Feature Similarity Learning** · [📄 Paper](https://arxiv.org/abs/2403.08806)
- ![TMLR 2024](https://img.shields.io/badge/TMLR-2024-2e8b57?style=flat-square) **XAI-Based Detection of Adversarial Attacks on Deepfake Detectors** · [📄 Paper](https://arxiv.org/abs/2403.02955) · [💻 Code](https://github.com/razla/XAI-Based-Detection-of-Adversarial-Attacks-on-Deepfake-Detectors)
- ![TIP 2024](https://img.shields.io/badge/TIP-2024-2e8b57?style=flat-square) **Inspector for Face Forgery Detection: Defending Against Adversarial Attacks From Coarse to Fine** · [📄 Paper](https://doi.org/10.1109/TIP.2024.3434388) · [💻 Code](https://github.com/xarryon/Inspector)
- ![TMM 2024](https://img.shields.io/badge/TMM-2024-2e8b57?style=flat-square) **Deepfake Detection Fighting Against Noisy Label Attack** · [📄 Paper](https://doi.org/10.1109/tmm.2024.3385286)
- ![ICCV 2023](https://img.shields.io/badge/ICCV-2023-1f6feb?style=flat-square) **Quality-Agnostic Deepfake Detection with Intra-model Collaborative Learning** · [📄 Paper](https://openaccess.thecvf.com/content/ICCV2023/html/Le_Quality-Agnostic_Deepfake_Detection_with_Intra-model_Collaborative_Learning_ICCV_2023_paper.html) · [💻 Code](https://github.com/Leminhbinh0209/QAD)
- ![TMM 2023](https://img.shields.io/badge/TMM-2023-2e8b57?style=flat-square) **Pixel Bleach Network for Detecting Face Forgery Under Compression** · [📄 Paper](https://doi.org/10.1109/tmm.2023.3301242)
- ![TMM 2023](https://img.shields.io/badge/TMM-2023-2e8b57?style=flat-square) **Anti-Compression Contrastive Facial Forgery Detection** · [📄 Paper](https://doi.org/10.1109/tmm.2023.3347103)
- ![TCSVT 2023](https://img.shields.io/badge/TCSVT-2023-2e8b57?style=flat-square) **FAMM: Facial Muscle Motions for Detecting Compressed Deepfake Videos Over Social Networks** · [📄 Paper](https://doi.org/10.1109/tcsvt.2023.3278310)
- ![SSCI 2022](https://img.shields.io/badge/SSCI-2022-7b61b8?style=flat-square) **Adversarially Robust Deepfake Video Detection** · [📄 Paper](https://ieeexplore.ieee.org/document/10022079/)
- ![JEI 2021](https://img.shields.io/badge/JEI-2021-2e8b57?style=flat-square) **EnsembleDet: ensembling against adversarial attack on deepfake detection** · [📄 Paper](https://doi.org/10.1117/1.JEI.30.6.063030)
- ![arXiv 2021](https://img.shields.io/badge/arXiv-2021-b31b1b?style=flat-square) **Adversarially robust deepfake media detection using fused convolutional neural network predictions** · [📄 Paper](https://arxiv.org/abs/2102.05950)

### Efficiency

- ![ECCV 2026](https://img.shields.io/badge/ECCV-2026-1f6feb?style=flat-square) 🔥 **R2M: Real-Aware Residual Model Merging for Robust and Generalizable Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2509.24367)
- ![arXiv 2025](https://img.shields.io/badge/arXiv-2025-b31b1b?style=flat-square) **WhenDeepfake Detection Meets Graph Neural Network: a Unified and Lightweight Learning Framework** · [📄 Paper](https://arxiv.org/pdf/2508.05526)
- ![SMC 2025](https://img.shields.io/badge/SMC-2025-7b61b8?style=flat-square) **Uncovering Critical Features for Deepfake Detection through the Lottery Ticket Hypothesis** · [📄 Paper](https://arxiv.org/pdf/2507.15636)
- ![arXiv 2024](https://img.shields.io/badge/arXiv-2024-b31b1b?style=flat-square) **Real-Time Deepfake Detection in the Real-World** · [📄 Paper](https://arxiv.org/abs/2406.09398)
- ![CVPR DFAD Workshop 2024](https://img.shields.io/badge/CVPR%20DFAD%20Workshop-2024-8a8f98?style=flat-square) **Faster than lies: Real-time deepfake detection using binary neural networks** · [📄 Paper](https://arxiv.org/abs/2406.04932) · [💻 Code](https://github.com/fedeloper/binary_deepfake_detection)
- ![TCSVT 2023](https://img.shields.io/badge/TCSVT-2023-2e8b57?style=flat-square) **LDFnet: Lightweight Dynamic Fusion Network for Face Forgery Detection by Integrating Local Artifacts and Global Texture Information** · [📄 Paper](https://doi.org/10.1109/tcsvt.2023.3289147)

### Fairness and Privacy

- ![CVPR 2026](https://img.shields.io/badge/CVPR-2026-1f6feb?style=flat-square) 🔥 **Decoupling Bias, Aligning Distributions: Synergistic Fairness Optimization for Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2511.10150) · [💻 Code](https://github.com/ywh1093/Fairness-Optimization)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **FYC: FPR-Disparity Weight Perturbation and Youden Calibration for Fair Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2610.37882)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **Intersectional Invariant Learning for Fair Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2610.37881)
- ![ICCV 2025](https://img.shields.io/badge/ICCV-2025-1f6feb?style=flat-square) **Open-Unfairness Adversarial Mitigation for Generalized Deepfake Detection** · [📄 Paper](https://openaccess.thecvf.com/content/ICCV2025/html/Li_Open-Unfairness_Adversarial_Mitigation_for_Generalized_Deepfake_Detection_ICCV_2025_paper.html)
- ![CVPR 2025](https://img.shields.io/badge/CVPR-2025-1f6feb?style=flat-square) **AI-Face: A Million-Scale Demographically Annotated AI-Generated Face Dataset and Fairness Benchmark** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2025/html/Lin_AI-Face_A_Million-Scale_Demographically_Annotated_AI-Generated_Face_Dataset_and_Fairness_CVPR_2025_paper.html) · [💻 Code](https://github.com/Purdue-M2/AI-Face-FairnessBench)
- ![AAAI 2025](https://img.shields.io/badge/AAAI-2025-1f6feb?style=flat-square) **Thinking Racial Bias in Fair Forgery Detection: Models, Datasets and Evaluations** · [📄 Paper](https://ojs.aaai.org/index.php/AAAI/article/view/32572)
- ![NeurIPS 2025](https://img.shields.io/badge/NeurIPS-2025-1f6feb?style=flat-square) **Fair Deepfake Detectors Can Generalize** · [📄 Paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/4bd8c35573f0a011d84f5bf5c6c887f0-Abstract-Conference.html) · [💻 Code](https://github.com/iLearn-Lab/NeurIPS25-DAID)
- ![ACM MM 2025](https://img.shields.io/badge/ACM%20MM-2025-1f6feb?style=flat-square) **Rethinking Individual Fairness in Deepfake Detection** · [📄 Paper](https://doi.org/10.1145/3746027.3755244) · [💻 Code](https://github.com/Purdue-M2/Individual-Fairness-Deepfake-Detection)
- ![CVPR 2024](https://img.shields.io/badge/CVPR-2024-1f6feb?style=flat-square) **Preserving Fairness Generalization in Deepfake Detection** · [📄 Paper](https://arxiv.org/abs/2402.17229) · [💻 Code](https://github.com/Purdue-M2/Fairness-Generalization)
- ![arXiv 2024](https://img.shields.io/badge/arXiv-2024-b31b1b?style=flat-square) **Federated Face Forgery Detection Learning with Personalized Representation** · [📄 Paper](https://arxiv.org/html/2406.11145v1)
- ![WACV 2024](https://img.shields.io/badge/WACV-2024-7b61b8?style=flat-square) **Improving Fairness in Deepfake Detection** · [📄 Paper](https://openaccess.thecvf.com/content/WACV2024/html/Ju_Improving_Fairness_in_Deepfake_Detection_WACV_2024_paper.html)
- ![TIFS 2023](https://img.shields.io/badge/TIFS-2023-2e8b57?style=flat-square) **FedForgery: generalized face forgery detection with residual federated learning** · [📄 Paper](https://arxiv.org/abs/2210.09563) · [💻 Code](https://github.com/GANG370/FedForgery)
- ![MMSP 2022](https://img.shields.io/badge/MMSP-2022-7b61b8?style=flat-square) **Deepfake Detection with Data Privacy Protection** · [📄 Paper](https://ieeexplore.ieee.org/document/9949458)

<p align="right"><a href="#readme-top">⬆ back to top</a></p>

---

## 🎬 Beyond Human-centric: General AI-generated Video Detection

> **Scope note.** This supplementary section collects detection, localization and attribution work on AI-generated videos in general (scenes, objects, animation and people), where human data is less than about half of the evaluation. Work whose evaluation is mostly on people stays in the main sections above. Entries here are not counted in the paper total or in *At a Glance*. We list published papers, plus a few widely used baselines. (36 papers)

- ![ICLR 2027](https://img.shields.io/badge/ICLR-2027-1f6feb?style=flat-square) 🔥 **Attention Meets Artifacts: Bi-level Temporal Re-Alignment for AIGV Detection** · [📄 Paper](https://arxiv.org/abs/2612.34654)
- ![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-1f6feb?style=flat-square) 🔥 **Video Forensic Self-Descriptions: Leveraging Temporally Distributed Forensic Microstructures for Zero-Shot Detection of AI-Generated Videos** · [📄 Paper](https://neurips.cc/virtual/2026/oral/149485)
- ![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-1f6feb?style=flat-square) 🔥 **BusterX: MLLM-Powered AI-Generated Video Forgery Detection and Explanation** · [📄 Paper](https://arxiv.org/abs/2505.12620) · [💻 Code](https://github.com/l8cv/BusterX)
- ![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-1f6feb?style=flat-square) 🔥 **FakeParts: a New Family of AI-Generated Video Forgeries** · [📄 Paper](https://arxiv.org/abs/2508.21052) · [💻 Code](https://github.com/hi-paris/FakeParts)
- ![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-1f6feb?style=flat-square) 🔥 **MixForensics: Blend Before You Encode for Generalizable AI-Generated Video Detection** · [📄 Paper](https://neurips.cc/virtual/2026/poster/154656)
- ![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-1f6feb?style=flat-square) 🔥 **Rethinking the Readout: Unlocking Video Backbones for AI-Generated Video Detection** · [📄 Paper](https://arxiv.org/abs/2607.15321) · [💻 Code](https://github.com/manic-cui/Rethinking-the-readout)
- ![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-1f6feb?style=flat-square) 🔥 **Temporal Slice Learning for AI-Generated Video Detection with 400× Fewer FLOPs** · [📄 Paper](https://neurips.cc/virtual/2026/poster/154604)
- ![ECCV 2026](https://img.shields.io/badge/ECCV-2026-1f6feb?style=flat-square) 🔥 **SafeGuard: A Multi-Agent Perception-Reasoning Framework for Social-Risk AI-Generated Video Detection** · [📄 Paper](https://arxiv.org/abs/2607.03069)
- ![ECCV 2026](https://img.shields.io/badge/ECCV-2026-1f6feb?style=flat-square) 🔥 **SPLIT: Training-Free AI-Generated and Partially Edited Video Detection via Spatial Patch-Level Incoherence and Temporal Roughness** · [📄 Paper](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/12184.pdf) · [💻 Code](https://github.com/mldljyh/SPLIT)
- ![ICML 2026](https://img.shields.io/badge/ICML-2026-1f6feb?style=flat-square) 🔥 **VideoVeritas: AI-Generated Video Detection via Perception Pretext Reinforcement Learning** · [📄 Paper](https://arxiv.org/abs/2602.08828)
- ![ICML 2026](https://img.shields.io/badge/ICML-2026-1f6feb?style=flat-square) 🔥 **Hermes: An Evidence-Driven Agentic Framework for Trustworthy and Explainable AI-Generated Video Detection** · [📄 Paper](https://proceedings.mlr.press/v306/li26be.html)
- ![ICML 2026](https://img.shields.io/badge/ICML-2026-1f6feb?style=flat-square) 🔥 **Real Data Lies: Unveiling and Closing the Quality Shortcut in Generalizable AI-Generated Video Detection** · [📄 Paper](https://proceedings.mlr.press/v306/fang26s.html) · [💻 Code](https://github.com/Umbreller-F/Real-Data-Lies)
- ![ICML 2026](https://img.shields.io/badge/ICML-2026-1f6feb?style=flat-square) 🔥 **Beyond Pixels: Mining Compressed Domain Artifacts for Efficient AI-Generated Video Detection** · [📄 Paper](https://proceedings.mlr.press/v306/zhu26ap.html)
- ![CVPR 2026](https://img.shields.io/badge/CVPR-2026-1f6feb?style=flat-square) 🔥 **Skyra: AI-Generated Video Detection via Grounded Artifact Reasoning** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2026/html/Li_Skyra_AI-Generated_Video_Detection_via_Grounded_Artifact_Reasoning_CVPR_2026_paper.html) · [💻 Code](https://github.com/JoeLeelyf/Skyra)
- ![CVPR 2026](https://img.shields.io/badge/CVPR-2026-1f6feb?style=flat-square) 🔥 **CoCoVideo: The High-Quality Commercial-Model-Based Contrastive Benchmark for AI-Generated Video Detection** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2026/html/Feng_CoCoVideo_The_High-Quality_Commercial-Model-Based_Contrastive_Benchmark_for_AI-Generated_Video_Detection_CVPR_2026_paper.html) · [💻 Code](https://github.com/DonoToT/CoCoVideo)
- ![CVPR 2026](https://img.shields.io/badge/CVPR-2026-1f6feb?style=flat-square) 🔥 **Your One-Stop Solution for AI-Generated Video Detection** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2026/html/Ma_Your_One-Stop_Solution_for_AI-Generated_Video_Detection_CVPR_2026_paper.html)
- ![CVPR 2026](https://img.shields.io/badge/CVPR-2026-1f6feb?style=flat-square) 🔥 **Training-free Detection of Generated Videos via Spatial-Temporal Likelihoods** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2026/html/Hayun_Training-free_Detection_of_Generated_Videos_via_Spatial-Temporal_Likelihoods_CVPR_2026_paper.html) · [💻 Code](https://github.com/OmerBenHayun/STALL)
- ![CVPR 2026](https://img.shields.io/badge/CVPR-2026-1f6feb?style=flat-square) 🔥 **SWIFT: Sliding Window Reconstruction for Few-Shot Training-Free Generated Video Attribution** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_SWIFT_Sliding_Window_Reconstruction_for_Few-Shot_Training-Free_Generated_Video_Attribution_CVPR_2026_paper.html) · [💻 Code](https://github.com/wangchao0708/SWIFT)
- ![CVPR 2026](https://img.shields.io/badge/CVPR-2026-1f6feb?style=flat-square) 🔥 **FVBench: Benchmarking Deepfake Video Detection Capability of Large Multimodal Models** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_FVBench_Benchmarking_Deepfake_Video_Detection_Capability_of_Large_Multimodal_Models_CVPR_2026_paper.html)
- ![CVPR 2026](https://img.shields.io/badge/CVPR-2026-1f6feb?style=flat-square) 🔥 **VMD-FACT: A New Video Dataset and MLLM-based method for Detecting Realistic AI-Generated Video Misinformation** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_VMD-FACT_A_New_Video_Dataset_and_MLLM-based_method_for_Detecting_CVPR_2026_paper.html)
- ![ICLR 2026](https://img.shields.io/badge/ICLR-2026-1f6feb?style=flat-square) 🔥 **VidGuard-R1: AI-Generated Video Detection and Explanation via Reasoning MLLMs and RL** · [📄 Paper](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b00ef390dcd5f147fd7c5c2bb35f09be-Abstract-Conference.html)
- ![ICLR 2026](https://img.shields.io/badge/ICLR-2026-1f6feb?style=flat-square) 🔥 **Preserving Forgery Artifacts: AI-Generated Video Detection at Native Scale** · [📄 Paper](https://openreview.net/forum?id=XD43lfRCg6)
- ![AAAI 2026](https://img.shields.io/badge/AAAI-2026-1f6feb?style=flat-square) 🔥 **GenVidBench: A 6-Million Benchmark for AI-Generated Video Detection** · [📄 Paper](https://ojs.aaai.org/index.php/AAAI/article/view/38587) · [💻 Code](https://github.com/genvidbench/GenVidBench)
- ![ACL Findings 2026](https://img.shields.io/badge/ACL%20Findings-2026-1f6feb?style=flat-square) 🔥 **Detecting AI-Generated Video: A Vision-Language Dual-View Survey** · [📄 Paper](https://aclanthology.org/2026.findings-acl.1613/)
- ![WACV 2026](https://img.shields.io/badge/WACV-2026-7b61b8?style=flat-square) 🔥 **SVD-Det: A Lightweight Framework for Video Forgery Detection Using Semantic and Visual Defect Cues** · [📄 Paper](https://wacv.thecvf.com/virtual/2026/poster/925)
- ![arXiv 2026](https://img.shields.io/badge/arXiv-2026-b31b1b?style=flat-square) 🔥 **Antiphony: A Dual-Process Agent for Deepfake Video Detection with Real-Video Calibration** · [📄 Paper](https://arxiv.org/abs/2611.29999)
- ![NeurIPS 2025](https://img.shields.io/badge/NeurIPS-2025-1f6feb?style=flat-square) **Physics-Driven Spatiotemporal Modeling for AI-Generated Video Detection** · [📄 Paper](https://arxiv.org/abs/2510.08073) · [💻 Code](https://github.com/ZSHsh98/NSG-VD)
- ![NeurIPS 2025](https://img.shields.io/badge/NeurIPS-2025-1f6feb?style=flat-square) **AI-Generated Video Detection via Perceptual Straightening** · [📄 Paper](https://arxiv.org/abs/2507.00583) · [💻 Code](https://github.com/ChristianInterno/ReStraV)
- ![NeurIPS 2025](https://img.shields.io/badge/NeurIPS-2025-1f6feb?style=flat-square) **Seeing What Matters: Generalizable AI-generated Video Detection with Forensic-Oriented Augmentation** · [📄 Paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/25e92e33ac8c35fd49f394c37f21b6da-Abstract-Conference.html) · [💻 Code](https://github.com/grip-unina/WaveRep-SyntheticVideoDetection)
- ![ICCV 2025](https://img.shields.io/badge/ICCV-2025-1f6feb?style=flat-square) **D3: Training-Free AI-Generated Video Detection Using Second-Order Features** · [📄 Paper](https://openaccess.thecvf.com/content/ICCV2025/html/Zheng_D3_Training-Free_AI-Generated_Video_Detection_Using_Second-Order_Features_ICCV_2025_paper.html) · [💻 Code](https://github.com/Zig-HS/D3)
- ![ACM MM 2025](https://img.shields.io/badge/ACM%20MM-2025-1f6feb?style=flat-square) **AEGIS: Authenticity Evaluation Benchmark for AI-Generated Video Sequences** · [📄 Paper](https://arxiv.org/abs/2508.10771)
- ![NeurIPS 2024](https://img.shields.io/badge/NeurIPS-2024-1f6feb?style=flat-square) **On Learning Multi-Modal Forgery Representation for Diffusion Generated Video Detection** · [📄 Paper](https://arxiv.org/abs/2410.23623) · [💻 Code](https://github.com/SparkleXFantasy/MM-Det)
- ![CVPRW 2024](https://img.shields.io/badge/CVPRW-2024-8a8f98?style=flat-square) **Beyond Deepfake Images: Detecting AI-Generated Videos** · [📄 Paper](https://openaccess.thecvf.com/content/CVPR2024W/WMF/papers/Vahdati_Beyond_Deepfake_Images_Detecting_AI-Generated_Videos_CVPRW_2024_paper.pdf)
- ![CVPRW 2024](https://img.shields.io/badge/CVPRW-2024-8a8f98?style=flat-square) **Turns Out I'm Not Real: Towards Robust Detection of AI-Generated Videos** · [📄 Paper](https://arxiv.org/abs/2406.09601)
- ![PRCV 2024](https://img.shields.io/badge/PRCV-2024-7b61b8?style=flat-square) **AI-Generated Video Detection via Spatio-Temporal Anomaly Learning** · [📄 Paper](https://arxiv.org/abs/2403.16638)
- ![arXiv 2024](https://img.shields.io/badge/arXiv-2024-b31b1b?style=flat-square) **DeMamba: AI-Generated Video Detection on Million-Scale GenVideo Benchmark** · [📄 Paper](https://arxiv.org/abs/2405.19707) · [💻 Code](https://github.com/chenhaoxing/DeMamba)
- ![arXiv 2024](https://img.shields.io/badge/arXiv-2024-b31b1b?style=flat-square) **Detecting AI-Generated Video via Frame Consistency** · [📄 Paper](https://arxiv.org/abs/2402.02085)

---

## 📝 Citation

If you find our survey helpful in your research, please consider citing it 😺

```bibtex
@article{liu2024_deepfakesurvey,
    title={Evolving from Single-modal to Multi-modal Facial Deepfake Detection: Progress and Challenges},
    author={Liu, Ping and Tao, Qiqi and Zhou, Joey Tianyi},
    journal={arXiv preprint arXiv:2406.06965},
    year={2024}
}
```

## 🤝 Contributing

Missing a paper, or found a wrong venue or link? Open an issue or a pull request, or email us at `pingl@unr.edu`, `tao.qiqi@outlook.com`, or `zhouty@cfar.a-star.edu.sg`. For a new entry, please give the venue and year, the title, and the paper link, and tell us which section it belongs to.

---

## 📖 Relevant Surveys


### Deepfake/AIGC Generation and Detection
- \[arXiv 2025\] Unmasking Synthetic Realities in Generative Ai: A Comprehensive Review of Adversarially Robust Deepfake Detection Systems [Paper](https://arxiv.org/pdf/2507.21157)
- \[arXiv 2024\] A Timely Survey on Vision Transformer for Deepfake Detection [Paper](https://arxiv.org/abs/2405.08463)
- \[arXiv 2024\] Passive Deepfake Detection Across Multi-Modalities: A Comprehensive Survey [Paper](https://arxiv.org/pdf/2411.17911)
- \[arxiv 2024\] Deepfake Generation and Detection: A Benchmark and Survey [Paper](https://arxiv.org/abs/2403.17881) [Project](https://github.com/flyingby/Awesome-Deepfake-Generation-and-Detection)
- \[arxiv 2024\] Detecting Multimedia Generated by Large AI Models: A Survey [Paper](https://arxiv.org/abs/2402.00045) [Project](https://github.com/Purdue-M2/Detect-LAIM-generated-Multimedia-Survey)
- \[ECAI 2023\] GAN-generated Faces Detection: A Survey and New Perspectives [Paper](https://arxiv.org/abs/2202.07145)
- \[NeurIPS 2023\] DeepfakeBench: A Comprehensive Benchmark of Deepfake Detection [Paper](https://arxiv.org/abs/2307.01426) [Project](https://github.com/SCLBD/DeepfakeBench)
- \[arxiv 2023\] Deepfake detection: A comprehensive study from the reliability perspective [Paper](https://arxiv.org/abs/2211.10881)
- \[IJCV 2022\] Countering Malicious DeepFakes: Survey, Battleground, and Horizon [Paper](https://arxiv.org/abs/2103.00218) [Project](https://www.xujuefei.com/dfsurvey)

### Multi-modal Fact-checking
- \[EMNLP 2023\] Multimodal automated fact-checking: A survey [Paper](https://arxiv.org/abs/2305.13507)

<p align="right"><a href="#readme-top">⬆ back to top</a></p>

## ⭐ Star History

[![Star History Chart](https://api.star-history.com/svg?repos=qiqitao77/Awesome-Comprehensive-Deepfake-Detection&type=Date)](https://star-history.com/#qiqitao77/Awesome-Comprehensive-Deepfake-Detection&Date)
