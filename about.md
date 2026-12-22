---
layout: page
title: About
permalink: /about/
order: 1
---

**2017** - Trained a **GoogLeNet (Inception v1)** CNN on **ImageNet from scratch** using a **4-GPU machine we built in-house at Eurecat**. Had to code the gradients of a **custom self-supervised loss in Caffe**.

**2018** - Wrote blog posts with intuitive explanations of **[Cross-Entropy Loss](https://gombru.github.io/2018/05/23/cross_entropy_loss/)** and **[Ranking Loss](https://gombru.github.io/2019/04/03/ranking_loss/)** that have been cited in tutorials and still receive **~10k views/month**.

**2019** - Attempted to develop **CLIP before CLIP**, but missed the mark because I used only **one random sample in the batch as a negative instead of all the others**.

**2020** - Learned everything about **video and large computing clusters** while advancing the state of the art in video action recognition at Huawei.

**2021** - Learned everything about **RecSys** by building an **R&D framework from scratch at Shutterstock** (and realised that my [last PhD publication at ECCV](https://gombru.github.io/2020/06/03/LocSens/) was actually about RecSys!).

**2022** - Consolidated my **RecSys (and A/B testing!) knowledge** at Shutterstock by deploying 2 models to production, [publishing at ACM RecSys](https://gombru.github.io/2022/06/25/visual_styles_recsys/) and contributing to 2 patents.

**2023** - Generative time! Trained **text-to-image models from scratch** using Shutterstock's huge catalog. **4 models deployed. 6 patents.**

**2024** - **Principal Applied Scientist. Leading Shutterstock ML in the generative AI era.** Image generation, model routing and content moderation.

**2025** - **Agentic workflows, dataset curation, VLM-based metadata extraction and multimodal search.**

**2026** - Worked on the launch of the **Shutterstock AI Data Platform**, bringing together multimodal search and agentic dataset curation. Also explored [hierarchical music genre prediction](https://gombru.github.io/2026/08/12/music-genres/).

<div class="imgcap">
<img src="/assets/IMG_20190927_075523.jpg" alt="Raúl Gómez Bruballa" height="300">
</div>

<p align="center">
  <a style="font-weight:bold" href="https://drive.google.com/file/d/1lVkR3tW6dt93ExcdVR7Jy6NJCQxKR81s/view?usp=sharing">Curriculum</a>
  &nbsp;&nbsp;
  <a style="font-weight:bold" href="https://gombru.github.io/publications/">Publications</a>
</p>

<div class="imgcap">
  <div style="display:inline-block">
    <script src="https://apis.google.com/js/platform.js"></script>
    <div class="g-ytsubscribe" data-channelid="UC3vvewvchL5Si3bix1Kis6A" data-layout="full" data-count="default"></div>
  </div>
  <div style="display:inline-block; margin-left:25px;">
    <a href="https://twitter.com/gombru?ref_src=twsrc%5Etfw" class="twitter-follow-button" data-show-count="true">Follow @gombru</a><script async src="https://platform.twitter.com/widgets.js" charset="utf-8"></script>
  </div>
</div>

<p align="center">
  <br>
  <em><strong>Places you can find me besides in the mountains:</strong></em>
  <br>
  <a href="mailto:{{ site.email }}">{{ site.email }}</a>
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <a style="font-weight:bold" href="https://github.com/gombru">GitHub</a>
  <br>
  <a style="font-weight:bold" href="https://www.linkedin.com/in/raulgomezbruballa">LinkedIn</a>
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <a style="font-weight:bold" href="https://twitter.com/gombru">Twitter</a>
</p>

### Experience

**2025–Present · Principal Applied Scientist**  
Shutterstock, Dublin. Scientific lead for machine learning across generative AI and data licensing. Leading R&D on agentic workflows, large-scale multimodal dataset curation, vision-language models and multimodal search.

**2023–2025 · Senior Research Scientist (Generative)**  
Shutterstock, Dublin. Led image generation R&D, training Stable Diffusion from scratch on Shutterstock's library of 600M images. Worked on engagement-driven model refinement and evaluation, conditioning, model routing and AI-based image content moderation.

**2021–2023 · Senior Research Scientist (RecSys & Computer Vision)**  
Shutterstock, Dublin. Led recommender systems development and built a data, training and evaluation ecosystem from scratch. Developed models for personalised search and marketing, iterating through A/B testing. This work resulted in two patents and an oral paper at ACM RecSys.

**2020–2021 · Research Intern**  
Huawei Ireland Research Center, Dublin. Researched video action recognition in the human behaviour analysis group.

**2016–2021 · Research Scientist**  
Eurecat Technology Centre, Barcelona. Computer vision R&D consultancy projects alongside my PhD, bringing academic research into practical applications.

**2016–2017 · Research Scientist**  
Computer Vision Center, Barcelona. Researched convolutional neural networks for scene text understanding.

**2015–2016 · Research Intern**  
Eurecat Technology Centre, Barcelona. Research on scene text detection as part of my master's thesis.

**2014–2015 · Developer**  
GMV, Barcelona. Back-end web development for a new Universitat de Barcelona portal.

**2013–2014 · Intern**  
GIPSA-Lab, Grenoble INP, Grenoble. Developed a web-based video editor as part of my bachelor's thesis.

### Education

**2016–2020 · PhD in Computer Vision**  
[Eurecat](https://eurecat.org/) and [Computer Vision Center](https://www.cvc.uab.es/), Universitat Autònoma de Barcelona. Excellent Cum Laude. My research focused on learning visual features with text supervision, multimodal image retrieval, image tagging and multimodal classification. Published 12 papers, including work presented at ECCV, ACM MM and WACV. Supervised by Dimosthenis Karatzas, Lluis Gómez and Jaume Gibert. [Thesis and defence](https://gombru.github.io/phd_defence/).

- Research stay at the University of Trento, working on GANs for image generation with the Multimedia and Human Understanding Group led by Nicu Sebe.
- Internship at Huawei Ireland Research Center, researching video action recognition.

**2015–2016 · Master in Computer Vision**  
Universitat Autònoma de Barcelona. Master's thesis on scene text detection in social media images.

**2010–2014 · Bachelor's Degree in Telecommunications Engineering**  
[ETSETB](https://telecos.upc.edu/ca), Universitat Politècnica de Catalunya. Specialised in Audiovisual Systems.

### Areas of Expertise

**Agentic Workflows**  
At Shutterstock, I've worked on a fully agentic dataset curation system. Starting from a natural-language request describing the data a customer needs, agents use specialised skills to plan and execute the curation process, from the initial query to the final dataset. They combine lexical and semantic search through hybrid retrieval, use retrieval-augmented generation (RAG) to match concepts from user requests to available metadata features, select and evaluate candidate data, and automatically calibrate semantic similarity thresholds. Vision-language models (VLMs) and decision models help assess dataset quality and relevance, allowing the system to iterate and balance precision and the amount of data delivered according to the customer's requirements.

Related product: [Shutterstock AI Data Platform](https://www.shutterstock.com/press/Shutterstock-Builds-on-Leadership-i4BBd) (Product announcement).

I've also developed two personal projects entirely through agentic workflows, integrating autonomous workflows into the products themselves.

- **[Five Cents](https://fivecents.app/)** (Project website) is an app for personalised, on-demand podcasts. Specialised agents interpret user intent, research the topic, write scripts and evaluate their factual grounding, structure and clarity before audio generation. Listener profiles, previous episodes and listening behaviour guide personalisation and interactive continuations. A feedback-driven optimisation loop uses listening signals and agent evaluations to refine versioned prompts, regenerate representative scripts and validate improvements. [How Five Cents works](https://fivecents.app/en/about) (Project overview).
- **[World Coworkings](https://worldcoworkings.com/)** (Project website) is a global coworking space directory. Automated agentic workflows research and update the directory's information about coworking spaces and remote-work destinations.

**Dataset Curation and Multimodal Retrieval**  
I work on large-scale dataset curation for AI training, fine-tuning and evaluation across images, video and audio. I've developed systems to extract and enrich metadata, generate modality-specific and multimodal embeddings, and retrieve relevant content using semantic similarity. I use VLMs to understand visual content and extract structured metadata from images and videos, and language and audio models to process textual and audio information. We combine lexical and semantic retrieval in hybrid search systems, enabling precise queries over both structured metadata and the semantic content of multimedia assets. My work also involves dataset scoring, clustering, sampling and balancing to improve quality, diversity and coverage.

This builds on my PhD research on self-supervised learning of joint image-text embeddings for semantic retrieval, classification and tagging.

- [Smarter Genre Prediction Through Semantic Embeddings and Hierarchical Taxonomies](https://www.shutterstock.com/blog/music-genre-prediction) (Blog post)
- [How Dataset Quality and Caption Richness Shape Fine-Tuned Text-to-Image Models](https://www.shutterstock.com/blog/dataset-quality-caption-richness-text-to-image-models) (Blog post)
- [Balanced Generative Image Model Training (Dataset Refinement)](https://patents.google.com/patent/US20260127852A1/en) (Patent application)
- [Learning to Learn from Web Data through Deep Semantic Embeddings](https://gombru.github.io/2018/08/01/learning_from_web_data/) (Blog post, ECCV 2018 workshop paper)
- [Location Sensitive Image Retrieval and Tagging](https://gombru.github.io/2020/06/03/LocSens/) (Blog post, ECCV 2020 paper)
- [Face Image Retrieval with Modified Attributes](https://gombru.github.io/2020/01/23/face_attributes_retrieval/) (Blog post)

<div class="imgcap">
  <img src="/assets/about/retrieval_2.png" alt="Example of multimodal image retrieval" style="height:160px; max-width:100%; object-fit:contain;">
  <img src="/assets/about/retrieval_1.png" alt="Image retrieval using textual queries" style="height:160px; max-width:100%; object-fit:contain;">
</div>

**Image Generation**  
I led image generation R&D at Shutterstock, training Stable Diffusion from scratch using Shutterstock's library of 600M images and deploying text-to-image models to production. We improved model performance through engagement-driven fine-tuning and evaluation, developing the Generative Aesthetic Score (GAS) to predict real-world user engagement with generated images. We used it to select high-quality and diverse refinement datasets, enrich captions and evaluate model checkpoints. I also explored conditioning image generation models on visual, camera and contextual metadata, including personalisation, as well as techniques for mitigating bias and controlling generated content. This work resulted in six patent applications, several models deployed to production and one paper submission.

- [How Dataset Quality and Caption Richness Shape Fine-Tuned Text-to-Image Models](https://www.shutterstock.com/blog/dataset-quality-caption-richness-text-to-image-models) (Blog post)
- [Image Generation with Learned Supervision](https://patents.google.com/patent/US20250218061A1/en) (Patent application)
- [Image Generation Using Organic Properties](https://patents.google.com/patent/US20250218062A1/en) (Patent application)
- [Conditioned Image Generation](https://patents.google.com/patent/US20260112072A1/en) (Patent application)

My earlier research in image generation explored GANs, neural style transfer and retrieval-guided image-to-image translation.

- [Retrieval-Guided Unsupervised Multi-Domain Image-to-Image Translation](https://gombru.github.io/2020/08/20/retrieval_guided_I2I/) (Blog post, ACM MM 2020 paper)
- [Selective Text Style Transfer](https://gombru.github.io/2019/05/14/text_style_transfer/) (Blog post, ICDAR 2019 paper)

**Recommender Systems**  
At Shutterstock, I developed a model router that acts as a recommender system for image generation models, selecting the most suitable model for a given generation request. I explored contextual bandits for learning routing strategies from user interactions and used A/B testing to evaluate their impact.

Previously, I led the development of recommender systems for content personalisation and built the data, model training and evaluation infrastructure from scratch, processing hundreds of millions of data points to serve recommendations to hundreds of thousands of users. Two of the models I developed are **StyleRanker**, which learns a user's long-term visual style preferences to personalise search results across different creative projects, and **ContributorRanker**, which learns affinities between users and content contributors to make recommendations more relevant and diverse. I designed and ran A/B tests to measure the impact of recommendations and guide model improvements, with applications in personalised search and marketing.

- [Learning Users’ Preferred Visual Styles in an Image Marketplace](https://doi.org/10.1145/3523227.3547382) (Paper, ACM RecSys 2022)
- [StyleRanker](https://gombru.github.io/2022/06/25/visual_styles_recsys/) (Blog post, paper and presentation)
- [Building Content Personalization at Shutterstock](https://www.shutterstock.com/blog/data-science-building-content-personalization) (Blog post)
- [Media File Recommendations for a Search Engine (StyleRanker)](https://patents.google.com/patent/US12210565B2/en) (Patent)
- [User-Contributor Ranking and Matching in a Content Marketplace (ContributorRanker)](https://patents.google.com/patent/US20240394730A1/en) (Patent application)

**Content Moderation and Responsible AI**  
I've worked on AI-based content moderation at Shutterstock, using vision-language models, language models and decision models to evaluate visual and textual content and support moderation decisions. I also worked on detecting AI-generated content in both images and videos. My work in responsible generative AI also includes training image generation models with moderation labels to control the characteristics of their outputs, and developing methods to mitigate sensitive biases through balanced sampling, weighted training and dataset refinement.

During my PhD, I researched multimodal hate speech detection, jointly analysing images and text, and helped create the MMHS150K dataset.

- [Moderated Generative Image Model Training](https://patents.google.com/patent/US12711672B2/en) (Patent)
- [Balanced Generative Image Model Training (Debiasing)](https://patents.google.com/patent/US12106548B1/en) (Patent)
- [Balanced Generative Image Model Training (Dataset Refinement)](https://patents.google.com/patent/US20260127852A1/en) (Patent application)
- [Exploring Hate Speech Detection in Multimodal Publications](https://gombru.github.io/2019/10/09/MMHS/) (Blog post, WACV 2020 paper)

**Computer Vision and Video Understanding**  
At Shutterstock, I've worked on video scene segmentation, object detection and object grouping, as well as image classification and tagging. Other projects include duplicate image detection, photo shoot grouping and recognising instances of the same object across different images. At Huawei, I researched video action recognition and human behaviour analysis, training deep video models on large-scale datasets and computing clusters. During my PhD and at Eurecat and the Computer Vision Center, I connected academic research with practical applications, including a car detector embedded in a parking camera, face and hair segmentation for embedded devices, scene text understanding and the detection of defects in sewers for an automated inspection robot.

- [FCN for Face and Hair Segmentation](https://gombru.github.io/2018/01/08/face_hair_segmentation/) (Blog post)
- [TextFCN](https://github.com/gombru/TextFCN) (Code repository)
- [COCO-Text Detection Competition](https://rrc.cvc.uab.es/?ch=5&com=evaluation&task=1) (Competition website)
- [ARSI: An Aerial Robot for Sewer Inspection](https://eurecat.org/portfolio-items/aerial-robot-for-sewer-inspection/) (Project page)
- [Inferring Ingredients from Food Images](https://gombru.github.io/2017/07/19/inferring_ingredients/) (Blog post)
- [Data Augmentation Benchmarking on CNN Training](https://gombru.github.io/2017/09/14/data_augmentation/) (Blog post)

<div class="imgcap">
  <img src="/assets/facefcn/FaceFCN.gif" alt="Face and hair segmentation" style="height:150px; max-width:100%; object-fit:contain;">
  <img src="/assets/publications/fcn.gif" alt="Scene text segmentation" style="height:150px; max-width:100%; object-fit:contain;">
  <img src="/assets/about/ava_demo.gif" alt="Video action recognition" style="height:150px; max-width:100%; object-fit:contain;">
</div>

### Other Projects

**[Five Cents](https://fivecents.app/) · AI-powered podcasts**  
I developed Five Cents, an app that turns questions, news and travel destinations into personalised, on-demand podcasts. Specialised agents interpret what listeners want to learn, research the topic, write and evaluate scripts, and generate audio. Listening signals and feedback help improve the agents and personalise future episodes. [How Five Cents works](https://fivecents.app/en/about).

<div class="imgcap" style="display:flex; flex-wrap:wrap; justify-content:center; gap:12px; align-items:flex-start;">
  <a href="https://fivecents.app/" style="flex:0 1 calc(25% - 12px); min-width:min(130px, 44%); max-width:180px;"><img src="https://fivecents.app/screenshots/iphone/en/04-prompt.png?v=20260902-about-v2" alt="Creating a personalised podcast in Five Cents" style="display:block; width:100%; height:auto; border:0;"></a>
  <a href="https://fivecents.app/" style="flex:0 1 calc(25% - 12px); min-width:min(130px, 44%); max-width:180px;"><img src="https://fivecents.app/screenshots/iphone/en/about-continuity.png?v=20260902-about-v3" alt="Podcast player with interactive continuations in Five Cents" style="display:block; width:100%; height:auto; border:0;"></a>
  <a href="https://fivecents.app/" style="flex:0 1 calc(25% - 12px); min-width:min(130px, 44%); max-width:180px;"><img src="https://fivecents.app/screenshots/iphone/en/about-weekly.png?v=20260902-about-v3" alt="Weekly topics and news in Five Cents" style="display:block; width:100%; height:auto; border:0;"></a>
  <a href="https://fivecents.app/" style="flex:0 1 calc(25% - 12px); min-width:min(130px, 44%); max-width:180px;"><img src="https://fivecents.app/screenshots/iphone/en/about-travel-player.png?v=20260902-about-v5" alt="Travel guide and interactive Sri Lanka route in Five Cents" style="display:block; width:100%; height:auto; border:0;"></a>
</div>

**[World Coworkings](https://worldcoworkings.com/) · A directory for remote workers**  
I'm building a directory to help people discover coworking spaces around the world, compare their facilities and connect with others who plan to work there. It includes a searchable map, detailed workspace profiles and a destination planner for remote workers.

<div class="imgcap">
  <a href="https://worldcoworkings.com/"><img src="https://github.com/user-attachments/assets/066e6e32-d464-4ae0-b3d7-565b53a5075e" alt="World Coworkings homepage and interactive map of coworking spaces" style="width:100%; max-width:760px; height:auto;"></a>
</div>

**[SetaMind](https://gombru.github.io/2017/08/16/setamind/) · Image classification app**  
I built an Android app that identifies 24 species of mushrooms from photos using a CNN running locally on the phone.

<div class="imgcap">
  <a href="https://gombru.github.io/2017/08/16/setamind/"><img src="/assets/setamind/setamind.png" alt="SetaMind Android app" style="width:100%; max-width:760px; height:auto;"></a>
</div>

**[Blog](https://gombru.github.io/)**  
I write about my research, personal experiments and machine learning concepts. My articles on [Cross-Entropy Loss](https://gombru.github.io/2018/05/23/cross_entropy_loss/) and [Ranking Loss](https://gombru.github.io/2019/04/03/ranking_loss/) receive around **10,000 views per month combined**, have been cited in tutorials, and the cross-entropy article has been featured in courses by [fast.ai](https://www.fast.ai/) and [DeepLearning.AI](https://www.deeplearning.ai/).
