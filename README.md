# Vision Transformer & Generative Media

Vision Transformer (ViT) trained from scratch on image classification, plus a denoising diffusion probabilistic model (DDPM) for image generation. Includes attention visualization, FID evaluation, and a Gradio demo.

## Theory & Background

### Why Vision Transformers?

Convolutional neural networks dominated computer vision for a decade by exploiting a strong inductive bias: nearby pixels matter more than distant ones. Convolutions enforce this through local receptive fields — each filter sees only a small patch of the image. This works well, but it also means that learning long-range dependencies (the relationship between a face and a hand in a portrait, or a road sign and a car in a driving scene) requires stacking many layers until the receptive field grows large enough.

Vision Transformers flip this around. Instead of building up global context layer by layer, ViT gives every part of the image direct access to every other part from the very first layer. The mechanism is self-attention: each image patch computes a relevance score against every other patch, then aggregates information weighted by those scores. This is powerful but expensive — attention scales quadratically with the number of patches — so the tradeoff is compute cost for representational flexibility.

The key insight from Dosovitskiy et al. (2020) is that you don't need convolutions at all. If you have enough data, a pure Transformer applied to image patches matches or beats the best CNNs. The architecture is almost identical to the text Transformer from "Attention Is All You Need" — the only vision-specific component is the patch embedding layer.

### How ViT Works

The process is straightforward: chop the image into a grid of patches, flatten each patch into a vector, project it into an embedding space, and feed the resulting sequence into a standard Transformer encoder. A special classification token aggregates information from all patches, and its final representation is used for prediction.

```mermaid
flowchart TB
    subgraph encoder ["Encoder Block (× L)"]
        direction TB
        LN1["LayerNorm"] --> MSA["Multi-Head Self-Attention"]
        MSA --> ADD1["⊕ Residual"]
        ADD1 --> LN2["LayerNorm"]
        LN2 --> FFN["MLP (GELU)"]
        FFN --> ADD2["⊕ Residual"]
    end

    IMG["Input Image H × W × C"] --> PATCH["Split into N = HW/P² patches"]
    PATCH --> PROJ["Linear Projection + CLS Token + Position Embeddings"]
    PROJ --> ENC["Transformer Encoder × L"]
    ENC --> CLS["CLS Token Representation"]
    CLS --> HEAD["MLP Head"]
    HEAD --> OUT["Class Prediction"]
```

Given an input image $x \in \mathbb{R}^{H \times W \times C}$, we divide it into $N = HW / P^2$ non-overlapping patches of size $P \times P$. Each patch is flattened into a vector of dimension $P^2 C$ and linearly projected into a $D$-dimensional embedding. A learnable $[\text{CLS}]$ token is prepended to the sequence, and learnable positional embeddings are added so the model knows where each patch came from:

```math
z_0 = \left[ x_{\text{cls}} \;;\; x_p^1 E \;;\; x_p^2 E \;;\; \cdots \;;\; x_p^N E \right] + E_{\text{pos}}
```

Here $E \in \mathbb{R}^{P^2 C \times D}$ is the patch projection matrix and $E_{\text{pos}} \in \mathbb{R}^{(N+1) \times D}$ are the positional embeddings. The "+1" accounts for the $[\text{CLS}]$ token.

The sequence then passes through $L$ Transformer encoder layers. Each layer applies multi-head self-attention (MSA) followed by an MLP, both with pre-norm residual connections:

```math
z'_\ell = \text{MSA}\!\left(\text{LN}(z_{\ell-1})\right) + z_{\ell-1}
```

```math
z_\ell = \text{MLP}\!\left(\text{LN}(z'_\ell)\right) + z'_\ell
```

The pre-norm design (LayerNorm before attention, not after) is important for training stability — it keeps the residual stream clean and avoids gradient magnitude issues in deep networks.

### Self-Attention: The Core Mechanism

Self-attention is what lets every patch "see" every other patch. For each input token, the model computes three vectors — a query ("what am I looking for?"), a key ("what do I contain?"), and a value ("what information do I carry?"). The attention score between two tokens is the dot product of the query of one with the key of the other, normalized by the square root of the dimension to prevent the softmax from saturating:

```math
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right) V
```

where $Q = XW_Q$, $K = XW_K$, $V = XW_V$ are linear projections of the input $X$, and $d_k$ is the dimension of each attention head. The $\sqrt{d_k}$ scaling is critical — without it, dot products grow with dimension and push the softmax into regions where gradients vanish.

Multi-head attention runs $h$ parallel attention operations with different learned projections, then concatenates and projects the results. This lets different heads specialize: one head might attend to spatial neighbors, another to semantically similar patches, another to patches of the same color.

The computational cost of self-attention is $O(N^2 D)$ where $N$ is the sequence length (number of patches) and $D$ is the embedding dimension. For a 224×224 image with 16×16 patches, $N = 196$ — manageable. For higher resolutions, $N$ grows quadratically with image size, which is why efficient attention variants matter for large images.

### Denoising Diffusion Probabilistic Models (DDPM)

Diffusion models approach image generation from an unusual angle: instead of learning to map noise to images directly (like a GAN), they learn to *gradually remove noise* from a corrupted image. The training process adds noise to real images step by step until they become pure static, then trains a neural network to reverse each step. At generation time, you start with random noise and iteratively denoise it into a coherent image.

This is appealing because the training objective is simple (predict the noise that was added), the process is stable (no adversarial training dynamics), and the quality is excellent (diffusion models now produce the highest-quality images of any generative approach). The downside is speed — generating one image requires hundreds of sequential denoising steps.

### The Forward Process: Gradually Destroying an Image

The forward process defines a Markov chain that adds Gaussian noise over $T$ timesteps. At each step, a small amount of noise is mixed in according to a variance schedule $\beta_1, \beta_2, \ldots, \beta_T$:

```math
q(x_t \mid x_{t-1}) = \mathcal{N}\!\left(x_t;\; \sqrt{1 - \beta_t}\, x_{t-1},\; \beta_t I\right)
```

Think of $\beta_t$ as a "corruption dial" — at each step, the image is scaled down by $\sqrt{1 - \beta_t}$ (slightly fading it) and noise with variance $\beta_t$ is added. After enough steps, the original image is completely buried in noise.

A key mathematical convenience: you can skip directly to any timestep $t$ without computing all intermediate steps. Define $\alpha_t = 1 - \beta_t$ and the cumulative product $\bar{\alpha}_t = \prod_{i=1}^{t} \alpha_i$. Then:

```math
q(x_t \mid x_0) = \mathcal{N}\!\left(x_t;\; \sqrt{\bar{\alpha}_t}\, x_0,\; (1 - \bar{\alpha}_t) I\right)
```

This means we can sample any noisy version $x_t$ directly from the clean image $x_0$ in one step: $x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon$ where $\epsilon \sim \mathcal{N}(0, I)$. This is essential for efficient training — we don't need to run the full forward chain for every training example.

```mermaid
flowchart LR
    subgraph forward ["Forward Process (add noise)"]
        direction LR
        X0["x0\noriginal image"] -->|"add noise B1"| X1["x1"]
        X1 -->|"add noise B2"| X2["x2"]
        X2 -->|"..."| Xt["xt"]
        Xt -->|"add noise BT"| XT["xT ~ N(0, I)"]
    end

    subgraph reverse ["Reverse Process (denoise)"]
        direction RL
        XT2["xT\npure noise"] -->|"predict noise"| Rt["xt"]
        Rt -->|"predict noise"| R2["x2"]
        R2 -->|"..."| R1["x1"]
        R1 -->|"predict noise"| R0["x0\ngenerated image"]
    end

    forward --> reverse
```

### The Reverse Process: Learning to Denoise

A neural network $\epsilon_\theta$ (parameterized as a U-Net) learns to predict the noise $\epsilon$ that was added at each timestep. The training objective is beautifully simple — just mean squared error between the predicted and actual noise:

```math
\mathcal{L}_{\text{simple}} = \mathbb{E}_{t, x_0, \epsilon}\left[\left\| \epsilon - \epsilon_\theta(x_t, t) \right\|^2\right]
```

The expectation is over uniformly sampled timesteps $t \sim \text{Uniform}(1, T)$, training images $x_0$, and noise samples $\epsilon \sim \mathcal{N}(0, I)$. Each training step: pick a random image, pick a random timestep, add the corresponding noise, and train the network to predict what noise was added. That's it.

Once trained, sampling starts from pure noise $x_T \sim \mathcal{N}(0, I)$ and iteratively denoises:

```math
x_{t-1} = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{1 - \alpha_t}{\sqrt{1 - \bar{\alpha}_t}}\, \epsilon_\theta(x_t, t) \right) + \sigma_t z
```

where $z \sim \mathcal{N}(0, I)$ and $\sigma_t$ controls the stochasticity of the reverse step. The first term removes the predicted noise from $x_t$, and the second term adds a controlled amount of fresh noise to maintain the correct variance. Setting $\sigma_t = 0$ gives deterministic (DDIM-style) sampling; setting $\sigma_t = \sqrt{\beta_t}$ gives the original DDPM formulation.

### Noise Schedules: Linear vs. Cosine

The variance schedule $\{\beta_t\}_{t=1}^T$ controls how quickly the image is destroyed. This choice significantly affects generation quality.

**Linear schedule**: $\beta_t$ increases linearly from $\beta_1 = 10^{-4}$ to $\beta_T = 0.02$. Simple and effective, but it destroys information unevenly — most of the image content is lost in the first ~200 steps, leaving the remaining 800 steps doing relatively little. This wastes model capacity on nearly-pure-noise inputs.

**Cosine schedule** (Nichol & Dhariwal, 2021): Designed so that $\bar{\alpha}_t$ follows a cosine curve, spreading the information destruction more evenly across timesteps:

```math
\bar{\alpha}_t = \frac{f(t)}{f(0)}, \quad f(t) = \cos\!\left(\frac{t/T + s}{1 + s} \cdot \frac{\pi}{2}\right)^2
```

where $s = 0.008$ is a small offset to prevent $\beta_t$ from being too small near $t = 0$. The cosine schedule produces better FID scores because the model spends more of its capacity on the "interesting" middle range where images are partially noisy — not too clean (easy) and not too destroyed (uninformative).

### The U-Net Backbone

The denoising network $\epsilon_\theta$ uses a U-Net architecture: an encoder that downsamples the spatial resolution while increasing channel depth, a bottleneck, and a decoder that upsamples back to the original resolution. Skip connections between encoder and decoder layers at matching resolutions preserve fine-grained spatial details that would otherwise be lost during downsampling.

```mermaid
flowchart TD
    subgraph Encoder
        E1["Conv Block<br/>64 ch, 32×32"] -->|downsample| E2["Conv Block<br/>128 ch, 16×16"]
        E2 -->|downsample| E3["Conv Block<br/>256 ch, 8×8"]
    end

    subgraph Bottleneck
        E3 --> BN["Self-Attention<br/>+ Conv Block<br/>256 ch, 8×8"]
    end

    subgraph Decoder
        BN --> D3["Conv Block<br/>256 ch, 8×8"]
        D3 -->|upsample| D2["Conv Block<br/>128 ch, 16×16"]
        D2 -->|upsample| D1["Conv Block<br/>64 ch, 32×32"]
    end

    E1 -.->|skip connection| D1
    E2 -.->|skip connection| D2
    E3 -.->|skip connection| D3

    TIME["Timestep t"] --> SIN["Sinusoidal<br/>Embedding"] --> MLP_T["MLP"]
    MLP_T -.->|"inject at<br/>every block"| E1
    MLP_T -.->|inject| E2
    MLP_T -.->|inject| E3
    MLP_T -.->|inject| D1
    MLP_T -.->|inject| D2
    MLP_T -.->|inject| D3

    D1 --> OUT["Predicted Noise<br/>ε_θ(x_t, t)"]
```

The timestep $t$ is encoded using sinusoidal positional embeddings (the same trick from the original Transformer), then projected through an MLP and injected into every convolutional block via addition or FiLM conditioning. This tells the network how noisy the input is, so it can calibrate its denoising behavior — light denoising for small $t$, aggressive denoising for large $t$.

Self-attention is applied at the 16×16 resolution level (not at full resolution, to keep compute manageable). This lets the model capture global structure — ensuring that generated faces have two eyes, or that a generated room has consistent perspective — while the convolutional layers handle local texture details.

### FID Evaluation: Measuring Generation Quality

How do you measure whether generated images are "good"? Human evaluation is the gold standard but doesn't scale. The Fréchet Inception Distance (FID) provides an automated proxy by comparing the statistics of generated images against real images in a learned feature space.

The idea: pass both real and generated images through a pre-trained Inception-v3 network and extract features from an intermediate layer. These features capture high-level semantic content (objects, textures, spatial layout) rather than pixel-level details. Then compare the distributions of real and generated features using the Fréchet distance between two multivariate Gaussians:

```math
\text{FID} = \|\mu_r - \mu_g\|^2 + \text{Tr}\!\left(\Sigma_r + \Sigma_g - 2\left(\Sigma_r \Sigma_g\right)^{1/2}\right)
```

where $(\mu_r, \Sigma_r)$ and $(\mu_g, \Sigma_g)$ are the mean and covariance of the Inception features for real and generated images respectively. The first term measures whether the generated images have the same "average content" as real images. The second term measures whether the *diversity* of generated images matches the diversity of real images — a model that generates only one perfect face would have a good mean but terrible covariance match.

Lower FID is better. FID = 0 means the distributions are identical. Typical values: state-of-the-art diffusion models achieve FID ~2-5 on CIFAR-10; a poorly trained model might score 100+. FID is sensitive to sample size — use at least 10,000 generated images for stable estimates.

**FID limitations**: FID assumes Gaussian feature distributions, which is only approximately true. It can miss mode dropping (the model ignores some classes entirely) if the overall statistics still match. It also inherits biases from the Inception network — features that Inception doesn't capture won't affect the score.

### Training Pipeline

```mermaid
gantt
    title Training & Evaluation Timeline
    dateFormat X
    axisFormat %s

    section Data Preparation
        Download CIFAR-10       :0, 1
        Compute normalization   :1, 2

    section ViT Training
        Train ViT (20 epochs)   :2, 8
        Attention visualization :8, 9

    section DDPM Training
        Train U-Net (50 epochs) :2, 14
        Generate samples        :14, 15

    section Evaluation
        Compute FID score       :15, 17
        Launch Gradio demo      :17, 18
```

ViT and DDPM training can run in parallel since they share the same dataset but are independent models. The FID evaluation requires both a trained diffusion model (to generate samples) and the real dataset (as reference), so it runs after DDPM training completes.

### Tradeoffs and Alternatives

| Decision | Choice | Alternative | Why |
|----------|--------|-------------|-----|
| Image encoder | ViT (pure Transformer) | ResNet, ConvNeXt, hybrid ViT | Demonstrates Transformer mechanics without CNN shortcuts; educational value |
| Generative model | DDPM | GAN, VAE, Flow-based | Stable training (no mode collapse), simple objective, highest quality |
| Noise schedule | Linear + cosine option | Learned schedule, sigmoid | Linear is the baseline from Ho et al.; cosine improves FID with minimal complexity |
| Denoising backbone | U-Net | Transformer (DiT) | U-Net is the standard DDPM backbone; DiT is newer but more complex |
| Evaluation metric | FID | IS (Inception Score), KID, CLIP-FID | FID is the most widely reported metric; enables direct comparison with literature |
| Sampling steps | $T = 1000$ | $T = 50$ (DDIM), $T = 4$ (consistency models) | Full DDPM for correctness; DDIM-style fast sampling is a natural extension |
| Attention in U-Net | At 16×16 only | At all resolutions | Full-resolution attention is $O(N^2)$ on large feature maps; 16×16 balances quality and cost |

**When ViT struggles**: ViT needs large datasets to match CNNs. On small datasets (< 10k images), the lack of inductive bias hurts — the model can't learn local patterns efficiently from limited examples. Data augmentation (RandAugment, Mixup) and regularization (dropout, stochastic depth) partially compensate, but a CNN or hybrid model may be more practical for small-data regimes.

**When DDPM is too slow**: Generating a single image requires $T = 1000$ sequential forward passes through the U-Net. For real-time applications, consider DDIM (deterministic sampling with fewer steps), progressive distillation (train a student to take larger steps), or consistency models (single-step generation). Each trades some quality for dramatically faster inference.

### Key References

- Dosovitskiy et al., "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale" (2020) — [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
- Ho et al., "Denoising Diffusion Probabilistic Models" (2020) — [arXiv:2006.11239](https://arxiv.org/abs/2006.11239)
- Nichol & Dhariwal, "Improved Denoising Diffusion Probabilistic Models" (2021) — [arXiv:2102.09672](https://arxiv.org/abs/2102.09672)
- Vaswani et al., "Attention Is All You Need" (2017) — [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- Heusel et al., "GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium" (2017) — [arXiv:1706.08500](https://arxiv.org/abs/1706.08500)
- Song et al., "Denoising Diffusion Implicit Models" (2020) — [arXiv:2010.02502](https://arxiv.org/abs/2010.02502)
- Peebles & Xie, "Scalable Diffusion Models with Transformers (DiT)" (2023) — [arXiv:2212.09748](https://arxiv.org/abs/2212.09748)

## Real-World Applications

Vision transformers and diffusion models enable machines to understand and generate visual content at a level that was previously only possible with human artists and specialists. These capabilities are transforming industries where visual analysis or content creation is a bottleneck — reducing costs, accelerating workflows, and enabling entirely new product experiences.

| Industry | Use Case | Impact |
|----------|----------|--------|
| Creative & Media | Generating product photography, marketing visuals, and concept art from text descriptions, reducing reliance on manual photo shoots | Content production timelines compressed from weeks to hours, with on-demand variation for A/B testing and localization |
| E-commerce | Automated product image generation — background removal, virtual try-on, and lifestyle scene placement from a single studio photo | Lower catalog production costs and faster time-to-listing for new inventory across thousands of SKUs |
| Gaming & Entertainment | Procedural texture and asset generation for game environments, plus style transfer for consistent art direction across large worlds | Reduced artist workload on repetitive asset creation, freeing teams to focus on high-value creative direction |
| Healthcare Imaging | Vision transformers for classifying medical scans (X-ray, MRI, pathology slides), with attention maps highlighting regions of clinical interest | Faster radiologist triage by surfacing high-priority cases and providing interpretable attention-based explanations |
| Manufacturing | Visual inspection of parts on production lines — detecting surface defects, dimensional deviations, and assembly errors from camera feeds | Consistent 24/7 quality control that catches defects human inspectors miss during long shifts, reducing scrap and warranty costs |

## Project Structure

```
vision-generative/
├── src/
│   ├── vit/
│   │   ├── model.py           # ViT architecture from scratch
│   │   ├── train.py           # ViT training loop
│   │   └── attention_viz.py   # Attention map visualization
│   ├── diffusion/
│   │   ├── unet.py            # U-Net backbone with time embedding
│   │   ├── ddpm.py            # DDPM forward/reverse process
│   │   ├── scheduler.py       # Linear/cosine noise scheduling
│   │   ├── train.py           # Diffusion training loop
│   │   └── sample.py          # Image sampling / generation
│   └── evaluation/
│       └── fid.py             # FID score computation
├── demo/
│   └── app.py                 # Gradio demo for interactive generation
├── notebooks/
│   └── walkthrough.ipynb
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt

# Train ViT on CIFAR-10
python -m src.vit.train --epochs 20 --dataset cifar10

# Train diffusion model
python -m src.diffusion.train --epochs 50 --dataset cifar10

# Generate images
python -m src.diffusion.sample --checkpoint outputs/ddpm/best.pt --num_images 16

# Visualize ViT attention maps
python -m src.vit.attention_viz --checkpoint outputs/vit/best.pt --image sample.png

# Compute FID score
python -m src.evaluation.fid --real_dir data/cifar10 --gen_dir outputs/generated

# Launch Gradio demo
python demo/app.py
```

## Implementation Details

### What makes this non-trivial

- **ViT from scratch**: No pre-trained weights — patch embedding, positional encoding, multi-head attention, and classification head all implemented manually. The patch embedding uses an unfold operation to split images into $P \times P$ patches, then a single linear layer projects each flattened patch to the model dimension $D$.
- **Pre-norm Transformer blocks**: LayerNorm is applied before attention and MLP (not after), following the ViT paper. This improves training stability for deep networks by keeping the residual stream unnormalized.
- **DDPM noise schedule**: Linear schedule from $\beta_1 = 10^{-4}$ to $\beta_T = 0.02$ over $T = 1000$ steps, with cosine scheduling as an alternative. The cumulative products $\bar{\alpha}_t$ are precomputed for efficient training.
- **U-Net with time conditioning**: Encoder-decoder with skip connections. Sinusoidal timestep embeddings are projected through an MLP and injected at each resolution level. Self-attention at the 16×16 feature map captures global structure without quadratic cost at full resolution.
- **FID evaluation**: Fréchet Inception Distance computed between real and generated image distributions using Inception-v3 pool3 features (2048-dimensional). Requires computing the matrix square root $(\Sigma_r \Sigma_g)^{1/2}$, implemented via `scipy.linalg.sqrtm`.
- **Gradio demo**: Interactive UI for generating images with adjustable diffusion steps and random seed control. Supports both full DDPM ($T = 1000$) and accelerated sampling with fewer steps.
