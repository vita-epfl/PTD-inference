# Standalone inference

This branch retains the original MiniMax-H3 inference code with EPFL VITA Lab's PTD adaptations. It runs independently of ComfyUI and includes the four-step and six-step recipes (re-noised hop transitions, `h3_4step_sde` / `h3_6step_sde`, and the paper's Euler transitions, `h3_4step` / `h3_6step`), cached text conditioning, image conditioning and MP4 output with audio. The same launcher samples the four-step [Wan2.1 students](#wan21-students).

## Setup

Use Python 3.10 or newer with a CUDA-enabled PyTorch installation. The standalone launcher uses FSDP2 across NVIDIA GPUs and defaults to four processes. Set `NPROC` to the number of GPUs you intend to use, with sufficient memory for the 33B model. The ComfyUI memory measurements do not establish memory requirements for this path.

Clone the combined release branch and install its standalone dependencies:

```bash
git clone --branch release/comfyui-inference --single-branch \
    https://github.com/vita-epfl/PTD-inference.git
cd PTD-inference
python -m pip install -e '.[inference]'

hf download epfl-vita/PTD-weights --local-dir weights
hf download MiniMaxAI/MiniMax-H3 --revision 42ed227ee7df40d41602854ae760620d6eb651fe \
    --local-dir models/MiniMax-H3
```

Keep the checkpoint directories, including `.metadata` and every DCP shard, intact. The standalone path loads these checkpoints directly; ComfyUI conversion is unnecessary.

| Checkpoint directory | Recipe | Sampling steps | Hop transitions |
| --- | --- | :---: | --- |
| `weights/ptd_h3_4step_sde/` | `h3_4step_sde` | 4 | re-noised |
| `weights/ptd_h3_6step_sde/` | `h3_6step_sde` | 6 | re-noised |

A checkpoint is sampled with the recipe it was trained with. The `_sde` recipes re-noise every hop transition but the last during sampling, as their checkpoints were trained: the hop's clean endpoint is re-noised to the next knot with fresh noise drawn from a generator seeded with the clip's seed. The paper's recipes `h3_4step` and `h3_6step` (Euler transitions) belong to the paper's checkpoints, which the weights repository held before its 2026-10 update; they are kept unchanged.

Verify a checkpoint with `(cd weights && sha256sum -c checksums/ptd_h3_6step_sde.files.sha256)`; replace `6step` with `4step` for the other checkpoint.

## Text-to-video

Store prompts as a JSON list of strings or objects with a `prompt` field. JSON preserves MiniMax-H3's multiline prompt format. The launcher prepares and reuses the condition cache, then writes MP4 files with audio.

```bash
bash scripts/sample.sh --recipe h3_6step_sde --ckpt weights/ptd_h3_6step_sde --model models/MiniMax-H3 \
    --prompts prompts.json --cond-cache cond_cache --output samples/h3_6step_sde
```

For four-step inference, use `--recipe h3_4step_sde` and `--ckpt weights/ptd_h3_4step_sde`. Use `--seed` to offset the per-GPU seeds and `--save-latents` to retain final latents. See all sampling options with `python -m ptd.sample --help`.

## Image conditioning

Place `<key>.txt` and the corresponding images in a request directory:

- Image to video: `<key>.first.jpg`.
- First and last frame: `<key>.first.jpg` and `<key>.last.jpg`.
- Reference images: `<key>.ref1.jpg`, `<key>.ref2.jpg`, etc.

```bash
python scripts/encode_image_conditions.py --input-dirs requests/ --cache-dir cond_cache \
    --model models/MiniMax-H3 --write-prompts requests.json
```

Run the sampling command above with `--prompts requests.json` and the same condition cache. Sample reference-image requests separately and add `--transformer-subfolder transformer_ref`.

Cache keys use prompt text. Use separate caches for different conditions, or pass `--force` to `encode_image_conditions.py` when re-encoding the same prompt. Its `--force-canvas` option stretches mismatched keyframes to the recipe's canvas.

## Wan2.1 students

Two four-step text-to-video students of Wan2.1 (480 × 832, 81 frames at 16 FPS, no audio): per-hop adapters on the frozen Wan2.1 base, re-noised hop transitions, one forward per step and no guidance.

| Checkpoint directory | Recipe | Base model | Adapter rank | Size |
| --- | --- | --- | :---: | ---: |
| `weights/ptd_wan21_1p3b_4step_sde/` | `wan21_1p3b_4step_sde` | [`Wan-AI/Wan2.1-T2V-1.3B-Diffusers`](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) | 128 | 2.8 GB |
| `weights/ptd_wan21_14b_4step_sde/` | `wan21_14b_4step_sde` | [`Wan-AI/Wan2.1-T2V-14B-Diffusers`](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B-Diffusers) | 512 | 39.3 GB |

```bash
hf download epfl-vita/PTD-weights --local-dir weights --include "ptd_wan21_1p3b_4step_sde/*"
hf download Wan-AI/Wan2.1-T2V-1.3B-Diffusers --local-dir models/Wan2.1-T2V-1.3B-Diffusers

NPROC=1 bash scripts/sample.sh --recipe wan21_1p3b_4step_sde --ckpt weights/ptd_wan21_1p3b_4step_sde \
    --model models/Wan2.1-T2V-1.3B-Diffusers --prompts prompts.txt --output samples/wan21_1p3b
```

Prompts are a text file with one prompt per line, or JSON as above. There is no condition cache: the sampler encodes the prompts with the Wan text encoder at start-up and releases it before the student is loaded. For the 14B student use `--recipe wan21_14b_4step_sde`, `--ckpt weights/ptd_wan21_14b_4step_sde` and the 14B base model.

- **Memory.** All weights are held in bfloat16. On one GPU the 14B student peaked at 60 GiB in the validation run (text encoder released before the student is loaded, VAE decoding included), so it needs an 80 GB GPU when `NPROC=1`; the 1.3B student fits on small GPUs. With `NPROC` greater than one the weights are shared over the GPUs with FSDP2 and every GPU renders its own seed; one GPU and three GPUs give the same latents bit for bit.
- **Precision.** The students were trained and evaluated with the precision layout of the original Wan2.1 code: attention and feed-forward branches in bfloat16, and the residual stream, the norms, the timestep embedding and the output projection in float32, with IEEE float32 matrix products; the text encoder uses eager attention and the VAE decodes in float32. `ptd.models.wan` computes the same way. The stock Diffusers forward, which rounds the residual stream to bfloat16, changes the first step of these students by several percent and is not used.
- **Noise.** The initial noise and the fresh noise of the three re-noised transitions are consecutive draws of one generator seeded with the clip's seed, so every transition takes new noise, as in training.

The Wan2.1 path was checked on H100 GPUs with the NGC PyTorch 25.11 container against the training code of the checkpoints, with its full checkpoints: on identical inputs, the text embedding and the mean velocity of all four steps are bit-identical for both students, and decoding the same latents gives the same video. A clip whose noise coincides in the two implementations (the first prompt of a seed) comes out as the same clip up to the MP4 encoding. Across a whole clip, float32 rounding in the hop transitions (5e-8 relative) grows through the bfloat16 network, so final latents from identical noise tensors agree to 1 to 4 percent rather than bit for bit.

## Validation scope

The MiniMax-H3 inference modes above are preserved. The native ComfyUI validation covers four-step text-to-video with the paper's checkpoint only; it does not qualify every standalone recipe or conditioning mode. The standalone `_sde` path was checked against the research implementation on H100 GPUs with the NGC PyTorch 25.11 container: both `_sde` checkpoints reproduce its latents bit for bit, and the paper's recipes still reproduce the paper's reference latents.
