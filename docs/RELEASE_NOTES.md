# Release notes

## v0.3.0 release candidate

Wan2.1 text-to-video students in the standalone path.

- Recipes `wan21_1p3b_4step_sde` and `wan21_14b_4step_sde`: four hops on the knots of the four-step MiniMax-H3 students, per-hop LoRA adapters (rank 128 on Wan2.1 1.3B, rank 512 on Wan2.1 14B) on the attention and feed-forward projections of every block and on the output projection, re-noised hop transitions, no guidance. They sample the checkpoints `ptd_wan21_1p3b_4step_sde` and `ptd_wan21_14b_4step_sde` of [epfl-vita/PTD-weights](https://huggingface.co/epfl-vita/PTD-weights).
- `ptd.models.wan`: the Wan2.1 transformer of Diffusers with the adapters, computed in the precision layout the students were trained and evaluated in (bfloat16 weights and branches; float32 residual stream, norms, timestep embedding and output projection; IEEE float32 matrix products), the Wan text encoder and the Wan VAE. `ptd.sample` encodes the prompts itself for these recipes and draws the initial noise and the transition noise from one generator per clip.
- The MiniMax-H3 recipes, their sampler and the ComfyUI path are unchanged. Checked with two further MiniMax-H3 checkpoints of the `h3_4step_sde` and `h3_6step_sde` recipes: the latents equal those of the research implementation bit for bit (evaluation-panel prompts, seeds 0–2).
- Checked on H100 GPUs with the NGC PyTorch 25.11 container against the training code of the checkpoints, with its full checkpoints: for both students the text embedding and the mean velocity of all four hops are bit-identical on identical inputs, decoding the same latents gives the same video, and a clip whose noise coincides in the two implementations comes out as the same clip up to the MP4 encoding. One GPU and three GPUs give bit-identical latents; the 14B student peaked at 60 GiB on one GPU. Whole clips from identical noise tensors agree to 1 to 4 percent in the final latents, because float32 rounding in the hop transitions grows through the bfloat16 network. The Wan2.1 students are not part of the ComfyUI path.

## v0.2.0 release candidate

Re-noised hop transitions, for the checkpoints that [epfl-vita/PTD-weights](https://huggingface.co/epfl-vita/PTD-weights) holds since its 2026-10 update.

- Recipes `h3_4step_sde` and `h3_6step_sde` (`Recipe.renoise = 1`): at every hop transition but the last, the hop's clean endpoint is re-noised to the next knot with fresh noise, in training and sampling alike. They sample the checkpoints `ptd_h3_4step_sde` and `ptd_h3_6step_sde`, which replaced the paper's checkpoints in the weights repository. The paper's recipes `h3_4step` and `h3_6step` are unchanged.
- Standalone path: `ptd.sampler.hop_transition`; `ptd.sample` draws the fresh noise of every prompt from a generator seeded with the clip's seed, like the initial noise. Checked on H100 GPUs with the NGC PyTorch 25.11 container: both `_sde` checkpoints reproduce the latents of the research implementation bit for bit (evaluation-panel prompts, seeds 0–2), and the paper's recipes still reproduce the paper's reference latents.
- ComfyUI path: the PTD sampler re-noises the transitions of `_sde` adapters from the workflow's sampler seed (`ptd_comfy.sampling.renoised_transition`); the converter, loader and model patcher accept the new recipe names. The CPU tests compare the recurrence with the standalone integrator and exercise the real KSAMPLER chain; full-model ComfyUI generation with the `_sde` adapters has not been validated.

## v0.1.0 release candidate

The `release/comfyui-inference` branch of [vita-epfl/PTD-inference](https://github.com/vita-epfl/PTD-inference) contains both standalone inference and native ComfyUI integration. See the [README](../README.md) for the included interfaces.

### Included

- The original standalone `ptd` inference package, FSDP2 launcher, four-step and six-step recipes, text/image-condition encoders and audio/video output.
- Native ComfyUI `MODEL`, `SAMPLER` and `SIGMAS` nodes for PTD hop adapters.
- CPU conversion tools for the original unpruned MiniMax-H3 base and trusted PTD DCP checkpoints.
- A standard UI workflow for four-step text-to-video with audio.
- Fixed recipe grids, per-hop expert routing, the PTD audio clock and float32 state carry.

The validated native ComfyUI scope is **four-step text-to-video**. Six-step and image-conditioned ComfyUI generation remain unvalidated on the full model. The existing standalone modes are retained; this validation does not qualify every standalone recipe or conditioning mode. The validated ComfyUI launch uses `--disable-dynamic-vram`; DynamicVRAM is unqualified. The compatibility baseline is [ComfyUI `5cc4b870`](https://github.com/Comfy-Org/ComfyUI/commit/5cc4b870094c89090db54bd8d12649dcaf89f2ba).

### Validation status

The supplied workflow passed full-model execution through the ComfyUI HTTP queue, with all 16 computational nodes executed: native text encoding, four-step PTD sampling, both native VAE decoders and Save Video. It produced 124 frames at 1344 × 768 and 24 FPS with 32 kHz stereo audio. Backend graph execution took 92.67 seconds, including in-graph model loading through saving; downloads and backend startup are excluded.

Media checks confirmed nonblack video, nonsilent audio and matching audio/video durations; three sampled frames were visually reviewed. Manual browser interaction and listening evaluation were not performed. GitHub CI passed 122 tests with no skips. Six-step and image-conditioned full-model generation remain unvalidated.

Numerical equivalence with standalone PTD is not claimed. See the [setup guide](COMFYUI.md#validation-and-resource-use) for the validation boundary and measured resource use.

### Distribution

For command-line use, follow [Standalone inference](INFERENCE.md). For ComfyUI, clone the same branch into `ComfyUI/custom_nodes/` and follow the [ComfyUI guide](COMFYUI.md). A standalone wheel does not install the complete custom-node checkout. Comfy Registry publication is not included in this release.

Model files are distributed separately. PTD weights are hosted at [epfl-vita/PTD-weights](https://huggingface.co/epfl-vita/PTD-weights). The release retains MiniMax/Hugging Face attribution and EPFL VITA Lab's PTD adaptation and checkpoint-training attribution; see [NOTICE](../NOTICE) and [LICENSE](../LICENSE).
