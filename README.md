# PTD Inference

Inference code for the ICLR 2027 paper **Parametric Trajectory Distillation for Few-Step Video Generation (PTD)**, with standalone and native ComfyUI support for MiniMax-H3 and standalone support for Wan2.1.

[Project page](https://alan-lanfeng.github.io/PTD/) · [Paper (arXiv)](https://arxiv.org/abs/2610.11498) · [Model weights](https://huggingface.co/epfl-vita/PTD-weights)

MiniMax developed MiniMax-H3 and its upstream inference code; the Wan team developed Wan2.1, used here through its Hugging Face Diffusers implementation. **EPFL VITA Lab** made the PTD-specific adaptations and trained the checkpoints.

## Usage

Both interfaces are included in the `release/comfyui-inference` branch:

| Interface | Included code | Guide |
| --- | --- | --- |
| Command line | Original inference package, multi-GPU launcher, prompt and image-condition encoders; MiniMax-H3 and Wan2.1 | [Standalone inference](docs/INFERENCE.md) |
| ComfyUI | Native PTD nodes, checkpoint converters and an audio/video workflow; MiniMax-H3 | [ComfyUI setup](docs/COMFYUI.md) |

The standalone path provides the re-noised recipes `h3_4step_sde` and `h3_6step_sde` (the recipes of the checkpoints at [epfl-vita/PTD-weights](https://huggingface.co/epfl-vita/PTD-weights)), the paper's Euler-transition recipes `h3_4step` and `h3_6step`, and image conditioning. The native ComfyUI four-step text-to-video workflow has passed full-model validation with the paper's four-step checkpoint; the re-noised transitions of the `_sde` adapters are implemented in the ComfyUI sampler and covered by the CPU tests, but, like six-step and image-conditioned ComfyUI generation, remain unvalidated on the full model. See [release notes](docs/RELEASE_NOTES.md) for the validation scope.

For Wan2.1 text-to-video, the standalone path provides the four-step recipes `wan21_1p3b_4step_sde` and `wan21_14b_4step_sde` (per-hop adapters on Wan2.1 1.3B and 14B, re-noised hop transitions); see [Wan2.1 students](docs/INFERENCE.md#wan21-students).

Model files are distributed separately. Both paths use the original MiniMax-H3 base and the VITA-trained checkpoints at [epfl-vita/PTD-weights](https://huggingface.co/epfl-vita/PTD-weights); the Wan2.1 students use the original Wan2.1 base models in Diffusers format.

## Citation

If you use PTD in your research, please cite:

```bibtex
@inproceedings{feng2026ptd,
  title     = {Parametric Trajectory Distillation for Few-Step Video Generation},
  author    = {Feng, Lan and Karkus, Peter and Igl, Maximilian and Berner, Julius and Chen, Yuxiao and Tan, Shuhan and Alahi, Alexandre and Ivanovic, Boris and Pavone, Marco},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## License

Code: [Apache 2.0](LICENSE). [NOTICE](NOTICE) records MiniMax, Wan and Hugging Face attribution and EPFL VITA Lab's adaptations. The MiniMax-H3 base model, its PTD weights and their outputs are covered by the MiniMax H3 Community License Agreement supplied with the weights; Wan2.1 and its PTD weights are under Apache 2.0.
