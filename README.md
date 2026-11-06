# LightFair: Towards an Efficient Alternative for Fair T2I Diffusion via Debiasing Pre-trained Text Encoders

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2509.23639"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2509.23639-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2509.23639](https://arxiv.org/abs/2509.23639) |
|:---|:---|

## Summary

LightFair is a lightweight fairness method for text-to-image diffusion models. Instead of fine-tuning the full diffusion model or adding an auxiliary network, it LoRA-tunes the Stable Diffusion text encoder so neutral person prompts are balanced with respect to protected-attribute image centroids in CLIP space.

## Run it

```bash
pip install sciworld
sw research 2509.23639 --mode innovate --agent claude-code
sw evaluate 2509.23639
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

