# BiRefNet V2 · T8

[简体中文](README.md) · **English**

Standalone ComfyUI nodes for foreground segmentation and cutouts with BiRefNet V2. Use author or Comfy-Org weights and export soft masks, transparent RGBA, or background composites.

## Install and run

1. Search for `birefnet-v2-t8` by `t8star` in ComfyUI Manager, install it, and restart ComfyUI.
2. Download a checkpoint from the [Hugging Face model repository](https://huggingface.co/t8star/Birefnet-V2-Comfy) to `ComfyUI/models/background_removal/`. Keep its subdirectory structure. Lite is a good first choice.
3. Import the [example workflow](workflows/BiRefNetV2.json), choose your image and checkpoint, and run it. Connect `Load Image → MASK` to `input_transparency` to retain the source alpha.

To download the example's Lite checkpoint, run this from the ComfyUI root:

```sh
hf download t8star/Birefnet-V2-Comfy author/BiRefNet-V2_lite-DIS5K/model.safetensors --local-dir models/background_removal
```

For manual installation, clone this repository into `ComfyUI/custom_nodes`, install [requirements.txt](requirements.txt) with ComfyUI's Python, and restart ComfyUI.

## Features

- **Loading and inference** with batched segmentation, one-step cutouts, rectangular resolutions, precision options, and memory controls.
- **Mask processing** with guided refinement, feathering, expansion and erosion, foreground color estimation, tiled refinement, and temporal stabilization.
- **Batch inference and evaluation** for images and video. Run `python cli.py --help` for [CLI](cli.py) entry points.

Use Lite for quick previews, DIS5K for detailed segmentation, COD for camouflaged objects, and HRSOD for high-resolution salient object detection.

## Sources and licenses

The source code uses the [MIT license](LICENSE). Checkpoints are subject to the [DINOv3 License](network/LICENSE-DINOv3.md). Models and reference implementations come from the [BiRefNet V2 authors](https://github.com/ZhengPeng7/BiRefNet-V2) and [Comfy-Org](https://huggingface.co/Comfy-Org/BiRefNet-v2). [Third-party notices](NOTICE.md)

## T8star

[Bilibili](https://space.bilibili.com/385085361) · [YouTube](https://www.youtube.com/@T8star-Aix/) · [API sign-up](https://api.seedance.nz/sign-up?aff=5f4w) · [Free gallery](https://www.openzhenzhen.com) · [Online AI apps](https://www.runninghub.ai/zh-cn/user-center/1907375370302308353/userPost?inviteCode=rh-v1121) · [ComfyUI bundle](https://pan.quark.cn/s/264edb7e36bd) · [Hugging Face](https://huggingface.co/t8star)
