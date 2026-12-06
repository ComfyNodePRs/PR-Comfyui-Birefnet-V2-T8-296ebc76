# BiRefNet V2 · T8

**简体中文** · [English](README.en.md)

独立的 ComfyUI 节点包，使用 BiRefNet V2 做前景分割和抠图。支持作者原版与 Comfy-Org 权重，可输出软遮罩、透明 RGBA 和换底合成图。

## 安装与使用

1. 在 ComfyUI Manager 搜索 `birefnet-v2-t8`（发布者 `t8star`），安装后重启 ComfyUI。
2. 从 [Hugging Face 模型仓库](https://huggingface.co/t8star/Birefnet-V2-Comfy) 下载权重到 `ComfyUI/models/background_removal/`，保留仓库里的子目录结构。首次试用可下载 Lite。
3. 导入 [示例工作流](workflows/BiRefNetV2.json)，选择自己的图片和权重后运行。透明输入的 `Load Image → MASK` 可接到 `input_transparency` 保留原 Alpha。

在 ComfyUI 根目录下载示例所用的 Lite 权重：

```sh
hf download t8star/Birefnet-V2-Comfy author/BiRefNet-V2_lite-DIS5K/model.safetensors --local-dir models/background_removal
```

手动安装时，将本仓库克隆到 `ComfyUI/custom_nodes`，用 ComfyUI 的 Python 安装 [requirements.txt](requirements.txt) 并重启。

## 功能

- **加载与推理**：加载、分割、一键抠图，支持批次、矩形分辨率、精度和显存选项。
- **遮罩处理**：引导修边、羽化、扩缩、前景估色、分块细化和跨帧稳定。
- **评测与批处理**：[命令行](cli.py)支持批量图片、视频、评测和基准，运行 `python cli.py --help` 查看入口。

Lite 适合快速预览，DIS5K 适合细节分割，COD 面向伪装目标，HRSOD 面向高分辨率显著目标。

## 来源与许可

代码采用 [MIT 许可](LICENSE)。模型权重适用 [DINOv3 License](network/LICENSE-DINOv3.md)。模型和参考实现来自 [BiRefNet V2 作者](https://github.com/ZhengPeng7/BiRefNet-V2)及 [Comfy-Org](https://huggingface.co/Comfy-Org/BiRefNet-v2)。[来源说明](NOTICE.md)

## T8star

[B站](https://space.bilibili.com/385085361) · [YouTube](https://www.youtube.com/@T8star-Aix/) · [API 注册](https://api.seedance.nz/sign-up?aff=5f4w) · [免费画廊](https://www.openzhenzhen.com) · [在线 AI 应用](https://www.runninghub.ai/zh-cn/user-center/1907375370302308353/userPost?inviteCode=rh-v1121) · [ComfyUI 整合包](https://pan.quark.cn/s/264edb7e36bd) · [Hugging Face](https://huggingface.co/t8star)
