# Transformer 复现实验

三个独立的 PyTorch 示例。MiniGPT 从文本训练语言模型，ViT 和 Swin Transformer 用同一套五分类花卉数据进行迁移学习。仓库包含花卉图片，不包含预训练权重或训练检查点。

## 安装

在虚拟环境中进入仓库根目录。如果要使用 GPU，请先按 [PyTorch 安装指南](https://pytorch.org/get-started/locally/) 选择适合本机的 torch 和 torchvision 组合。

```bash
git clone https://github.com/zincsweet/Transformer_reproduction.git
cd Transformer_reproduction
python -m pip install -r requirements.txt
```

每个示例都使用相对路径。**以下每组命令均从仓库根目录开始**。在 PyCharm 中运行时，将工作目录设为对应脚本所在的文件夹。

## MiniGPT 文本生成

```bash
cd Transformer_example/zhangLS
python -X utf8 model.py
python -X utf8 generate.py
python ploy_loss.py
```

首次运行需要联网获取 [Sales Textbook 语料](https://huggingface.co/datasets/goendalf666/sales-textbook_for_convincing_and_selling) 和 tiktoken 分词资源。已有 `data/sales_textbook.txt` 时会复用本地文件。如果网络中断，请先检查语料是否完整。默认训练 500 步，生成脚本读取 `models/gpt_latest.pth`。重新训练和绘图会更新 `loss_history.json` 和 `show/loss.png`。

[查看已有训练曲线](Transformer_example/zhangLS/show/loss.png)

## ViT 花卉分类

```bash
python download_weights.py vit
cd ViT_example/GitHub_resource
python train.py
python predict.py
```

默认训练 1 轮，预测读取 `weights/model-0.pth`。可选运行 `python flops.py` 分析计算量。

## Swin Transformer 花卉分类

```bash
python download_weights.py swin
cd Swin_Transformer_example/swin_transformer
python train.py
python predict.py
```

默认训练 10 轮，预测读取 `weights/model-9.pth`。两个视觉示例都使用各自目录中的 `tulip.jpg` 进行预测。若修改训练轮数，请同步调整 `predict.py` 中的 `model_weight_path`。显存不足时可尝试 `python train.py --batch-size 2`。

## 数据与权重

- 两个视觉项目各自保留一份相同的 [TensorFlow Flowers](https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz) 数据，合计 3,670 张不同的训练及验证图片。图片按 [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) 署名。逐图作者和原始链接见 [ViT 署名清单](ViT_example/GitHub_resource/data/flower_photos/LICENSE.txt) 和 [Swin 署名清单](Swin_Transformer_example/swin_transformer/data/flower_photos/LICENSE.txt)。
- [ViT 参考实现](https://github.com/rwightman/pytorch-image-models) · [ViT 预训练权重](https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-vitjx/jx_vit_base_patch16_224_in21k-e5005f0a.pth)
- [Swin 参考实现](https://github.com/microsoft/Swin-Transformer) · [Swin 预训练权重](https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_tiny_patch4_window7_224.pth)
- 在根目录执行 `python download_weights.py` 可一次下载两份预训练权重（合计约 503 MiB）。脚本按 SHA-256 校验已有文件和下载结果，已有文件不匹配时会停止。预测需要先运行训练脚本生成本地检查点。

依赖清单没有锁定版本。硬件、依赖、随机初始化和数据增强都会影响训练结果，示例曲线仅供参考。
