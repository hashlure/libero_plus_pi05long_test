# π₀.₅ 第 50 轮 · LIBERO-Plus Long 评测

在 Ubuntu 服务器上准备 Git、Python 3.11 和一张支持 BF16 与 EGL 的 NVIDIA GPU。建议预留 45 GB 磁盘空间。以下命令在同一个 Bash 终端执行。

## 1. 拉取代码并安装

```bash
git clone https://github.com/hashlure/libero_plus_pi05long_test.git
cd libero_plus_pi05long_test

sudo apt-get update
sudo apt-get install -y libmagickwand-dev libgl1 libegl1 libglib2.0-0 libfontconfig1 libexpat1

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip wheel
python -m pip install torch==2.8.0 torchvision==0.23.0

export CUDA_VISIBLE_DEVICES=0
export MUJOCO_EGL_DEVICE_ID=0
bash scripts/install.sh
```

安装脚本自动准备 [LIBERO-Plus 仿真资源](https://huggingface.co/datasets/RLinf/LIBERO-plus-assets) 和 [Hugging Face 策略权重](https://huggingface.co/tsingzeyong/pi05_libero_long/tree/c25c7975bbd57c9fa4cafc6ab4e7cf9bfa482196)。看到 `POLICY_READY` 后即可评测。运行时会加载 One-Shot 基座，并用第 50 轮参数覆盖对应权重。

## 2. 运行 Long 全量评测

```bash
bash scripts/plus.sh eval
```

每个 Long 变体运行一次，共 2,519 条。终端会打印结果目录 `PLUS_OUTPUT` 和逐条进度 `PLUS_CASE`。全部完成后，`PLUS_DONE` 显示总成功率和七类扰动的分项结果。

如需先确认单条轨迹能跑通，执行 `bash scripts/plus.sh eval --indices 1101`。

## 3. 查看结果

在 `PLUS_OUTPUT` 显示的目录下查看 `summary.json` 汇总和 `episodes.jsonl` 逐条记录。只有 `full_suite` 为 `true` 且 `completed` 为 `2519` 的汇总才是全量结果。
