# LiteSDR

轻量级 Linux RTL-SDR 工作台。

专为 Linux 设计的轻量 RTL-SDR 无线电 Web 工作台：**零冗余插件、低延迟、开箱即用**。内置支持 **RTL-SDR Blog V4 (R828D)** 及主流调谐芯片的 `librtlsdr 2.0.2`，同时兼容 Linux 内核 `rtl2832_sdr` (`/dev/swradio0`)，音频通过 PipeWire (`pw-cat --raw`) 低延迟直出；未插入 SDR 时也可离线启动，用于浏览归档与离线解调复现。

## 快速开始

```bash
git clone https://github.com/yhy-8/LiteSDR.git
cd LiteSDR
pip install -r requirements.txt

# 1. 启动 Web 控制面板（自动打开浏览器 http://127.0.0.1:8080，未插设备也可离线启动）
./LiteSDR

# 2. 查看已连接的 RTL-SDR 硬件与驱动状态
./LiteSDR info
```

> **启动脚本说明**：`./LiteSDR` 默认依次检测 `LITESDR_PYTHON` 环境变量、项目内 `.venv`/`venv` 及当前 `PATH` 中的 `python3`。如果你使用特定的 Conda / 虚拟环境或自定义代理，可通过 `LITESDR_PYTHON=/path/to/python ./LiteSDR` 启动，或按需自行编写、改造 `LiteSDR` 启动脚本。

## 核心功能

### 📻 实时监听
- **实时频谱 + 瀑布图**：支持 1× ~ 32× 无损缩放、点击 0 延迟数字 VFO 调频、拖动平移频段与自适应亮度范围；支持自由选区 / 居中锁定双调谐模式。
- **按位调频数字屏**：悬停频率任意一位数字滚动滚轮即可按位步进，或直接输入 `98.5` / `433.92M` / `145000k`。
- **6 种解调模式与自适应带宽**：支持 `WFM`（50µs 去加重）、`NFM`（去 CTCSS 嗡嗡声）、`AM`（平滑 AGC）、`USB`、`LSB`、`CW`，支持手动无极调宽与基于实测占用带宽的一键自动滤波。
- **快捷工具**：频段一键扫台、静噪 (SQL) + 实时 S-Meter、常用频段预设、本地收藏夹（`bookmarks.json`）及全部参数持久化。
- **常驻滚动预录 + 连续录制**：默认后台滚动缓存过去 N 秒原始 IQ 与音频，支持一键回溯保存或接续连续录制（全视宽 `cu8` / 跟随 VFO 窄带 `ci16` 双模式，保存 `.wav + .sdrraw`）。

### 🛡️ 循环监听（无人值守巡检）
- **多模式自动值守**：支持**多频段循环巡逻**（内置常用频段 + 自定义频段）、**当前视宽守候**、**收藏频点轮询**三种方式。
- **自动 CFAR 门限与基线学习**：按频段实时统计底噪与波动，支持「突发/新出现信号」「强信号」「灵敏全捕捉」三种触发策略，并可维护可编辑的**噪音屏蔽名单**。
- **原始 IQ 归档与即时试听**：命中信号自动录制为标准 SigMF 格式（`.sigmf-data` + `.sigmf-meta`），锁定录制时可实时监听出声；归档列表支持事后切换解调模式试听与一键下载音频 / 原始 IQ。

### 📼 录制复现（离线分析与重解调）
- **2D 时间 × 频率显微瀑布图**：支持 1× ~ 256× 无损缩放与按需高清 FFT（最高 65536 点），不同中心频率的分段自动对齐展示并提供频段快捷聚焦。
- **框选离线重解调**：在瀑布图上框选任意时段、频率与宽度即可离线重新解调并试听/下载 `.wav`，支持自由切换解调模式、滤波带宽与 AI 降噪。

### ✨ 可选：AI 神经降噪
默认 `requirements.txt` 仅安装核心依赖（`numpy`、`scipy`），AI 降噪依赖与模型权重均不随仓库分发。如需启用实时与离线 AI 语音降噪（支持 **GTCRN** / **MP-SENet** / **MossFormer2-SE-48K**，自动利用 CUDA GPU 或 CPU）：

```bash
pip install torch torchaudio einops MPSENet
```

安装完成后，在 Web 界面右上角「AI 降噪」面板按需点击下载对应模型权重即可。

## 驱动与硬件支持（已内置，开箱即用）

`lib/librtlsdr.so.2.0.1` 已随仓库内置（`rtl-sdr 2.0.2` x86_64 单文件用户态驱动），单库覆盖全部主流 RTL-SDR 调谐芯片（`R828D / Blog V4`、`R820T/R820T2`、`E4000`、`FC0012`、`FC0013`、`FC2580`），并启用了自动分离内核驱动（`libusb_detach_kernel_driver`）：

- **直接跑满硬件上限**：插入 USB 后 `./LiteSDR` 优先加载内置 `librtlsdr`，无需 `sudo`、无需安装系统 `rtl-sdr` 或手动黑名单，直接支持 **0.5 MHz ~ 1766 MHz**（Blog V4 自动切换内置 HF 上变频器）、**29 档手动 RF 增益 + AGC**、**硬件 IF 带宽无极调节**与 **2.40 MHz 采样率**。
- **Linux 内核 V4L2 (`/dev/swradio0`) 降级后备**：仅在内置库无法加载（如非 x86_64 架构）或 USB 权限受限时自动回退（受限于 ≥50 MHz 且无手动增益）。
- **其他平台说明**：
  - ARM64 / 树莓派等非 x86_64 平台：安装系统库 `sudo apt install librtlsdr0` 即可自动识别。
  - 无桌面环境的纯 SSH 服务器（无 `systemd-logind` 的 `uaccess` 授权）：添加 udev 规则 `SUBSYSTEM=="usb", ATTRS{idVendor}=="0bda", ATTRS{idProduct}=="2838", MODE="0666"` 并重新插拔。
