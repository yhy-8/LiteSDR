# LiteSDR

轻量级 Linux RTL-SDR 工作台。

专为 Linux 设计的轻量 RTL-SDR 无线电 Web 工作台：**零冗余插件、纯网页低延迟出声、开箱即用**。内置支持 **RTL-SDR Blog V4 (R828D)** 及主流调谐芯片的 `librtlsdr 2.0.2`，同时兼容 Linux 内核 `rtl2832_sdr` (`/dev/swradio0`)；音频通过纯 Web Audio 实时 PCM 流（`/api/audio/stream`）直达浏览器，**服务端完全不依赖本机声卡或 PipeWire/ALSA**，局域网/远程任意浏览器打开即听，未插 SDR 时也可离线启动浏览归档与离线解调复现。

## 快速开始

```bash
git clone https://github.com/yhy-8/LiteSDR.git
cd LiteSDR
pip install -r requirements.txt

# 1. 启动 Web + HTTP API 服务（自动打开浏览器 http://127.0.0.1:8080，未插设备也可离线启动）
./LiteSDR.sh

# 无头服务器 / 树莓派后台启动（不弹浏览器、纯网页音频按需拉流、自动启动循环监听）
./LiteSDR.sh --host 0.0.0.0 --port 8080 --no-browser --autostart-sentinel

# 2. 查看已连接的 RTL-SDR 硬件与驱动状态（服务运行时自动转查服务）
./LiteSDR.sh info
```

> **启动脚本说明**：`./LiteSDR.sh` 启动时会自动加载项目根目录的 `.env`（已被 `.gitignore` 忽略），并依次检测 `LITESDR_PYTHON`、`.venv`/`venv` 及 `PATH` 中的 `python3`。使用 Conda 或特定虚拟环境时，在 `.env` 中写入 `LITESDR_PYTHON=/path/to/python` 即可持久生效。

## Agent / CLI 统一控制（单套 HTTP API）

Web 界面与外部 Agent 完全共用同一套 HTTP JSON API（无双套维护）。`./LiteSDR.sh` 内置 3 条零重依赖的毫秒级桥接命令（自动发现本机运行端口，支持 `--url` / `LITESDR_URL` 跨机控制，默认输出紧凑 JSON 节省 Token，加 `--pretty` 可缩进美化）：

```bash
# 1. Agent 入口：1 次获取全部可用端点、参数与合法枚举（代码即文档）
./LiteSDR.sh schema

# 2. 查看紧凑运行状态与本地数据目录路径
./LiteSDR.sh status

# 3. 直接调用任意 HTTP API（GET 自动拼查询串，POST 自动组 JSON 体，也支持 --data）
./LiteSDR.sh call POST /api/tune text=433.92M mode=NFM bandwidth_hz=25000 recenter=true
./LiteSDR.sh call POST /api/scan start_text=430M end_text=440M step_hz=25000 snr_db=8
./LiteSDR.sh call POST /api/sentinel/control action=set_bands enable='["ism433","70cm"]'
./LiteSDR.sh call POST /api/sentinel/control action=start watch_mode=patrol strategy=sudden monitor_audio=false
./LiteSDR.sh call GET /api/sentinel/events limit=20 compact=1
./LiteSDR.sh call POST /api/sentinel/preview id=<event_id> mode=NFM
./LiteSDR.sh call POST /api/sentinel/events action=ignore freq_text=433.92M tolerance_hz=25000 reason="遥控器"
./LiteSDR.sh call POST /api/sentinel/control action=stop
```

> **树莓派 / 无头长期运行提示**：服务内置内核级单实例锁（重复执行 `./LiteSDR.sh` 不会拉起冲突实例，CLI 也会自动发现实际运行端口）；采用纯 Web Audio 实时分块流（无浏览器监听时跳过循环监听解调与无头巡逻 FFT，零声卡依赖，也可直接 `curl -s http://HOST:8080/api/audio/stream?source=live` 拉取 48 kHz 单声道 `s16le` 实时音频流）；RTL-SDR 发生 USB 断流或巡逻静默卡死时会自动退避重连并恢复循环监听。

## 核心功能

### 📻 实时监听
- **实时频谱 + 瀑布图**：支持 1× ~ 32× 无损缩放、点击 0 延迟数字 VFO 调频、拖动平移频段与自适应亮度范围；支持自由选区 / 居中锁定双调谐模式。
- **全频段标尺（0.5 ~ 1785 MHz）**：内置 129 段 ITU 3 区 / 中国无线电频率划分标尺（覆盖中短波、广播、航空、业余、海事、ISM 与 L 波段卫星/射电天文），支持一键开关、悬停详情与 `settings.json` 自定义标注。
- **纯物理信号识别与可信度评估**：独立于当前所选解调模式，直接分析底层原始射频特征（零神经网络），自动识别 WFM/NFM/AM/SSB/CW/FSK/ASK、空载波及周期脉冲/梳状/漂移等干扰；采用 2.5 秒累积防抖锁定，在 S-Meter 实时展示类型、可信度与物理依据，并支持扩展自定义信号画像。
- **按位调频数字屏**：悬停频率任意一位数字滚动滚轮即可按位步进，或直接输入 `98.5` / `433.92M` / `145000k`。
- **6 种解调模式与自适应带宽**：支持 `WFM`（50µs 去加重）、`NFM`（去 CTCSS 嗡嗡声）、`AM`（平滑 AGC）、`USB`、`LSB`、`CW`，支持手动无极调宽与基于实测占用带宽的一键自动滤波。
- **快捷工具**：频段一键扫台、静噪 (SQL) + 实时 S-Meter、常用频段预设、本地收藏夹（`bookmarks.json`）及全部参数持久化。
- **常驻滚动预录 + 连续录制**：默认后台滚动缓存过去 N 秒原始 IQ 与音频，支持一键回溯保存或接续连续录制（全视宽 `cu8` / 跟随 VFO 窄带 `ci16` 双模式，保存 `.wav + .sdrraw`）。

### 🛡️ 循环监听（无人值守巡检）
- **多模式自动值守**：支持**多频段循环巡逻**（内置常用频段 + 自定义频段）、**当前视宽守候**、**收藏频点轮询**三种方式。
- **自动 CFAR 门限与基线学习**：按频段实时统计底噪与波动，支持「突发/新出现信号」「强信号」「灵敏全捕捉」三种触发策略；门限默认自动分析，也可在面板切到**手动门限**分别设置底噪基准、门限与强信号门限（滚轮/↑↓ 微调，强门限自动不低于普通门限），并可维护可编辑的**噪音屏蔽名单**。
- **两级物理干扰净化**：与触发策略正交，支持「仅标注 / 标准净化 / 严格纯净」三档；先做宽带快筛，再在录制 1.5 秒处复核拦截高置信度干扰或空载波并施加临时冷却（不污染永久屏蔽名单）。
- **组合语音识别过滤等级**：`noise_filter_mode=speech` 作为「信号识别与过滤策略」的最高档，与触发策略正交（触发仍由突发/强信号/全捕捉决定）：在标准物理净化后，对原生 SigMF IQ 捕获自动按模式离线解调（NFM/AM/WFM/SSB）→ Silero VAD 确认真实语音，通过者保留为原生 IQ 事件并自动生成试听 WAV，非语音丢弃并临时冷却。识别模型与 AI 降噪一样按需管理：模型权重不入库，通过专属模型接口/面板下载（`sherpa-onnx` 为可选依赖，安装命令 `pip install sherpa-onnx`，Silero VAD 约 0.6 MB）；未安装运行库或模型时无法启用该过滤档，并给出明确提示。
- **原始 IQ 归档与即时试听**：命中信号自动录制为标准 SigMF 格式（`.sigmf-data` + `.sigmf-meta`）并附带信号可信度体检标签，锁定录制时可实时监听出声；归档列表支持事后切换解调模式试听与一键下载音频 / 原始 IQ。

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

- **直接跑满硬件上限**：插入 USB 后 `./LiteSDR.sh` 优先加载内置 `librtlsdr`，无需 `sudo`、无需安装系统 `rtl-sdr` 或手动黑名单，直接支持 **0.5 MHz ~ 1766 MHz**（Blog V4 自动切换内置 HF 上变频器）、**29 档手动 RF 增益 + AGC**、**硬件 IF 带宽无极调节**与 **2.40 MHz 采样率**。
- **Linux 内核 V4L2 (`/dev/swradio0`) 降级后备**：仅在内置库无法加载（如非 x86_64 架构）或 USB 权限受限时自动回退（受限于 ≥50 MHz 且无手动增益）。
- **其他平台说明**：
  - ARM64 / 树莓派等非 x86_64 平台：安装系统库 `sudo apt install librtlsdr0` 即可自动识别。
  - 无桌面环境的纯 SSH 服务器（无 `systemd-logind` 的 `uaccess` 授权）：添加 udev 规则 `SUBSYSTEM=="usb", ATTRS{idVendor}=="0bda", ATTRS{idProduct}=="2838", MODE="0666"` 并重新插拔。

## 运行测试

单元测试覆盖频段表、DSP 解调/扫台、物理信号识别器、SQLite 存储与 Web API，无需连接 RTL-SDR 硬件即可运行：

```bash
python3 -m unittest discover -s tests -v
```
