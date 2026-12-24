# Dux / 平板本地分支说明

本分支基于 `jswysnemc/mark-shot` 0.2.9，增加以下面向 Dux Shell / Y900 平板的能力：

## 1. 原生 Wayland 触摸

- 截图覆盖层、设置/对话框/结果窗口（原生 xdg 窗口）、贴图窗口（layer-shell 与 xdg 窗口）均支持 `wl_touch`。
- 单指映射为左键按下/移动/抬起；第二根手指按下时忽略，触控取消时释放按键状态。
- 贴图窗口支持双指轻点（第一指未移动时第二指按下）打开右键菜单。
- 设置窗口可点按、拖动滚动条与侧栏；贴图窗口可单指拖动。
- 触摸事件不会改写鼠标焦点/光标协议状态，避免 niri 在触摸时隐藏指针导致的 implicit grab 丢失。

## 2. 拖动性能（Y900 3840×2560 3x）

- 修复 Wayland 输出逻辑尺寸取整（`1280×853 × 3 = 3840×2559`）与真实捕获网格（`3840×2560`）不一致导致原生场景/快速拖动路径被关闭的问题。现在放置尺寸优先采用输出当前物理模式与真实捕获帧尺寸。
- 选区拖动只提交「旧/新选区对称差条带 + 合并后的四条边框/把手窄带」，不再对整个选区取包围盒。
- 快速边框/把手直接绘入按损坏范围裁切的透明缓冲，避免逐边带、逐把手临时位图。
- 拖工具条分别提交旧/新工具栏矩形，不取跨屏包围盒。
- 可选调试：`MARK_SHOT_TRACE_FRAMES=1` 会把每帧 `fast/rects/area/chrome_us/stage_us/render_us/frame_us` 写入日志；`MARK_SHOT_FAST_DRAG=0` 可关闭快速路径做 A/B 对比。

## 3. matugen / Dux 主题

- `contrib/matugen/mark-shot.toml` 把 Dux/Material 配色映射到 `[ui]`、`[theme]`、`[toolbar]`、`[settings_panel]`、`[selection]`、`[annotations.handles]`。
- `scripts/mark-shot-matugen-merge.py` 只更新模板中的键，保留其它配置与注释；首次生成 `config.toml` 前会备份旧 `config.json`。
- 自定义主题下工具栏、菜单、窗口、设置面板、选区尺寸 HUD、开关与微徽标都从解析后的 `theme` 角色派生，不再使用硬编码青绿色；未自定义主题时保持原版明暗配色。

## 4. Y900 NPU OCR（QNN HTP）

### 运行条件

- ARM64 Linux，高通 QNN HTP 运行库（当前 Y900 已安装 `wowtype-npu`，路径 `/usr/local/lib/wowtype-npu/{qnn,dsp,ort}`）。
- `tb522fu-npu-ready@<user>.service` 已为当前用户授予 `/dev/fastrpc-cdsp` 读写权限。
- 系统 ONNX Runtime 1.32+（`/usr/local/lib/wowtype-npu/ort/libonnxruntime.so`）。

可用环境变量覆盖路径：

- `MARK_SHOT_NPU_ROOT`：根目录，下面需有 `qnn/`、`dsp/`、`ort/libonnxruntime.so`
- `MARK_SHOT_NPU_QNN_DIR`、`MARK_SHOT_NPU_DSP_DIR`、`MARK_SHOT_NPU_ORT_LIB`
- `MARK_SHOT_NPU_PERF`：QNN HTP 性能模式，默认 `burst`

### 模型文件

在 `~/.local/share/mark-shot/models/` 放置（与 MNN 模型同一目录）：

- 必需：`PP-OCRv5_mobile_det.onnx`（或已编译 `PP-OCRv5_mobile_det.htp.onnx`）、`PP-OCRv5_mobile_rec.onnx`（或 `.htp.onnx`）
- 可选多宽度识别模型（显著改善长行准确度）：`PP-OCRv5_mobile_rec_640.onnx`、`_960`、`_1280`、`_1920` 及其 `.htp.onnx` 编译版
- MNN 回退资源：`PP-OCRv5_mobile_det.mnn`、`PP-OCRv5_mobile_rec.mnn`、`ppocr_keys_v5.txt`（以及 `~/.local/state/mark-shot/ocr-model` 中的 `chinese`）

说明：`shot-ocr` 会自动优先加载 `.htp.onnx` 上下文模型；没有编译版时会用原始固定形状 ONNX 首次加载并编译。生成固定宽度的静态 ONNX 时把输入形状改为 `[1,3,48,W]`；`QNN HTP` 不支持动态宽度，所以长文本需要匹配更宽的固定模型。当前选择策略会在 320 / 640 / 960 / 1280 / 1920 中选用能容纳当前裁切宽高比的最小宽度。

### 配置

`~/.config/mark-shot/config.toml`：

```toml
[ocr]
mode = "daemon"
device = "npu"
daemon_idle_secs = 900
```

`device = "auto"` 时，ARM64 且检测到 QNN 运行库与伴随 ONNX 模型会自动选择 NPU，失败则回退 MNN CPU；`device = "cpu"` 可强制 CPU。

## 5. 构建

```sh
cargo build --release --locked --bin mark-shot
# 指定 OCR GPU Vulkan 可选：cargo build --release --features ocr-gpu
```

QNN C 适配层位于 `crates/shot-ocr/csrc/qnn_ocr.c`，通过 `dlopen` 加载 ONNX Runtime 与 QNN，不产生链接期依赖；非 ARM64 构建会编译但运行时不选择 NPU。

## 6. 录屏与 GIF 导出修复（媒体库 + 会话）

涉及 `crates/shot-media/native/` 与 `src/features/recording/session/mod.rs`；对外 `ms_export` ABI 不变。修改媒体库 C 代码后需重新构建媒体库（`bash scripts/media/build-libraries.sh linux`，或随 `scripts/packaging/build_linux.sh` 一并构建）；修改 `session/mod.rs` 需一并重编主程序。

### 硬件 VAAPI H.264 编码可用性（`encoder.c`、`video.c`、`dmabuf.c`、`session/mod.rs`）

本机 `qcom-va-driver` / VAAPI 驱动不暴露 packed sequence headers（日志 `No global header will be written`），若打开编码器就写 MP4 头会写出空 `avcC`，导致后续 GIF 导出报 `Invalid data found when processing input`。现在：

- **延迟写容器头**：首个视频压缩包到达才写 fragmented MP4 头；之前的音频包先排队，写头后按序冲刷，保证音频时间戳不乱。
- **带内 SPS/PPS 提取**：硬件编码器未在 `extradata` 提供 SPS/PPS 时，从首包 Annex-B 码流中解析 SPS（type 7）/PPS（type 8）拼入 `codecpar->extradata`（带填充），让 `avcC` 完整可解码；仍拿不到时明确报错而不是产出坏 MP4。
- **编码器尺寸回退**：编码器拒绝超限尺寸（如 Iris 上限 3840×2160、OpenH264 宏块限制）时，按等比缩小到上限内的偶数尺寸重试（保留 `source_width/source_height` 与编码尺寸区分，`dmabuf` 与 `sws` 裁剪同步处理）；VAAPI 初始化失败优先保留 VAAPI 错误而非被 NVENC 覆盖。
- **GIF 录制采集策略**：GIF 界面隐藏编码器选项，会话在 GIF 模式下采集 CPU 帧并按 `auto` 顺序尝试编码器（用户显式 `software` 时强制软件），不再硬套可能失败的硬件上传路径。

### GIF 导出与 screenrec-menu 同路线（`gif.c`、`export.c`）

- 宽度上限默认 720px，只缩小不放大（`scale` + `lanczos`），解决 3K/4K 原尺寸 GIF 上百 MB 的问题。
- 帧率吸附到 `100/n` 厘秒可精确表示的值，避免 30fps 被取整成 3cs 后快放 11%。
- 调色板改为 `palettegen=max_colors:stats_mode=diff` + `paletteuse:diff_mode=rectangle`；色数 ≥128 关闭抖动，<128 色使用固定 `bayer` 抖动，避免误差扩散噪声破坏 GIF 透明差分与 LZW 压缩。
- 默认 12 MiB 体积预算（环境变量 `MARK_SHOT_GIF_TARGET_MB` 可调，单位 MB，0 为不限），超出预算按 screenrec-menu 的体积预测模型降档（先色数、再分辨率、最后帧率），最多 3 遍；重压失败保留上一档已生成成品。
- 每遍编码后若系统存在 `gifsicle`，在子进程执行 `gifsicle -O3` 合并帧间差分，只有更小才替换。
