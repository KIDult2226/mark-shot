//! 【文字识别引擎】【核心封装】基于 MNN 运行时实现 PP-OCRv5 文本检测、透视裁切与 CTC 识别

mod crop;
mod ctc;
mod dbnet;
mod mnn;
mod preprocess;
#[cfg(unix)]
mod qnn;
#[cfg(test)]
mod tests;

use std::fmt;
use std::path::{Path, PathBuf};

use image::RgbImage;

pub use crop::crop_rotated_quad;
pub use ctc::{Charset, Recognition};
pub use dbnet::{DetectConfig, DetectionBox};
pub use mnn::Device;

/// 【文字识别引擎】【NPU可用】无参数，返回当前构建与运行库是否支持 QNN HTP，不初始化会话
pub fn npu_available() -> bool {
    #[cfg(unix)]
    {
        qnn::available()
    }
    #[cfg(not(unix))]
    {
        false
    }
}

/// 【文字识别引擎】【错误类型】统一封装运行时、模型加载、字典解析与推理阶段错误
#[derive(Debug)]
pub struct EngineError(String);

impl EngineError {
    /// 【文字识别引擎】【错误构造】接收可读文本 message 并封装为引擎错误
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for EngineError {
    /// 【文字识别引擎】【错误格式化】将内部错误信息写入 formatter
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for EngineError {}

/// 【文字识别引擎】【构建配置】控制 MNN 推理设备、线程数、检测参数与 GPU 缓存目录
#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub device: Device,
    pub threads: usize,
    pub detect: DetectConfig,
    pub gpu_cache_dir: Option<PathBuf>,
}

impl Default for EngineConfig {
    /// 【文字识别引擎】【默认配置】返回 CPU 4 线程与标准 PP-OCRv5 检测参数
    fn default() -> Self {
        Self {
            device: Device::Cpu,
            threads: 4,
            detect: DetectConfig::default(),
            gpu_cache_dir: None,
        }
    }
}

enum Sessions {
    Mnn {
        detector: mnn::Session,
        recognizer: mnn::Session,
    },
    #[cfg(unix)]
    Qnn(qnn::QnnEngine),
}

/// 【文字识别引擎】【引擎实例】持有 DBNet 检测模型、CTC 识别模型与字符集
pub struct Engine {
    sessions: Sessions,
    charset: Charset,
    detect_config: DetectConfig,
    backend_name: &'static str,
}

impl Engine {
    /// 【文字识别引擎】【创建引擎】加载 detector_path、recognizer_path 与 dict_path，按 config 初始化 MNN 会话并返回引擎实例
    pub fn load(
        detector_path: &Path,
        recognizer_path: &Path,
        dict_path: &Path,
        config: EngineConfig,
    ) -> Result<Self, EngineError> {
        // 1. 【文字识别引擎】【创建引擎】初始化 MNN 运行时与后端策略
        let (runtime, backend_name) = mnn::create_runtime(
            config.device,
            config.threads,
            config.gpu_cache_dir.as_deref(),
        )?;
        // 2. 【文字识别引擎】【创建引擎】分别加载检测与识别 MNN 模型文件
        let detector = mnn::Session::load(&runtime, detector_path)?;
        let recognizer = mnn::Session::load(&runtime, recognizer_path)?;
        // 3. 【文字识别引擎】【创建引擎】解析字典文件构建 CTC 字符集
        let charset = Charset::from_file(dict_path)?;
        Ok(Self {
            sessions: Sessions::Mnn {
                detector,
                recognizer,
            },
            charset,
            detect_config: config.detect,
            backend_name,
        })
    }

    /// 【文字识别引擎】【创建NPU引擎】加载固定形状 ONNX 检测模型与多个识别宽度模型并初始化 QNN HTP 会话
    #[cfg(unix)]
    pub fn load_qnn(
        detector_onnx: &Path,
        recognizer_onnx: &[PathBuf],
        dict_path: &Path,
        detect: DetectConfig,
    ) -> Result<Self, EngineError> {
        let engine = qnn::QnnEngine::load(detector_onnx, recognizer_onnx)?;
        let charset = Charset::from_file(dict_path)?;
        Ok(Self {
            sessions: Sessions::Qnn(engine),
            charset,
            detect_config: detect,
            backend_name: "qnn-htp",
        })
    }

    /// 【文字识别引擎】【创建NPU引擎】非 Unix 平台明确拒绝而非回退到 CPU
    #[cfg(not(unix))]
    pub fn load_qnn(
        _detector_onnx: &Path,
        _recognizer_onnx: &[PathBuf],
        _dict_path: &Path,
        _detect: DetectConfig,
    ) -> Result<Self, EngineError> {
        Err(EngineError::new(
            "QNN HTP backend is unavailable on this platform",
        ))
    }

    /// 【文字识别引擎】【运行时版本】无参数，返回当前静态链接的原生 MNN 库版本号
    pub fn runtime_version() -> String {
        mnn::native_version()
    }

    /// 【文字识别引擎】【后端标识】无参数，返回当前会话实际使用的设备后端名称
    pub fn backend_name(&self) -> &'static str {
        self.backend_name
    }

    /// 【文字识别引擎】【文本检测】对输入 RGB 图像 img 执行 DBNet 推理与后处理，返回原图坐标系下的文本框列表
    pub fn detect(&self, img: &RgbImage) -> Result<Vec<DetectionBox>, EngineError> {
        if img.width() == 0 || img.height() == 0 {
            return Ok(Vec::new());
        }
        // 1. 【文字识别引擎】【文本检测】按后端固定或动态网格准备图像并执行检测模型推理
        let (shape, prob_map, valid_width, valid_height) = match &self.sessions {
            Sessions::Mnn { detector, .. } => {
                let prepared = preprocess::prepare_detection(img, self.detect_config.max_side_len);
                let (valid_width, valid_height) = (prepared.valid_width, prepared.valid_height);
                let (shape, prob_map) = detector.run_nchw(
                    [
                        1,
                        3,
                        prepared.padded_height as usize,
                        prepared.padded_width as usize,
                    ],
                    prepared.tensor,
                )?;
                (shape, prob_map, valid_width, valid_height)
            }
            #[cfg(unix)]
            Sessions::Qnn(engine) => {
                let (width, height) = engine.detect_input();
                let prepared = preprocess::prepare_detection_fixed(img, width, height);
                let (valid_width, valid_height) = (prepared.valid_width, prepared.valid_height);
                let (shape, prob_map) = engine.detect(prepared.tensor)?;
                (shape, prob_map, valid_width, valid_height)
            }
        };
        let (out_h, out_w) = dbnet::output_dimensions(&shape)?;
        // 2. 【文字识别引擎】【文本检测】提取连通域外轮廓、计算框置信度并做 unclip 扩展映射回原图
        Ok(dbnet::extract_boxes(
            &prob_map,
            dbnet::MapGeometry {
                map_w: out_w,
                map_h: out_h,
                valid_w: valid_width,
                valid_h: valid_height,
                orig_w: img.width(),
                orig_h: img.height(),
            },
            &self.detect_config,
        ))
    }

    /// 【文字识别引擎】【单行识别】对单行 RGB 图像 crop 执行 CTC 识别，返回文本、平均置信度与逐字符归一化横坐标
    pub fn recognize(&self, crop: &RgbImage) -> Result<Recognition, EngineError> {
        if crop.width() == 0 || crop.height() == 0 {
            return Ok(Recognition::default());
        }
        // 1. 【文字识别引擎】【单行识别】按后端动态或固定宽度准备张量并执行识别模型推理
        match &self.sessions {
            Sessions::Mnn { recognizer, .. } => {
                let prepared = preprocess::prepare_recognition(crop);
                let (shape, logits) = recognizer.run_nchw(
                    [1, 3, prepared.height as usize, prepared.width as usize],
                    prepared.tensor,
                )?;
                // 2. 【文字识别引擎】【单行识别】贪心 CTC 解码并计算逐字符在原裁切图内的归一化位置
                ctc::decode(&logits, &shape, &self.charset, prepared.valid_width_ratio)
            }
            #[cfg(unix)]
            Sessions::Qnn(engine) => {
                let choices = engine.recognize_inputs();
                let (_, first_height) = *choices.first().ok_or_else(|| {
                    EngineError::new("QNN OCR has no recognition model available")
                })?;
                let needed = (u64::from(crop.width()) * u64::from(first_height))
                    .div_ceil(u64::from(crop.height().max(1)))
                    .max(1) as u32;
                let (height, width) = choices
                    .iter()
                    .copied()
                    .find(|(_, width)| *width >= needed)
                    .unwrap_or_else(|| *choices.last().expect("choices is nonempty"));
                let prepared = preprocess::prepare_recognition_fixed(crop, width, height);
                let (shape, logits) = engine.recognize(prepared.tensor)?;
                ctc::decode(&logits, &shape, &self.charset, prepared.valid_width_ratio)
            }
        }
    }
}
