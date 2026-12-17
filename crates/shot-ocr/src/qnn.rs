//! 【文字识别引擎】【NPU封装】通过 QNN HTP 与 ONNX Runtime EP 执行固定形状的 PP-OCRv5 检测与识别

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::EngineError;

#[repr(C)]
struct MsQnn {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn msqnn_open(
        det_model: *const c_char,
        rec_models: *const *const c_char,
        rec_count: usize,
        qnn_dir: *const c_char,
        dsp_dir: *const c_char,
        ort_lib: *const c_char,
        perf_mode: *const c_char,
        err: *mut c_char,
        errlen: usize,
    ) -> *mut MsQnn;
    fn msqnn_rec_count(handle: *mut MsQnn) -> c_int;
    fn msqnn_detect(
        handle: *mut MsQnn,
        input: *const f32,
        in_len: usize,
        output: *mut f32,
        out_cap: usize,
        out_len: *mut usize,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;
    fn msqnn_recognize(
        handle: *mut MsQnn,
        input: *const f32,
        in_len: usize,
        output: *mut f32,
        out_cap: usize,
        out_len: *mut usize,
        err: *mut c_char,
        errlen: usize,
    ) -> c_int;
    fn msqnn_shapes(
        handle: *mut MsQnn,
        which: c_int,
        in_dims: *mut i64,
        in_rank: *mut c_int,
        out_dims: *mut i64,
        out_rank: *mut c_int,
    );
    fn msqnn_close(handle: *mut MsQnn);
}

#[derive(Debug, Clone)]
pub(crate) struct RuntimePaths {
    pub qnn_dir: PathBuf,
    pub dsp_dir: PathBuf,
    pub ort_lib: PathBuf,
}

fn nonempty_env(key: &str) -> Option<PathBuf> {
    std::env::var_os(key)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

/// 【NPU】【运行库定位】按显式环境变量、TB522FU 已装包与用户图库运行时顺序返回完整路径集合
pub(crate) fn runtime_paths() -> Option<RuntimePaths> {
    let root = nonempty_env("MARK_SHOT_NPU_ROOT");
    let qnn_dir = nonempty_env("MARK_SHOT_NPU_QNN_DIR");
    let dsp_dir = nonempty_env("MARK_SHOT_NPU_DSP_DIR");
    let ort_lib = nonempty_env("MARK_SHOT_NPU_ORT_LIB");
    let candidates = [
        (
            qnn_dir
                .clone()
                .or_else(|| root.as_ref().map(|root| root.join("qnn")))
                .unwrap_or_else(|| PathBuf::from("/usr/local/lib/wowtype-npu/qnn")),
            dsp_dir
                .clone()
                .or_else(|| root.as_ref().map(|root| root.join("dsp")))
                .unwrap_or_else(|| PathBuf::from("/usr/local/lib/wowtype-npu/dsp")),
            ort_lib
                .clone()
                .or_else(|| {
                    root.as_ref()
                        .map(|root| root.join("ort").join("libonnxruntime.so"))
                })
                .unwrap_or_else(|| {
                    PathBuf::from("/usr/local/lib/wowtype-npu/ort/libonnxruntime.so")
                }),
        ),
        (
            PathBuf::from("/usr/local/lib/wowtype-npu/qnn"),
            PathBuf::from("/usr/local/lib/wowtype-npu/dsp"),
            PathBuf::from("/usr/local/lib/wowtype-npu/ort/libonnxruntime.so"),
        ),
        (
            PathBuf::from("/usr/lib/gaze/qnn"),
            PathBuf::from("/usr/lib/gaze/dsp"),
            PathBuf::from("/usr/lib/gaze/libonnxruntime.so"),
        ),
    ];
    candidates
        .into_iter()
        .find(|(qnn, dsp, ort)| {
            qnn.join("libQnnHtp.so").is_file()
                && qnn.join("libonnxruntime_providers_qnn.so").is_file()
                && dsp.join("fastrpc_shell_unsigned_3").is_file()
                && ort.is_file()
        })
        .map(|(qnn_dir, dsp_dir, ort_lib)| RuntimePaths {
            qnn_dir,
            dsp_dir,
            ort_lib,
        })
}

/// 【NPU】【可用检查】无参数，仅检查本机运行库文件存在，不初始化 QNN 或访问设备
pub fn available() -> bool {
    cfg!(target_arch = "aarch64") && runtime_paths().is_some()
}

fn cstr(path: &Path, what: &str) -> Result<CString, EngineError> {
    let text = path
        .to_str()
        .ok_or_else(|| EngineError::new(format!("{what} 路径不是 UTF-8: {}", path.display())))?;
    CString::new(text).map_err(|_| EngineError::new(format!("{what} 路径包含 NUL")))
}

fn shape_to_usize(dims: &[i64], what: &str) -> Result<Vec<usize>, EngineError> {
    dims.iter()
        .map(|&dim| {
            usize::try_from(dim)
                .ok()
                .filter(|value| *value > 0)
                .ok_or_else(|| EngineError::new(format!("{what} 形状含非法维度 {dim}")))
        })
        .collect()
}

#[derive(Clone)]
struct RecModel {
    in_shape: Vec<usize>,
    out_shape: Vec<usize>,
    in_len: usize,
    out_len: usize,
}

pub(crate) struct QnnEngine {
    raw: *mut MsQnn,
    lock: Mutex<()>,
    det_in_shape: Vec<usize>,
    det_out_shape: Vec<usize>,
    recs: Vec<RecModel>,
    det_out_len: usize,
}

// QNN 会话只在 lock 保护下串行访问；OcrBackend 只要求 Send，不要求共享并发执行。
unsafe impl Send for QnnEngine {}

impl QnnEngine {
    /// 【NPU】【引擎加载】按 det 与多个识别宽度 ONNX 模型创建 QNN HTP 会话并记录固定输入输出形状
    pub(crate) fn load(detector: &Path, recognizers: &[PathBuf]) -> Result<Self, EngineError> {
        if recognizers.is_empty() {
            return Err(EngineError::new("QNN OCR 至少需要一个识别模型"));
        }
        let paths = runtime_paths().ok_or_else(|| {
            EngineError::new(
                "QNN HTP 运行库不可用：缺少 libQnnHtp.so / libonnxruntime_providers_qnn.so / fastrpc shell / libonnxruntime.so",
            )
        })?;
        let det = cstr(detector, "检测模型")?;
        let recs = recognizers
            .iter()
            .map(|path| cstr(path, "识别模型"))
            .collect::<Result<Vec<_>, _>>()?;
        let rec_ptrs = recs.iter().map(|path| path.as_ptr()).collect::<Vec<_>>();
        let qnn = cstr(&paths.qnn_dir, "QNN 目录")?;
        let dsp = cstr(&paths.dsp_dir, "DSP 目录")?;
        let ort = cstr(&paths.ort_lib, "ONNX Runtime")?;
        let perf = std::env::var("MARK_SHOT_NPU_PERF")
            .ok()
            .map(|value| value.trim().to_owned())
            .filter(|value| {
                !value.is_empty()
                    && value
                        .chars()
                        .all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
            })
            .unwrap_or_else(|| "burst".to_owned());
        let perf = CString::new(perf).map_err(|_| EngineError::new("性能模式包含 NUL"))?;
        let mut err = [0 as c_char; 512];
        let raw = unsafe {
            msqnn_open(
                det.as_ptr(),
                rec_ptrs.as_ptr(),
                rec_ptrs.len(),
                qnn.as_ptr(),
                dsp.as_ptr(),
                ort.as_ptr(),
                perf.as_ptr(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if raw.is_null() {
            let message = unsafe { CStr::from_ptr(err.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            return Err(EngineError::new(format!(
                "QNN HTP 会话初始化失败: {message}"
            )));
        }

        let parsed = (|| -> Result<_, EngineError> {
            let mut det_in = [0i64; 8];
            let mut det_out = [0i64; 8];
            let mut det_in_rank = 0;
            let mut det_out_rank = 0;
            unsafe {
                msqnn_shapes(
                    raw,
                    0,
                    det_in.as_mut_ptr(),
                    &mut det_in_rank,
                    det_out.as_mut_ptr(),
                    &mut det_out_rank,
                );
            }
            let det_in_shape = shape_to_usize(&det_in[..det_in_rank.max(0) as usize], "det 输入")?;
            let det_out_shape =
                shape_to_usize(&det_out[..det_out_rank.max(0) as usize], "det 输出")?;
            if det_in_shape.len() != 4 || det_out_shape.len() < 4 {
                return Err(EngineError::new(format!(
                    "QNN OCR 检测形状不受支持，实际 det_in={det_in_shape:?} det_out={det_out_shape:?}"
                )));
            }
            let rec_count = unsafe { msqnn_rec_count(raw) }.max(0) as usize;
            if rec_count == 0 {
                return Err(EngineError::new("QNN OCR 未加载识别模型"));
            }
            let mut models = Vec::with_capacity(rec_count);
            for index in 0..rec_count {
                let mut rec_in = [0i64; 8];
                let mut rec_out = [0i64; 8];
                let mut rec_in_rank = 0;
                let mut rec_out_rank = 0;
                unsafe {
                    msqnn_shapes(
                        raw,
                        (index + 1) as c_int,
                        rec_in.as_mut_ptr(),
                        &mut rec_in_rank,
                        rec_out.as_mut_ptr(),
                        &mut rec_out_rank,
                    );
                }
                let in_shape = shape_to_usize(&rec_in[..rec_in_rank.max(0) as usize], "rec 输入")?;
                let out_shape =
                    shape_to_usize(&rec_out[..rec_out_rank.max(0) as usize], "rec 输出")?;
                if in_shape.len() != 4 || out_shape.len() < 3 {
                    return Err(EngineError::new(format!(
                        "QNN OCR 识别形状不受支持，实际 rec_in={in_shape:?} rec_out={out_shape:?}"
                    )));
                }
                let in_len = in_shape.iter().product();
                let out_len = out_shape.iter().product();
                models.push(RecModel {
                    in_shape,
                    out_shape,
                    in_len,
                    out_len,
                });
            }
            models.sort_by_key(|model| (model.in_shape[3], model.in_len));
            models.dedup_by_key(|model| model.in_len);
            Ok((det_in_shape, det_out_shape, models))
        })();
        let (det_in_shape, det_out_shape, recs) = match parsed {
            Ok(shapes) => shapes,
            Err(error) => {
                unsafe { msqnn_close(raw) };
                return Err(error);
            }
        };
        let det_out_len = det_out_shape.iter().product();
        Ok(Self {
            raw,
            lock: Mutex::new(()),
            det_in_shape,
            det_out_shape,
            recs,
            det_out_len,
        })
    }

    pub(crate) fn detect_input(&self) -> (u32, u32) {
        (self.det_in_shape[2] as u32, self.det_in_shape[3] as u32)
    }

    /// 【NPU】【识别宽度列表】按输入宽度升序返回可用固定高度与宽度
    pub(crate) fn recognize_inputs(&self) -> Vec<(u32, u32)> {
        self.recs
            .iter()
            .map(|model| (model.in_shape[2] as u32, model.in_shape[3] as u32))
            .collect()
    }

    fn run(
        &self,
        which: c_int,
        input: &[f32],
        expected_input: usize,
        out_len: usize,
    ) -> Result<Vec<f32>, EngineError> {
        if input.len() != expected_input {
            return Err(EngineError::new(format!(
                "QNN 输入元素数不匹配: {} != {expected_input}",
                input.len()
            )));
        }
        let _guard = self.lock.lock().unwrap_or_else(|error| error.into_inner());
        let mut output = vec![0.0f32; out_len];
        let mut actual = 0usize;
        let mut err = [0 as c_char; 512];
        let rc = unsafe {
            let call = if which == 0 {
                msqnn_detect
            } else {
                msqnn_recognize
            };
            call(
                self.raw,
                input.as_ptr(),
                input.len(),
                output.as_mut_ptr(),
                output.len(),
                &mut actual,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            let message = unsafe { CStr::from_ptr(err.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            return Err(EngineError::new(format!("QNN OCR 推理失败: {message}")));
        }
        if actual != out_len {
            output.truncate(actual.min(out_len));
        }
        Ok(output)
    }

    pub(crate) fn detect(&self, input: Vec<f32>) -> Result<(Vec<usize>, Vec<f32>), EngineError> {
        let expected = self.det_in_shape.iter().product();
        let output = self.run(0, &input, expected, self.det_out_len)?;
        Ok((self.det_out_shape.clone(), output))
    }

    pub(crate) fn recognize(&self, input: Vec<f32>) -> Result<(Vec<usize>, Vec<f32>), EngineError> {
        let model = self
            .recs
            .iter()
            .find(|model| model.in_len == input.len())
            .cloned()
            .ok_or_else(|| {
                EngineError::new(format!(
                    "没有匹配输入元素数的 QNN 识别模型: {}",
                    input.len()
                ))
            })?;
        let output = self.run(1, &input, model.in_len, model.out_len)?;
        Ok((model.out_shape, output))
    }
}

impl Drop for QnnEngine {
    fn drop(&mut self) {
        unsafe { msqnn_close(self.raw) };
    }
}
