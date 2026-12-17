// ONNX Runtime + QNN HTP (Hexagon NPU) backend for PP-OCRv5 detection/recognition.
//
// ONNX Runtime is loaded with dlopen so the mark-shot binary has no link-time
// dependency on the vendor runtime. The QNN EP plugin, HTP backend and DSP
// libraries are still expected to be supplied by the device's QNN package
// (for Y900: /usr/local/lib/wowtype-npu or /usr/local/lib/y900-gallery).

#define _POSIX_C_SOURCE 200809L
#include <dlfcn.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "onnxruntime_c_api.h"

typedef struct MsIo {
    OrtSession *session;
    char *in_name;
    char *out_name;
    OrtValue *input;
    float *input_data;
    size_t in_len;
    int64_t in_dims[8];
    size_t in_rank;
    int64_t out_dims[8];
    size_t out_rank;
    size_t out_len;
} MsIo;

#define MS_QNN_MAX_REC 8

typedef struct MsQnn {
    const OrtApi *ort;
    OrtEnv *env;
    OrtAllocator *alloc;
    MsIo det;
    MsIo rec[MS_QNN_MAX_REC];
    size_t rec_count;
} MsQnn;

static void set_err(char *err, size_t errlen, const char *fmt, ...) {
    if (!err || errlen == 0) {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
}

static int ort_failed(const OrtApi *ort, OrtStatus *status, const char *what,
                      char *err, size_t errlen) {
    if (!status) {
        return 0;
    }
    const char *message = ort ? ort->GetErrorMessage(status) : "unknown ORT error";
    set_err(err, errlen, "%s: %s", what, message ? message : "unknown");
    if (ort) {
        ort->ReleaseStatus(status);
    }
    return 1;
}

static int preload_lib(const char *dir, const char *name) {
    char path[1024];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    return dlopen(path, RTLD_NOW | RTLD_GLOBAL) != NULL;
}

static int configure_tensor(const OrtApi *ort, OrtTypeInfo *type,
                            ONNXTensorElementDataType *element,
                            int64_t *dims, size_t *rank, size_t *count,
                            char *err, size_t errlen, const char *what) {
    const OrtTensorTypeAndShapeInfo *info = NULL;
    if (ort_failed(ort, ort->CastTypeInfoToTensorInfo(type, &info),
                   what, err, errlen)) {
        return 1;
    }
    if (!info) {
        set_err(err, errlen, "%s: not a tensor", what);
        return 1;
    }
    if (ort_failed(ort, ort->GetTensorElementType(info, element),
                   what, err, errlen) ||
        ort_failed(ort, ort->GetDimensionsCount(info, rank),
                   what, err, errlen)) {
        return 1;
    }
    if (*element != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        set_err(err, errlen, "%s: expected fp32 tensor", what);
        return 1;
    }
    if (*rank == 0 || *rank > 8) {
        set_err(err, errlen, "%s: unsupported rank %zu", what, *rank);
        return 1;
    }
    if (ort_failed(ort, ort->GetDimensions(info, dims, *rank),
                   what, err, errlen) ||
        ort_failed(ort, ort->GetTensorShapeElementCount(info, count),
                   what, err, errlen)) {
        return 1;
    }
    for (size_t i = 0; i < *rank; i++) {
        if (dims[i] <= 0) {
            set_err(err, errlen, "%s: dynamic tensor dimension %lld",
                    what, (long long)dims[i]);
            return 1;
        }
    }
    return 0;
}

static int bind_io(MsQnn *h, MsIo *io, OrtSession *session,
                   char *err, size_t errlen, const char *what) {
    size_t input_count = 0, output_count = 0;
    if (ort_failed(h->ort, h->ort->SessionGetInputCount(session, &input_count),
                   what, err, errlen) ||
        ort_failed(h->ort, h->ort->SessionGetOutputCount(session, &output_count),
                   what, err, errlen)) {
        return 1;
    }
    if (input_count != 1 || output_count != 1) {
        set_err(err, errlen, "%s: expected 1 input and 1 output, got %zu/%zu",
                what, input_count, output_count);
        return 1;
    }
    io->session = session;
    if (ort_failed(h->ort,
                   h->ort->SessionGetInputName(session, 0, h->alloc, &io->in_name),
                   what, err, errlen) ||
        ort_failed(h->ort,
                   h->ort->SessionGetOutputName(session, 0, h->alloc, &io->out_name),
                   what, err, errlen)) {
        return 1;
    }
    OrtTypeInfo *type = NULL;
    ONNXTensorElementDataType element = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    if (ort_failed(h->ort, h->ort->SessionGetInputTypeInfo(session, 0, &type),
                   what, err, errlen)) {
        return 1;
    }
    int failed = configure_tensor(h->ort, type, &element, io->in_dims,
                                  &io->in_rank, &io->in_len, err, errlen, what);
    h->ort->ReleaseTypeInfo(type);
    if (failed) {
        return 1;
    }
    if (ort_failed(h->ort,
                   h->ort->CreateTensorAsOrtValue(h->alloc, io->in_dims,
                                                  io->in_rank, element, &io->input),
                   what, err, errlen) ||
        ort_failed(h->ort,
                   h->ort->GetTensorMutableData(io->input, (void **)&io->input_data),
                   what, err, errlen)) {
        return 1;
    }
    type = NULL;
    if (ort_failed(h->ort, h->ort->SessionGetOutputTypeInfo(session, 0, &type),
                   what, err, errlen)) {
        return 1;
    }
    failed = configure_tensor(h->ort, type, &element, io->out_dims,
                              &io->out_rank, &io->out_len, err, errlen, what);
    h->ort->ReleaseTypeInfo(type);
    return failed;
}

static OrtSession *create_session(MsQnn *h, const char *model, const char *backend,
                                  const char *perf, const OrtEpDevice *device,
                                  char *err, size_t errlen, const char *what) {
    OrtSessionOptions *options = NULL;
    OrtSession *session = NULL;
    if (ort_failed(h->ort, h->ort->CreateSessionOptions(&options),
                   what, err, errlen) ||
        ort_failed(h->ort, h->ort->SetIntraOpNumThreads(options, 2),
                   what, err, errlen) ||
        ort_failed(h->ort,
                   h->ort->AddSessionConfigEntry(options, "session.intra_op.allow_spinning", "0"),
                   what, err, errlen) ||
        ort_failed(h->ort,
                   h->ort->AddSessionConfigEntry(options, "session.disable_cpu_ep_fallback", "1"),
                   what, err, errlen)) {
        if (options) h->ort->ReleaseSessionOptions(options);
        return NULL;
    }
    const char *keys[] = {"backend_path", "soc_model", "htp_arch", "htp_performance_mode"};
    const char *values[] = {backend, "SM8750", "79", perf};
    if (ort_failed(h->ort,
                   h->ort->SessionOptionsAppendExecutionProvider_V2(
                       options, h->env, &device, 1, keys, values, 4),
                   what, err, errlen)) {
        h->ort->ReleaseSessionOptions(options);
        return NULL;
    }
    if (ort_failed(h->ort, h->ort->CreateSession(h->env, model, options, &session),
                   what, err, errlen)) {
        session = NULL;
    }
    h->ort->ReleaseSessionOptions(options);
    return session;
}

static int run_io(const OrtApi *ort, MsIo *io, const float *input, size_t in_len,
                  float *output, size_t out_cap, size_t *out_len,
                  char *err, size_t errlen, const char *what) {
    if (in_len != io->in_len) {
        set_err(err, errlen, "%s: input length %zu, expected %zu",
                what, in_len, io->in_len);
        return 1;
    }
    memcpy(io->input_data, input, in_len * sizeof(float));
    const char *input_names[] = {io->in_name};
    const OrtValue *input_values[] = {io->input};
    const char *output_names[] = {io->out_name};
    OrtValue *result = NULL;
    if (ort_failed(ort, ort->Run(io->session, NULL, input_names, input_values, 1,
                                 output_names, 1, &result),
                   what, err, errlen)) {
        return 1;
    }
    OrtTensorTypeAndShapeInfo *info = NULL;
    size_t count = 0;
    int failed = ort_failed(ort, ort->GetTensorTypeAndShape(result, &info),
                            what, err, errlen);
    if (!failed) {
        failed = ort_failed(ort, ort->GetTensorShapeElementCount(info, &count),
                            what, err, errlen);
    }
    if (info) {
        ort->ReleaseTensorTypeAndShapeInfo(info);
    }
    if (failed || count != io->out_len || out_cap < count) {
        if (!failed) {
            set_err(err, errlen, "%s: output length %zu, expected %zu (cap %zu)",
                    what, count, io->out_len, out_cap);
        }
        ort->ReleaseValue(result);
        return 1;
    }
    void *data = NULL;
    if (ort_failed(ort, ort->GetTensorMutableData(result, &data),
                   what, err, errlen)) {
        ort->ReleaseValue(result);
        return 1;
    }
    memcpy(output, data, count * sizeof(float));
    *out_len = count;
    ort->ReleaseValue(result);
    return 0;
}

void msqnn_close(MsQnn *h) {
    if (!h) {
        return;
    }
    const OrtApi *ort = h->ort;
    if (ort) {
        for (size_t i = 0; i <= h->rec_count; i++) {
            MsIo *io = i == 0 ? &h->det : &h->rec[i - 1];
            if (io->input) ort->ReleaseValue(io->input);
            if (io->session) ort->ReleaseSession(io->session);
            if (h->alloc) {
                if (io->in_name) h->alloc->Free(h->alloc, io->in_name);
                if (io->out_name) h->alloc->Free(h->alloc, io->out_name);
            }
        }
        if (h->env) ort->ReleaseEnv(h->env);
    }
    free(h);
}

MsQnn *msqnn_open(const char *det_model, const char *const *rec_models,
                  size_t rec_count, const char *qnn_dir, const char *dsp_dir,
                  const char *ort_lib, const char *perf_mode,
                  char *err, size_t errlen) {
    if (err && errlen) err[0] = '\0';
    if (!det_model || !*det_model || !rec_models || rec_count == 0 ||
        rec_count > MS_QNN_MAX_REC ||
        !qnn_dir || !*qnn_dir || !dsp_dir || !*dsp_dir ||
        !ort_lib || !*ort_lib) {
        set_err(err, errlen, "missing NPU path arguments");
        return NULL;
    }
    for (size_t i = 0; i < rec_count; i++) {
        if (!rec_models[i] || !*rec_models[i]) {
            set_err(err, errlen, "missing recognition model path");
            return NULL;
        }
    }
    if (!perf_mode || !*perf_mode) perf_mode = "burst";
    MsQnn *h = calloc(1, sizeof *h);
    if (!h) {
        set_err(err, errlen, "out of memory");
        return NULL;
    }
    setenv("ADSP_LIBRARY_PATH", dsp_dir, 1);
    setenv("DSP_LIBRARY_PATH", dsp_dir, 1);

    const char *preloads[] = {
        "libQnnSystem.so", "libQnnHtp.so", "libQnnHtpNetRunExtensions.so",
        "libQnnHtpPrepare.so", "libQnnHtpV79Stub.so", "libcdsprpc.so"
    };
    for (size_t i = 0; i < sizeof preloads / sizeof preloads[0]; i++) {
        (void)preload_lib(qnn_dir, preloads[i]);
    }

    void *lib = dlopen(ort_lib, RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        set_err(err, errlen, "dlopen %s: %s", ort_lib, dlerror());
        free(h);
        return NULL;
    }
    const OrtApiBase *(*get_base)(void) =
        (const OrtApiBase *(*)(void))dlsym(lib, "OrtGetApiBase");
    if (!get_base) {
        set_err(err, errlen, "OrtGetApiBase missing");
        free(h);
        return NULL;
    }
    const OrtApiBase *base = get_base();
    h->ort = base->GetApi(ORT_API_VERSION);
    if (!h->ort) {
        set_err(err, errlen, "incompatible ONNX Runtime API");
        free(h);
        return NULL;
    }
    const OrtApi *ort = h->ort;

    char provider[1024], backend[1024];
    snprintf(provider, sizeof provider, "%s/libonnxruntime_providers_qnn.so", qnn_dir);
    snprintf(backend, sizeof backend, "%s/libQnnHtp.so", qnn_dir);

    if (ort_failed(ort, ort->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "mark-shot-ocr", &h->env),
                   "CreateEnv", err, errlen) ||
        ort_failed(ort, ort->GetAllocatorWithDefaultOptions(&h->alloc),
                   "GetAllocator", err, errlen) ||
        ort_failed(ort,
                   ort->RegisterExecutionProviderLibrary(h->env, "QNNExecutionProvider", provider),
                   "RegisterExecutionProviderLibrary", err, errlen)) {
        msqnn_close(h);
        return NULL;
    }

    const OrtEpDevice *const *devices = NULL;
    size_t device_count = 0;
    if (ort_failed(ort, ort->GetEpDevices(h->env, &devices, &device_count),
                   "GetEpDevices", err, errlen)) {
        msqnn_close(h);
        return NULL;
    }
    const OrtEpDevice *qnn_device = NULL;
    for (size_t i = 0; i < device_count; i++) {
        if (!strcmp(ort->EpDevice_EpName(devices[i]), "QNNExecutionProvider")) {
            qnn_device = devices[i];
            break;
        }
    }
    if (!qnn_device) {
        set_err(err, errlen, "QNNExecutionProvider device not found");
        msqnn_close(h);
        return NULL;
    }

    h->det.session = create_session(h, det_model, backend, perf_mode, qnn_device,
                                    err, errlen, "det");
    if (!h->det.session) {
        h->det.session = NULL;
        msqnn_close(h);
        return NULL;
    }
    if (bind_io(h, &h->det, h->det.session, err, errlen, "det")) {
        msqnn_close(h);
        return NULL;
    }
    for (size_t i = 0; i < rec_count; i++) {
        char label[32];
        snprintf(label, sizeof label, "rec[%zu]", i);
        h->rec[i].session = create_session(h, rec_models[i], backend, perf_mode,
                                           qnn_device, err, errlen, label);
        if (!h->rec[i].session) {
            h->rec[i].session = NULL;
            msqnn_close(h);
            return NULL;
        }
        if (bind_io(h, &h->rec[i], h->rec[i].session, err, errlen, label)) {
            msqnn_close(h);
            return NULL;
        }
        h->rec_count = i + 1;
    }
    return h;
}

int msqnn_detect(MsQnn *h, const float *input, size_t in_len,
                 float *output, size_t out_cap, size_t *out_len,
                 char *err, size_t errlen) {
    if (!h) {
        set_err(err, errlen, "null QNN handle");
        return 1;
    }
    return run_io(h->ort, &h->det, input, in_len, output, out_cap, out_len,
                  err, errlen, "det");
}

int msqnn_recognize(MsQnn *h, const float *input, size_t in_len,
                    float *output, size_t out_cap, size_t *out_len,
                    char *err, size_t errlen) {
    if (!h) {
        set_err(err, errlen, "null QNN handle");
        return 1;
    }
    for (size_t i = 0; i < h->rec_count; i++) {
        if (h->rec[i].in_len == in_len) {
            return run_io(h->ort, &h->rec[i], input, in_len, output, out_cap,
                          out_len, err, errlen, "rec");
        }
    }
    set_err(err, errlen, "no recognition model matches input length %zu", in_len);
    return 1;
}

int msqnn_rec_count(MsQnn *h) {
    return h ? (int)h->rec_count : 0;
}

void msqnn_shapes(MsQnn *h, int which, int64_t *in_dims, int *in_rank,
                  int64_t *out_dims, int *out_rank) {
    if (!h) return;
    MsIo *io = which == 0
        ? &h->det
        : (which > 0 && (size_t)which <= h->rec_count ? &h->rec[which - 1] : NULL);
    if (!io) return;
    if (in_dims && in_rank) {
        *in_rank = (int)io->in_rank;
        memcpy(in_dims, io->in_dims, io->in_rank * sizeof(int64_t));
    }
    if (out_dims && out_rank) {
        *out_rank = (int)io->out_rank;
        memcpy(out_dims, io->out_dims, io->out_rank * sizeof(int64_t));
    }
}
