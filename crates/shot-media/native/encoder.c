#include "internal.h"

/** 【媒体库】【协议版本】无参数，返回稳定接口版本，不暴露 FFmpeg 结构体 */
uint32_t ms_media_abi(void) { return 2; }

/** 【媒体库】【错误记录】按阶段和错误码更新 encoder，返回原始负错误码 */
int ms_fail(ms_encoder *encoder, const char *stage, int code) {
    if (!encoder) return code;
    char detail[AV_ERROR_MAX_STRING_SIZE];
    av_strerror(code, detail, sizeof(detail));
    snprintf(encoder->error, sizeof(encoder->error), "%s: %s (%d)", stage, detail, code);
    encoder->failed = 1;
    return code;
}

/** 【媒体库】【错误读取】按 encoder 返回对象持有的错误，不转移内存所有权 */
const char *ms_encoder_error(ms_encoder *encoder) { return encoder ? encoder->error : ""; }

/** 【媒体库】【编码身份】按 encoder 返回实际选择的编码器名称 */
const char *ms_encoder_name(ms_encoder *encoder) {
    return encoder && encoder->video && encoder->video->codec ? encoder->video->codec->name : "";
}

/** 【媒体库】【报文排队】容器头等待视频头时保留音频包，返回媒体错误 */
static int queue_packet(ms_encoder *encoder, AVPacket *packet) {
    if (encoder->queued_count == encoder->queued_capacity) {
        int capacity = encoder->queued_capacity ? encoder->queued_capacity * 2 : 8;
        AVPacket **queued = av_realloc_array(encoder->queued, capacity, sizeof(*queued));
        if (!queued) return ms_fail(encoder, "queue packet", AVERROR(ENOMEM));
        encoder->queued = queued;
        encoder->queued_capacity = capacity;
    }
    AVPacket *copy = av_packet_alloc();
    if (!copy) return ms_fail(encoder, "queue packet", AVERROR(ENOMEM));
    av_packet_move_ref(copy, packet);
    encoder->queued[encoder->queued_count++] = copy;
    return 0;
}

/** 【媒体库】【音频冲刷】容器头建立后按到达顺序写出暂存包，返回首个写出错误 */
static int flush_packets(ms_encoder *encoder) {
    int result = 0;
    for (int index = 0; index < encoder->queued_count; ++index) {
        if (result >= 0) {
            result = av_interleaved_write_frame(encoder->output, encoder->queued[index]);
            if (result < 0) result = ms_fail(encoder, "write packet", result);
        }
        av_packet_free(&encoder->queued[index]);
    }
    encoder->queued_count = 0;
    return result;
}

/** 【媒体库】【起始码】从 from 查找 Annex-B 起始码，返回位置和长度，未找到返回 -1 */
static int start_code(const uint8_t *data, int size, int from, int *length) {
    for (int index = from; index + 3 <= size; ++index) {
        if (data[index] || data[index + 1]) continue;
        if (data[index + 2] == 1) { *length = 3; return index; }
        if (index + 4 <= size && data[index + 2] == 0 && data[index + 3] == 1) {
            *length = 4;
            return index;
        }
    }
    return -1;
}

/** 【媒体库】【头提取】从硬件首包 Annex-B 访问单元提取 SPS/PPS，避免无 packed header 驱动写出空 avcC */
static int extract_h264_headers(ms_encoder *encoder, const AVPacket *packet) {
    if (!encoder->video_stream || !packet || packet->size <= 0) return 1;
    AVCodecParameters *parameters = encoder->video_stream->codecpar;
    if (parameters->codec_id != AV_CODEC_ID_H264 || parameters->extradata_size > 0) return 0;
    int code = 0;
    int position = start_code(packet->data, packet->size, 0, &code);
    if (position < 0) return 1;
    uint8_t *extradata = NULL;
    int size = 0, capacity = 0, sps = 0, pps = 0;
    while (position >= 0) {
        int start = position + code;
        int next_code = 0;
        int next = start_code(packet->data, packet->size, start, &next_code);
        int end = next < 0 ? packet->size : next;
        while (end > start && packet->data[end - 1] == 0) --end;
        int unit = end - start;
        if (unit > 0) {
            int type = packet->data[start] & 0x1f;
            if (type == 7 || type == 8) {
                if (size + 4 + unit > capacity) {
                    int grown = capacity ? capacity * 2 : 256;
                    while (grown < size + 4 + unit) grown *= 2;
                    uint8_t *buffer = av_realloc(extradata, grown);
                    if (!buffer) { av_free(extradata); return AVERROR(ENOMEM); }
                    extradata = buffer;
                    capacity = grown;
                }
                extradata[size++] = 0; extradata[size++] = 0;
                extradata[size++] = 0; extradata[size++] = 1;
                memcpy(extradata + size, packet->data + start, unit);
                size += unit;
                if (type == 7) sps = 1; else pps = 1;
            }
        }
        position = next;
        code = next_code;
    }
    if (!sps || !pps) { av_free(extradata); return 1; }
    uint8_t *padded = av_mallocz(size + AV_INPUT_BUFFER_PADDING_SIZE);
    if (!padded) { av_free(extradata); return AVERROR(ENOMEM); }
    memcpy(padded, extradata, size);
    av_free(extradata);
    parameters->extradata = padded;
    parameters->extradata_size = size;
    return 0;
}

/** 【媒体库】【容器头】首个视频包到达才写分片 MP4 头，让提取的 SPS/PPS 进入 avcC */
static int start_header(ms_encoder *encoder, const AVPacket *packet) {
    int result = extract_h264_headers(encoder, packet);
    if (result < 0) return ms_fail(encoder, "extract H.264 headers", result);
    if (encoder->video_stream->codecpar->codec_id == AV_CODEC_ID_H264 &&
        encoder->video_stream->codecpar->extradata_size <= 0 && encoder->last_video >= 0)
        return ms_fail(encoder, "H.264 headers unavailable", AVERROR_INVALIDDATA);
    AVDictionary *options = NULL;
    av_dict_set(&options, "movflags", "frag_keyframe+empty_moov+default_base_moof", 0);
    av_dict_set(&options, "frag_duration", "1000000", 0);
    result = avformat_write_header(encoder->output, &options);
    av_dict_free(&options);
    if (result < 0) return ms_fail(encoder, "write header", result);
    encoder->header_written = 1;
    return flush_packets(encoder);
}

/** 【媒体库】【数据封装】将 frame 送入 codec 并排空已完成包到 stream，空帧表示排空编码器 */
int ms_write(ms_encoder *encoder, AVCodecContext *codec, AVStream *stream, AVFrame *frame) {
    int result = avcodec_send_frame(codec, frame);
    if (result < 0) return ms_fail(encoder, "send frame", result);
    while ((result = avcodec_receive_packet(codec, encoder->packet)) >= 0) {
        if (codec->codec_type == AVMEDIA_TYPE_VIDEO && encoder->packet->duration <= 0)
            encoder->packet->duration = av_rescale_q(1, av_inv_q(codec->framerate), codec->time_base);
        av_packet_rescale_ts(encoder->packet, codec->time_base, stream->time_base);
        encoder->packet->stream_index = stream->index;
        if (!encoder->header_written) {
            if (stream != encoder->video_stream) {
                result = queue_packet(encoder, encoder->packet);
                if (result < 0) return result;
                continue;
            }
            result = start_header(encoder, encoder->packet);
            if (result < 0) {
                av_packet_unref(encoder->packet);
                return result;
            }
        }
        result = av_interleaved_write_frame(encoder->output, encoder->packet);
        av_packet_unref(encoder->packet);
        if (result < 0) return ms_fail(encoder, "write packet", result);
    }
    return result == AVERROR(EAGAIN) || result == AVERROR_EOF ? 0 : ms_fail(encoder, "receive packet", result);
}

/** 【媒体库】【尺寸回退】按等比缩放返回不超过上限的偶数编码尺寸，需要缩小时返回 1 */
static int fit_dimensions(int width, int height, int max_width, int max_height,
    int *fit_width, int *fit_height) {
    if (width <= max_width && height <= max_height) return 0;
    double scale_x = (double)max_width / width;
    double scale_y = (double)max_height / height;
    double scale = scale_x < scale_y ? scale_x : scale_y;
    int scaled_width = (int)(width * scale) & ~1;
    int scaled_height = (int)(height * scale) & ~1;
    if (scaled_width < 2) scaled_width = 2;
    if (scaled_height < 2) scaled_height = 2;
    *fit_width = scaled_width;
    *fit_height = scaled_height;
    return 1;
}

/** 【媒体库】【会话建立】按参数创建 H.264/AAC 分片 MP4，失败填写 error 并回收全部资源 */
ms_encoder *ms_encoder_open(const char *path, const char *device, int width, int height, int fps,
    int quality, int mode, int audio, char *error, size_t capacity) {
    ms_encoder *encoder = av_mallocz(sizeof(*encoder));
    if (!encoder) { snprintf(error, capacity, "allocate encoder"); return NULL; }
    encoder->last_video = -1;
    encoder->audio_pts = AV_NOPTS_VALUE;
    encoder->source_width = width;
    encoder->source_height = height;
    int result = avformat_alloc_output_context2(&encoder->output, NULL, "mp4", path);
    if (result < 0) { ms_fail(encoder, "MP4 context", result); goto failure; }
    if (width < 2 || height < 2 || (width & 1) || (height & 1) || fps < 1 || fps > 60 ||
        (int64_t)width * height > 33554432 || quality < 0 || quality > 2 || mode < 0 || mode > 2) {
        ms_fail(encoder, "invalid configuration", AVERROR(EINVAL)); goto failure;
    }
    int video_result = ms_video_open(encoder, device, width, height, fps, quality, mode);
    // 1. 【媒体库】【尺寸回退】编码器上限（如 Iris 3840x2160 / OpenH264 宏块上限）放不下时等比缩小输出
    if (video_result < 0 && !encoder->video) {
        int fit_width = width, fit_height = height;
        if (fit_dimensions(width, height, 3840, 2160, &fit_width, &fit_height)) {
            encoder->failed = 0;
            encoder->error[0] = 0;
            video_result = ms_video_open(encoder, device, fit_width, fit_height, fps, quality, mode);
        }
    }
    if (video_result < 0) goto failure;
    if (audio && ms_audio_open(encoder) < 0) goto failure;
    encoder->packet = av_packet_alloc();
    if (!encoder->packet) { ms_fail(encoder, "allocate packet", AVERROR(ENOMEM)); goto failure; }
    result = avio_open(&encoder->output->pb, path, AVIO_FLAG_WRITE);
    if (result < 0) { ms_fail(encoder, "open output", result); goto failure; }
    encoder->failed = 0;
    encoder->error[0] = 0;
    return encoder;
failure:
    snprintf(error, capacity, "%s", encoder->error);
    ms_encoder_destroy(encoder);
    return NULL;
}

/** 【媒体库】【完整收尾】排空音视频并写容器尾部，返回首个错误，重复调用不重复编码 */
int ms_encoder_finish(ms_encoder *encoder) {
    if (!encoder) return AVERROR(EINVAL);
    if (encoder->finalized) return encoder->failed ? AVERROR(EIO) : 0;
    encoder->finalized = 1;
    // 1. 【媒体库】【状态守卫】输出流未建立时直接返回，避免解引用未初始化上下文
    if (!encoder->output || !encoder->output->pb)
        return encoder->failed ? AVERROR(EIO) : AVERROR(EINVAL);
    // 2. 【媒体库】【零帧保护】已报错且未成功编码视频帧时保留原始错误并跳过排空
    if (encoder->failed && encoder->last_video < 0) return AVERROR(EIO);
    int first = 0;
    // 3. 【媒体库】【编码排空】仅在送入过真实帧后排空编码器，避免 FFmpeg 硬件编码器零帧排空空指针崩溃
    if (encoder->audio && encoder->audio_stream && encoder->audio_pts != AV_NOPTS_VALUE) {
        first = ms_audio_flush(encoder);
    }
    if (encoder->video && encoder->video_stream && encoder->last_video >= 0) {
        int result = ms_write(encoder, encoder->video, encoder->video_stream, NULL);
        if (first >= 0) first = result;
    }
    if (encoder->audio && encoder->audio_stream && encoder->audio_pts != AV_NOPTS_VALUE) {
        int result = ms_write(encoder, encoder->audio, encoder->audio_stream, NULL);
        if (first >= 0) first = result;
    }
    if (!encoder->header_written) {
        int result = start_header(encoder, NULL);
        if (first >= 0) first = result;
        if (result < 0) return first;
    }
    int result = av_write_trailer(encoder->output);
    if (result < 0 && first >= 0) first = ms_fail(encoder, "write trailer", result);
    avio_flush(encoder->output->pb);
    if (encoder->output->pb->error < 0 && first >= 0)
        first = ms_fail(encoder, "flush output", encoder->output->pb->error);
    return first;
}

/** 【媒体库】【资源释放】按 encoder 回收自己持有的内存和设备，已编码视频帧异常退出时尝试容器收尾 */
void ms_encoder_destroy(ms_encoder *encoder) {
    if (!encoder) return;
    // 1. 【媒体库】【安全收尾】已有视频帧但未收尾时补齐容器头与尾部，防止零帧或初始化失败会话崩溃
    if (!encoder->finalized && encoder->last_video >= 0)
        ms_encoder_finish(encoder);
    for (int index = 0; index < encoder->queued_count; ++index)
        av_packet_free(&encoder->queued[index]);
    av_freep(&encoder->queued);
    avcodec_free_context(&encoder->video);
    avcodec_free_context(&encoder->audio);
    av_frame_free(&encoder->pixels);
    av_frame_free(&encoder->hardware);
    av_frame_free(&encoder->sound);
    av_packet_free(&encoder->packet);
    av_buffer_unref(&encoder->device);
    sws_freeContext(encoder->scale);
    swr_free(&encoder->resample);
    av_audio_fifo_free(encoder->fifo);
    if (encoder->output) {
        if (encoder->output->pb) avio_closep(&encoder->output->pb);
        avformat_free_context(encoder->output);
    }
    av_free(encoder);
}
