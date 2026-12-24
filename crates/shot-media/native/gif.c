#include "internal.h"
#include <libavfilter/avfilter.h>
#include <libavfilter/buffersrc.h>
#include <libavfilter/buffersink.h>

typedef struct {
    AVCodecContext *decoder, *encoder;
    AVFilterGraph *graph;
    AVFilterContext *source, *sink;
    AVStream *stream;
    AVFormatContext *output;
    AVPacket *input_packet, *output_packet;
    AVFrame *decoded, *filtered;
    int max_width, colors, encoder_opened;
} gif_state;

/** 【媒体导出】【GIF编码】按 state 送入 frame 并写出全部压缩包，空帧排空编码器 */
static int encode(gif_state *state, AVFrame *frame) {
    int result = avcodec_send_frame(state->encoder, frame);
    if (result < 0) return result;
    while ((result = avcodec_receive_packet(state->encoder, state->output_packet)) >= 0) {
        av_packet_rescale_ts(state->output_packet, state->encoder->time_base, state->stream->time_base);
        state->output_packet->stream_index = state->stream->index;
        result = av_interleaved_write_frame(state->output, state->output_packet);
        av_packet_unref(state->output_packet);
        if (result < 0) return result;
    }
    return result == AVERROR(EAGAIN) || result == AVERROR_EOF ? 0 : result;
}

/** 【媒体导出】【量化输出】排空 state 图像过滤器，输出帧后立即归还缓冲，返回错误 */
static int open_gif_encoder(gif_state *state, AVFrame *sample) {
    state->encoder->width = sample->width; state->encoder->height = sample->height;
    state->encoder->pix_fmt = AV_PIX_FMT_PAL8;
    state->encoder->time_base = av_buffersink_get_time_base(state->sink);
    int result = avcodec_open2(state->encoder, state->encoder->codec, NULL);
    if (result < 0) return result;
    state->stream->time_base = state->encoder->time_base;
    if ((result = avcodec_parameters_from_context(state->stream->codecpar, state->encoder)) < 0) return result;
    if ((result = avformat_write_header(state->output, NULL)) < 0) return result;
    state->encoder_opened = 1;
    return 0;
}

static int filtered(gif_state *state) {
    int result;
    while ((result = av_buffersink_get_frame(state->sink, state->filtered)) >= 0) {
        if (!state->encoder_opened && (result = open_gif_encoder(state, state->filtered)) < 0) {
            av_frame_unref(state->filtered);
            return result;
        }
        result = encode(state, state->filtered);
        av_frame_unref(state->filtered);
        if (result < 0) return result;
    }
    return result == AVERROR(EAGAIN) || result == AVERROR_EOF ? 0 : result;
}

/** 【媒体导出】【视频解码】按 state 读取解码帧并送入逐帧调色板，返回错误 */
static int decoded(gif_state *state) {
    int result;
    while ((result = avcodec_receive_frame(state->decoder, state->decoded)) >= 0) {
        state->decoded->pts = state->decoded->best_effort_timestamp;
        result = av_buffersrc_add_frame_flags(state->source, state->decoded, AV_BUFFERSRC_FLAG_KEEP_REF);
        av_frame_unref(state->decoded);
        if (result < 0 || (result = filtered(state)) < 0) return result;
    }
    return result == AVERROR(EAGAIN) || result == AVERROR_EOF ? 0 : result;
}

/** 【媒体导出】【GIF会话】将 input 视频按 fps 流式量化写入 output，cancel 提供有界取消检查 */
int ms_gif(AVFormatContext *input, AVFormatContext *output, double fps, int max_width, int colors, ms_cancel cancel, void *context) {
    gif_state state = {.output = output, .max_width = max_width, .colors = colors};
    int index = av_find_best_stream(input, AVMEDIA_TYPE_VIDEO, -1, -1, NULL, 0);
    int result = index;
    if (index < 0) goto end;
    AVStream *video = input->streams[index];
    const AVCodec *decoder = avcodec_find_decoder(video->codecpar->codec_id);
    const AVCodec *encoder = avcodec_find_encoder(AV_CODEC_ID_GIF);
    if (!decoder || !encoder) { result = AVERROR_DECODER_NOT_FOUND; goto end; }
    state.decoder = avcodec_alloc_context3(decoder);
    state.encoder = avcodec_alloc_context3(encoder);
    state.graph = avfilter_graph_alloc();
    state.input_packet = av_packet_alloc(); state.output_packet = av_packet_alloc();
    state.decoded = av_frame_alloc(); state.filtered = av_frame_alloc();
    state.stream = avformat_new_stream(output, NULL);
    if (!state.decoder || !state.encoder || !state.graph || !state.input_packet ||
        !state.output_packet || !state.decoded || !state.filtered || !state.stream) { result = AVERROR(ENOMEM); goto end; }
    result = avcodec_parameters_to_context(state.decoder, video->codecpar);
    if (result < 0) goto end;
    state.decoder->thread_count = 2;
    if ((result = avcodec_open2(state.decoder, decoder, NULL)) < 0) goto end;
    char arguments[512];
    snprintf(arguments, sizeof(arguments), "video_size=%dx%d:pix_fmt=%d:time_base=%d/%d:pixel_aspect=1/1",
        state.decoder->width, state.decoder->height, state.decoder->pix_fmt, video->time_base.num, video->time_base.den);
    state.graph->nb_threads = 2;
    result = avfilter_graph_create_filter(&state.source, avfilter_get_by_name("buffer"), "in", arguments, NULL, state.graph);
    if (result < 0) goto end;
    result = avfilter_graph_create_filter(&state.sink, avfilter_get_by_name("buffersink"), "out", NULL, NULL, state.graph);
    if (result < 0) goto end;
    AVFilterInOut *inputs = avfilter_inout_alloc(), *outputs = avfilter_inout_alloc();
    if (!inputs || !outputs) { avfilter_inout_free(&inputs); avfilter_inout_free(&outputs); result = AVERROR(ENOMEM); goto end; }
    inputs->name = av_strdup("out"); inputs->filter_ctx = state.sink;
    outputs->name = av_strdup("in"); outputs->filter_ctx = state.source;
    // 【GIF导出】【screenrec 同款管线】帧率吸附到 100/n、宽度上限内只缩不放大、差分调色板 + 自动抖动
    int den = (int)(100.0 / fps + 0.5);
    if (den < 1) den = 1;
    if (den > 100) den = 100;
    double snapped = 100.0 / den;
    int target_w = state.decoder->width < max_width ? state.decoder->width : max_width;
    if (target_w < 1) target_w = 1;
    const char *dither = colors >= 128 ? "none" : "bayer:bayer_scale=5";
    snprintf(arguments, sizeof(arguments), "fps=%.10g,scale=%d:-1:flags=lanczos,format=rgb24,split[a][b];[a]palettegen=max_colors=%d:stats_mode=diff[p];[b][p]paletteuse=dither=%s:diff_mode=rectangle",
        snapped, target_w, colors, dither);
    result = avfilter_graph_parse_ptr(state.graph, arguments, &inputs, &outputs, NULL);
    avfilter_inout_free(&inputs); avfilter_inout_free(&outputs);
    if (result < 0 || (result = avfilter_graph_config(state.graph, NULL)) < 0) goto end;
    while ((result = av_read_frame(input, state.input_packet)) >= 0) {
        if (cancel && cancel(context)) { result = AVERROR_EXIT; break; }
        if (state.input_packet->stream_index == index) {
            result = avcodec_send_packet(state.decoder, state.input_packet);
            if (result >= 0) result = decoded(&state);
        }
        av_packet_unref(state.input_packet);
        if (result < 0) break;
    }
    if (result == AVERROR_EOF) {
        result = avcodec_send_packet(state.decoder, NULL);
        if (result >= 0) result = decoded(&state);
        if (result >= 0) result = av_buffersrc_add_frame_flags(state.source, NULL, 0);
        if (result >= 0) result = filtered(&state);
        if (state.encoder_opened) {
            if (result >= 0) result = encode(&state, NULL);
            if (result >= 0) result = av_write_trailer(output);
        } else if (result >= 0) {
            result = AVERROR(EINVAL);
        }
    }
end:
    avcodec_free_context(&state.decoder); avcodec_free_context(&state.encoder);
    avfilter_graph_free(&state.graph);
    av_frame_free(&state.decoded); av_frame_free(&state.filtered);
    av_packet_free(&state.input_packet); av_packet_free(&state.output_packet);
    return result;
}
