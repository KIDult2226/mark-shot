#include <math.h>
#include <sys/stat.h>
#include <fcntl.h>
#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif
#include <errno.h>
#include <stdlib.h>
#include "internal.h"

/** 【媒体导出】【中断检查】按 context 包装的用户回调返回是否请求取消 */
typedef struct { ms_cancel cancel; void *context; } interruption;
static int interrupted(void *context) {
    interruption *state = context;
    return state->cancel && state->cancel(state->context);
}

/** 【媒体导出】【重封装】将 input 音视频压缩包写入 output，cancel 检查取消，不重新编码 */
int ms_remux(AVFormatContext *input, AVFormatContext *output, ms_cancel cancel, void *context) {
    int *mapping = av_malloc_array(input->nb_streams, sizeof(int));
    AVPacket *packet = av_packet_alloc();
    int result = 0;
    if (!mapping || !packet) { result = AVERROR(ENOMEM); goto end; }
    for (unsigned i = 0; i < input->nb_streams; ++i) {
        AVStream *source = input->streams[i];
        mapping[i] = -1;
        if (source->codecpar->codec_type != AVMEDIA_TYPE_VIDEO && source->codecpar->codec_type != AVMEDIA_TYPE_AUDIO) continue;
        AVStream *target = avformat_new_stream(output, NULL);
        if (!target) { result = AVERROR(ENOMEM); goto end; }
        mapping[i] = target->index;
        result = avcodec_parameters_copy(target->codecpar, source->codecpar);
        if (result < 0) goto end;
        target->codecpar->codec_tag = 0;
        target->time_base = source->time_base;
    }
    result = avformat_write_header(output, NULL);
    if (result < 0) goto end;
    while ((result = av_read_frame(input, packet)) >= 0) {
        if (cancel && cancel(context)) { result = AVERROR_EXIT; break; }
        int index = mapping[packet->stream_index];
        if (index >= 0) {
            av_packet_rescale_ts(packet, input->streams[packet->stream_index]->time_base, output->streams[index]->time_base);
            packet->stream_index = index;
            packet->pos = -1;
            result = av_interleaved_write_frame(output, packet);
        }
        av_packet_unref(packet);
        if (result < 0) break;
    }
    if (result == AVERROR_EOF) result = av_write_trailer(output);
end:
    av_free(mapping);
    av_packet_free(&packet);
    return result;
}

static int run_once(const char *source, const char *destination, int is_gif, double fps, int max_width, int colors,
    ms_cancel cancel, void *context) {
    AVFormatContext *input = avformat_alloc_context(), *output = NULL;
    interruption state = {cancel, context};
    int result = AVERROR(ENOMEM);
    if (!input) return result;
    input->interrupt_callback = (AVIOInterruptCB){interrupted, &state};
    result = avformat_open_input(&input, source, NULL, NULL);
    if (result < 0) goto end;
    result = avformat_find_stream_info(input, NULL);
    if (result < 0) goto end;
    result = avformat_alloc_output_context2(&output, NULL, is_gif ? "gif" : "matroska", destination);
    if (result < 0) goto end;
    output->interrupt_callback = (AVIOInterruptCB){interrupted, &state};
    result = avio_open2(&output->pb, destination, AVIO_FLAG_WRITE, &output->interrupt_callback, NULL);
    if (result < 0) goto end;
    result = is_gif ? ms_gif(input, output, fps, max_width, colors, cancel, context) : ms_remux(input, output, cancel, context);
    if (output->pb) avio_flush(output->pb);
    if (result >= 0 && output->pb && output->pb->error < 0) result = output->pb->error;
end:
    avformat_close_input(&input);
    if (output) {
        if (output->pb) avio_closep(&output->pb);
        avformat_free_context(output);
    }
    return result;
}

/** 【GIF体积预算】【screenrec 同款预算】默认 12 MiB，环境变量 MARK_SHOT_GIF_TARGET_MB 可调，0 表示不限 */
static long long gif_budget_bytes(void) {
    const char *env = getenv("MARK_SHOT_GIF_TARGET_MB");
    if (!env) return 12LL * 1048576LL;
    long mb = atol(env);
    return mb > 0 ? (long long)mb * 1048576LL : 0;
}

static long long file_size_of(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 ? (long long)st.st_size : -1;
}

#ifndef _WIN32
/** 【GIF后处理】【gifsicle -O3】已安装 gifsicle 时在子进程合并帧间差分区域，体积更小才替换 */
static void gif_optimize(const char *path) {
    char tmp[1024];
    if (snprintf(tmp, sizeof(tmp), "%s.opt", path) >= (int)sizeof(tmp)) return;
    pid_t pid = fork();
    if (pid == 0) {
        int devnull = open("/dev/null", O_WRONLY);
        if (devnull >= 0) { dup2(devnull, STDERR_FILENO); close(devnull); }
        execlp("gifsicle", "gifsicle", "-O3", "-o", tmp, path, (char *)0);
        _exit(127);
    }
    if (pid < 0) return;
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    long long a = file_size_of(path), b = file_size_of(tmp);
    if (WIFEXITED(status) && WEXITSTATUS(status) == 0 && b > 0 && a > 0 && b < a) rename(tmp, path);
    else unlink(tmp);
}
#else
static void gif_optimize(const char *path) { (void)path; }
#endif

typedef struct { double fps_factor; double scale; int colors; } anim_rung;
// 与 screenrec-menu _ANIM_LADDER 一致：先降色数，再降分辨率，帧率放到最后
static const anim_rung LADDER[] = {
    {1.0, 1.00, 256}, {1.0, 1.00, 192}, {1.0, 1.00, 160}, {1.0, 0.95, 160},
    {1.0, 0.90, 160}, {1.0, 0.85, 160}, {1.0, 0.80, 160}, {1.0, 0.80, 128},
    {1.0, 0.75, 128}, {0.80, 0.75, 128}, {0.66667, 0.75, 128}, {0.50, 0.75, 128}
};
#define LADDER_COUNT (int)(sizeof(LADDER) / sizeof(LADDER[0]))

/** 【GIF降档预测】移植 screenrec-menu _anim_pick_rung 的体积模型，返回下一下标（找不到返回 -1） */
static int pick_next_rung(double cur, long long budget, double f0, double s0, int c0, int from, double margin) {
    double bestpred = cur * 0.9;
    int best = -1, i;
    double b = (double)budget;
    for (i = from + 1; i < LADDER_COUNT; ++i) {
        const anim_rung *r = &LADDER[i];
        double f1 = f0 * r->fps_factor, s1 = r->scale;
        double cterm = (log((double)r->colors) / log(2.0)) / (log((double)c0) / log(2.0));
        double dfac = ((r->colors < 128 ? 1.10 : 1.0)) / ((c0 < 128 ? 1.10 : 1.0));
        double pred = cur * (f1 / f0) * (s1 / s0) * (s1 / s0) * cterm * dfac;
        if (pred <= b * margin) return i;
        if (pred < bestpred) { bestpred = pred; best = i; }
    }
    return best;
}

static int probe_video_width(const char *source, ms_cancel cancel, void *context) {
    AVFormatContext *input = avformat_alloc_context();
    interruption state = {cancel, context};
    int width = 1920;
    if (!input) return width;
    input->interrupt_callback = (AVIOInterruptCB){interrupted, &state};
    if (avformat_open_input(&input, source, NULL, NULL) >= 0) {
        int index = av_find_best_stream(input, AVMEDIA_TYPE_VIDEO, -1, -1, NULL, 0);
        if (index >= 0 && input->streams[index]->codecpar->width > 0)
            width = input->streams[index]->codecpar->width;
        avformat_close_input(&input);
    }
    return width;
}

/** 【媒体导出】【文件转换】按 gif_fps 选择 GIF 或无损重封装；GIF 走 screenrec 同款限宽/调色板/预算降档与 gifsicle 优化 */
int ms_export(const char *source, const char *destination, int gif_fps,
    ms_cancel cancel, void *context, char *error, size_t capacity) {
    int result;
    if (gif_fps <= 0) {
        result = run_once(source, destination, 0, 0.0, 0, 0, cancel, context);
    } else {
        long long budget = gif_budget_bytes();
        int base_w = probe_video_width(source, cancel, context);
        if (base_w > 720) base_w = 720;
        if (base_w < 1) base_w = 1;
        int rung = -1, pass = 0, produced = 0;
        double cur_fps = (double)gif_fps, cur_scale = 1.0;
        int cur_colors = 256, cur_maxw = base_w;
        while (1) {
            pass++;
            result = run_once(source, destination, 1, cur_fps, cur_maxw, cur_colors, cancel, context);
            if (result < 0) {
                if (produced) { result = 0; break; }
                goto end;
            }
            produced = 1;
            gif_optimize(destination);
            long long size = file_size_of(destination);
            if (budget == 0 || (size >= 0 && size <= budget) || pass >= 3) { result = 0; break; }
            double margin = rung < 0 ? 1.0 : 0.90;
            int next = pick_next_rung((double)size, budget, cur_fps, cur_scale, cur_colors, rung, margin);
            if (next < 0) { result = 0; break; }
            rung = next;
            cur_fps = gif_fps * LADDER[rung].fps_factor;
            cur_scale = LADDER[rung].scale;
            cur_colors = LADDER[rung].colors;
            cur_maxw = (int)(base_w * cur_scale + 0.5);
            if (cur_maxw < 1) cur_maxw = 1;
        }
    }
end:
    if (result < 0) av_strerror(result, error, capacity);
    return result;
}
