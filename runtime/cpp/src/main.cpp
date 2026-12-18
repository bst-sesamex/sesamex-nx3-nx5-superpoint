/*******************************************************************************
 * SuperPoint BSNNRT (libbsnnrt) C++ keypoint detection & benchmark demo
 * Target platform: Black Sesame C1200
 *******************************************************************************/

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "bsnn_model_load.h"
#include "superpoint_post.h"

namespace {

class MonotonicTimer {
public:
    MonotonicTimer() : begin_(std::chrono::steady_clock::now()) {}
    void reset() { begin_ = std::chrono::steady_clock::now(); }
    double elapsed_ms() const {
        auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                      std::chrono::steady_clock::now() - begin_)
                      .count();
        return static_cast<double>(us) / 1000.0;
    }

private:
    std::chrono::steady_clock::time_point begin_;
};

struct RunTiming {
    double preprocess_ms = 0.0;
    double npu_ms = 0.0;
    double postprocess_ms = 0.0;
    double e2e_ms = 0.0;
    int num_kpts = 0;
};

struct Stats {
    double mean = 0.0;
    double median = 0.0;
    double min_v = 0.0;
    double max_v = 0.0;
};

Stats compute_stats(std::vector<double> vals) {
    Stats st;
    if (vals.empty()) return st;
    std::sort(vals.begin(), vals.end());
    st.min_v = vals.front();
    st.max_v = vals.back();
    size_t n = vals.size();
    st.median = (n % 2 == 1) ? vals[n / 2] : 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
    st.mean = std::accumulate(vals.begin(), vals.end(), 0.0) / static_cast<double>(n);
    return st;
}

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "Options:\n"
              << "  -i <path>            Input image path\n"
              << "  -i2 <path>           Optional second image for mutual-NN matching visualization\n"
              << "  -m <dir_or_meta>     Model directory or .meta path\n"
              << "  -o <path>            Output visualization image path (optional)\n"
              << "  -w <int>             Warmup runs (default: 5)\n"
              << "  -n <int>             Timed benchmark runs (default: 50)\n"
              << "  -k <int>             Max keypoints (default: 1000)\n"
              << "  -r <int>             NMS radius (default: 4)\n"
              << "  -t <float>           Detection threshold (default: 0.005)\n"
              << "  --dump-feat <path>   Optional LGF1 feature dump (compatible with LightGlue)\n"
              << "  -q                   Quiet mode\n"
              << "  -v                   Verbose per-run timing\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string in_image_path = "../../test_data/image0.png";
    std::string in_image2_path;
    std::string model_path = "../../model/c1200/superpoint-c1200";
    std::string out_image_path;
    std::string dump_feat_path;
    int warmup_runs = 5;
    int num_runs = 50;
    SuperPointConfig cfg;
    bool quiet = false;
    bool verbose = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if ((arg == "-i" || arg == "--image") && i + 1 < argc) {
            in_image_path = argv[++i];
        } else if (arg == "-i2" && i + 1 < argc) {
            in_image2_path = argv[++i];
        } else if ((arg == "-m" || arg == "--model") && i + 1 < argc) {
            model_path = argv[++i];
        } else if ((arg == "-o" || arg == "--output") && i + 1 < argc) {
            out_image_path = argv[++i];
        } else if (arg == "-w" && i + 1 < argc) {
            warmup_runs = std::atoi(argv[++i]);
        } else if (arg == "-n" && i + 1 < argc) {
            num_runs = std::atoi(argv[++i]);
        } else if (arg == "-k" && i + 1 < argc) {
            cfg.max_keypoints = std::atoi(argv[++i]);
        } else if (arg == "-r" && i + 1 < argc) {
            cfg.nms_radius = std::atoi(argv[++i]);
        } else if (arg == "-t" && i + 1 < argc) {
            cfg.det_threshold = std::strtof(argv[++i], nullptr);
        } else if (arg == "--dump-feat" && i + 1 < argc) {
            dump_feat_path = argv[++i];
        } else if (arg == "-q") {
            quiet = true;
        } else if (arg == "-v") {
            verbose = true;
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << std::endl;
            print_usage(argv[0]);
            return -1;
        }
    }

    BSNN_MODEL model(model_path, quiet);
    if (!model.model_init_succ_) {
        std::cerr << "Error: Failed to initialize model: " << model_path << std::endl;
        return -1;
    }
    if (model.InputAttrs().size() < 1 || model.OutputAttrs().size() < 2) {
        std::cerr << "Error: Expected 1 input and 2 outputs (semi, desc)" << std::endl;
        return -1;
    }

    // Identify semi (65 ch) and desc (256 ch) output indices
    int semi_idx = -1, desc_idx = -1;
    for (size_t i = 0; i < model.OutputAttrs().size(); ++i) {
        int c = static_cast<int>(model.OutputAttrs()[i].dims[0]);
        if (c == 65) semi_idx = static_cast<int>(i);
        else if (c == 256) desc_idx = static_cast<int>(i);
    }
    if (semi_idx < 0 || desc_idx < 0) {
        std::cerr << "Error: Could not locate semi(65ch) and desc(256ch) outputs" << std::endl;
        return -1;
    }

    cv::Mat orig_img = cv::imread(in_image_path, cv::IMREAD_COLOR);
    if (orig_img.empty()) {
        std::cerr << "Error: Failed to load image: " << in_image_path << std::endl;
        return -1;
    }

    const bsnn_tensor_attr& in_attr = model.InputAttrs()[0];
    const bsnn_tensor_attr& semi_attr = model.OutputAttrs()[semi_idx];
    const bsnn_tensor_attr& desc_attr = model.OutputAttrs()[desc_idx];
    const int model_w = static_cast<int>(in_attr.dims[0]);
    const int model_h = static_cast<int>(in_attr.dims[1]);

    auto execute_once = [&](const cv::Mat& src, RunTiming& rt, SuperPointOutput& sp_out,
                            cv::Mat& resized_out) -> bool {
        MonotonicTimer t;
        t.reset();
        preprocess_superpoint(src, resized_out, model_w, model_h);
        if (!pack_bgr_to_bsnn_input(resized_out, in_attr, model.InputData(0))) {
            return false;
        }
        rt.preprocess_ms = t.elapsed_ms();

        t.reset();
        if (!model.RunPrepared()) {
            return false;
        }
        rt.npu_ms = t.elapsed_ms();

        t.reset();
        if (!superpoint_postprocess(semi_attr, model.OutputData(semi_idx),
                                    desc_attr, model.OutputData(desc_idx),
                                    cfg, sp_out)) {
            return false;
        }
        rt.postprocess_ms = t.elapsed_ms();
        rt.e2e_ms = rt.preprocess_ms + rt.npu_ms + rt.postprocess_ms;
        rt.num_kpts = static_cast<int>(sp_out.keypoints.size());
        return true;
    };

    SuperPointOutput last_out;
    cv::Mat resized0;
    for (int w = 0; w < warmup_runs; ++w) {
        RunTiming dummy;
        if (!execute_once(orig_img, dummy, last_out, resized0)) {
            std::cerr << "Error: Warmup run " << (w + 1) << " failed" << std::endl;
            return -1;
        }
    }

    std::vector<double> v_prep, v_npu, v_post, v_e2e;
    v_prep.reserve(num_runs);
    v_npu.reserve(num_runs);
    v_post.reserve(num_runs);
    v_e2e.reserve(num_runs);

    for (int r = 0; r < num_runs; ++r) {
        RunTiming rt;
        if (!execute_once(orig_img, rt, last_out, resized0)) {
            std::cerr << "Error: Timed run " << (r + 1) << " failed" << std::endl;
            return -1;
        }
        v_prep.push_back(rt.preprocess_ms);
        v_npu.push_back(rt.npu_ms);
        v_post.push_back(rt.postprocess_ms);
        v_e2e.push_back(rt.e2e_ms);
        if (verbose) {
            std::printf("[Run %d/%d] prep=%.3f ms | npu=%.3f ms (%.2f FPS) | post=%.3f ms | e2e=%.3f ms | kpts=%d\n",
                        r + 1, num_runs, rt.preprocess_ms, rt.npu_ms,
                        rt.npu_ms > 0.0 ? 1000.0 / rt.npu_ms : 0.0,
                        rt.postprocess_ms, rt.e2e_ms, rt.num_kpts);
        }
    }

    if (!quiet) {
        std::cout << "-> Detected " << last_out.keypoints.size() << " keypoints (top-5):" << std::endl;
        for (size_t i = 0; i < last_out.keypoints.size() && i < 5; ++i) {
            std::printf("   [%zu] x=%.1f y=%.1f score=%.4f\n",
                        i, last_out.keypoints[i].x, last_out.keypoints[i].y,
                        last_out.keypoints[i].score);
        }
    }

    if (!dump_feat_path.empty()) {
        if (save_lgf1_features(dump_feat_path, last_out)) {
            if (!quiet) std::cout << "-> Saved LGF1 features to: " << dump_feat_path << std::endl;
        } else {
            std::cerr << "Warning: failed to save LGF1 features to " << dump_feat_path << std::endl;
        }
    }

    if (!out_image_path.empty()) {
        if (!in_image2_path.empty()) {
            cv::Mat orig_img2 = cv::imread(in_image2_path, cv::IMREAD_COLOR);
            if (orig_img2.empty()) {
                std::cerr << "Error: Failed to load second image: " << in_image2_path << std::endl;
                return -1;
            }
            RunTiming rt2;
            SuperPointOutput out2;
            cv::Mat resized1;
            if (!execute_once(orig_img2, rt2, out2, resized1)) return -1;
            cv::Mat vis;
            int num_matches = 0;
            draw_superpoint_matches(resized0, last_out, resized1, out2, vis, num_matches);
            cv::imwrite(out_image_path, vis);
            if (!quiet) {
                std::cout << "-> Mutual-NN matches with image2: " << num_matches
                          << " -> saved visualization to: " << out_image_path << std::endl;
            }
        } else {
            cv::Mat vis = resized0.clone();
            draw_superpoint_keypoints(vis, last_out.keypoints);
            cv::imwrite(out_image_path, vis);
            if (!quiet) std::cout << "-> Saved visualization to: " << out_image_path << std::endl;
        }
    }

    Stats s_prep = compute_stats(v_prep);
    Stats s_npu = compute_stats(v_npu);
    Stats s_post = compute_stats(v_post);
    Stats s_e2e = compute_stats(v_e2e);

    double npu_fps_mean = s_npu.mean > 0.0 ? 1000.0 / s_npu.mean : 0.0;
    double npu_fps_med = s_npu.median > 0.0 ? 1000.0 / s_npu.median : 0.0;
    double e2e_fps_mean = s_e2e.mean > 0.0 ? 1000.0 / s_e2e.mean : 0.0;
    double e2e_fps_med = s_e2e.median > 0.0 ? 1000.0 / s_e2e.median : 0.0;

    std::printf("BENCH_SUMMARY warmup=%d runs=%d "
                "prep_mean_ms=%.3f npu_mean_ms=%.3f npu_med_ms=%.3f npu_min_ms=%.3f npu_max_ms=%.3f "
                "npu_fps_mean=%.2f npu_fps_med=%.2f "
                "post_mean_ms=%.3f e2e_mean_ms=%.3f e2e_med_ms=%.3f e2e_fps_mean=%.2f e2e_fps_med=%.2f "
                "num_kpts=%zu\n",
                warmup_runs, num_runs,
                s_prep.mean, s_npu.mean, s_npu.median, s_npu.min_v, s_npu.max_v,
                npu_fps_mean, npu_fps_med,
                s_post.mean, s_e2e.mean, s_e2e.median, e2e_fps_mean, e2e_fps_med,
                last_out.keypoints.size());
    std::printf("SUCCESS\n");
    return 0;
}
