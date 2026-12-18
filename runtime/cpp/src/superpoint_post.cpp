#include "superpoint_post.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>

namespace {

constexpr int kCell = 8;
constexpr int kSemiCh = 65;
constexpr int kDescDim = 256;

inline float get_scale(const bsnn_tensor_attr& attr, int ch) {
    if (attr.quant == nullptr || attr.quant->channel_count <= 0) {
        return 1.0f;
    }
    int idx = (ch >= 0 && ch < attr.quant->channel_count) ? ch : 0;
    return attr.quant->quant_infos[idx].scale;
}

inline float read_elem_as_float(const void* base, bsnn_tensor_dtype dtype, size_t elem_idx) {
    switch (dtype) {
        case BSNN_TENSOR_INT8:
            return static_cast<float>(static_cast<const int8_t*>(base)[elem_idx]);
        case BSNN_TENSOR_INT16:
            return static_cast<float>(static_cast<const int16_t*>(base)[elem_idx]);
        case BSNN_TENSOR_UINT8:
            return static_cast<float>(static_cast<const uint8_t*>(base)[elem_idx]);
        case BSNN_TENSOR_UINT16:
            return static_cast<float>(static_cast<const uint16_t*>(base)[elem_idx]);
        case BSNN_TENSOR_FP32:
            return static_cast<const float*>(base)[elem_idx];
        default:
            return static_cast<float>(static_cast<const int8_t*>(base)[elem_idx]);
    }
}

cv::Mat max_pool_2d(const cv::Mat& src, int radius) {
    int k = 2 * radius + 1;
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(k, k));
    cv::Mat dst;
    cv::dilate(src, dst, kernel, cv::Point(-1, -1), 1, cv::BORDER_CONSTANT,
               cv::Scalar(-std::numeric_limits<float>::infinity()));
    return dst;
}

void simple_nms(const cv::Mat& scores, int radius, cv::Mat& out_scores) {
    const int H = scores.rows;
    const int W = scores.cols;
    cv::Mat mp = max_pool_2d(scores, radius);
    cv::Mat max_mask(H, W, CV_8U);
    for (int y = 0; y < H; ++y) {
        const float* sp = scores.ptr<float>(y);
        const float* mp_p = mp.ptr<float>(y);
        uint8_t* mk = max_mask.ptr<uint8_t>(y);
        for (int x = 0; x < W; ++x) {
            mk[x] = (sp[x] == mp_p[x]) ? 1 : 0;
        }
    }

    cv::Mat mask_f(H, W, CV_32F);
    cv::Mat supp_scores(H, W, CV_32F);
    for (int iter = 0; iter < 2; ++iter) {
        max_mask.convertTo(mask_f, CV_32F);
        cv::Mat supp_f = max_pool_2d(mask_f, radius);
        for (int y = 0; y < H; ++y) {
            const float* sp = scores.ptr<float>(y);
            const float* sf = supp_f.ptr<float>(y);
            float* ss = supp_scores.ptr<float>(y);
            for (int x = 0; x < W; ++x) {
                ss[x] = (sf[x] > 0.0f) ? 0.0f : sp[x];
            }
        }
        cv::Mat new_mp = max_pool_2d(supp_scores, radius);
        for (int y = 0; y < H; ++y) {
            const float* ss = supp_scores.ptr<float>(y);
            const float* nmp = new_mp.ptr<float>(y);
            const float* sf = supp_f.ptr<float>(y);
            uint8_t* mk = max_mask.ptr<uint8_t>(y);
            for (int x = 0; x < W; ++x) {
                if (sf[x] <= 0.0f && ss[x] == nmp[x]) {
                    mk[x] = 1;
                }
            }
        }
    }

    out_scores.create(H, W, CV_32F);
    for (int y = 0; y < H; ++y) {
        const float* sp = scores.ptr<float>(y);
        const uint8_t* mk = max_mask.ptr<uint8_t>(y);
        float* op = out_scores.ptr<float>(y);
        for (int x = 0; x < W; ++x) {
            op[x] = mk[x] ? sp[x] : 0.0f;
        }
    }
}

void load_normalized_desc_cell(const bsnn_tensor_attr& desc_attr, const void* desc_data,
                               const float* scales, int pitch_c, int pitch_w,
                               int xi, int yi, float* vec256) {
    const size_t base = (static_cast<size_t>(yi) * pitch_w + xi) * pitch_c;
    double norm_sq = 0.0;
    if (desc_attr.dtype == BSNN_TENSOR_INT8) {
        const int8_t* p = static_cast<const int8_t*>(desc_data) + base;
        for (int c = 0; c < kDescDim; ++c) {
            float v = static_cast<float>(p[c]) * scales[c];
            vec256[c] = v;
            norm_sq += static_cast<double>(v) * v;
        }
    } else {
        for (int c = 0; c < kDescDim; ++c) {
            float v = read_elem_as_float(desc_data, desc_attr.dtype, base + c) * scales[c];
            vec256[c] = v;
            norm_sq += static_cast<double>(v) * v;
        }
    }
    float inv_norm = 1.0f / std::max(static_cast<float>(std::sqrt(norm_sq)), 1e-12f);
    for (int c = 0; c < kDescDim; ++c) {
        vec256[c] *= inv_norm;
    }
}

}  // namespace

void preprocess_superpoint(const cv::Mat& src_bgr, cv::Mat& dst_bgr, int target_w, int target_h) {
    if (src_bgr.cols == target_w && src_bgr.rows == target_h) {
        dst_bgr = src_bgr;
        return;
    }
    cv::resize(src_bgr, dst_bgr, cv::Size(target_w, target_h), 0.0, 0.0, cv::INTER_AREA);
}

bool pack_bgr_to_bsnn_input(const cv::Mat& bgr_img, const bsnn_tensor_attr& in_attr, void* dst_buf) {
    if (bgr_img.empty() || dst_buf == nullptr) return false;
    const int w = static_cast<int>(in_attr.dims[0]);
    const int h = static_cast<int>(in_attr.dims[1]);
    const int c = static_cast<int>(in_attr.dims[2]);
    if (c != 3 || bgr_img.cols != w || bgr_img.rows != h || bgr_img.channels() != 3) {
        std::cerr << "pack_bgr_to_bsnn_input: shape mismatch img=(" << bgr_img.cols << "x"
                  << bgr_img.rows << "x" << bgr_img.channels() << ") attr=(" << w << "x" << h
                  << "x" << c << ")" << std::endl;
        return false;
    }

    const int pitch_w = std::max(w, static_cast<int>(in_attr.pitches[0]));
    const int pitch_h = std::max(h, static_cast<int>(in_attr.pitches[1]));
    const size_t required_bytes = static_cast<size_t>(c) * pitch_h * pitch_w;
    if (required_bytes > in_attr.size) {
        std::cerr << "pack_bgr_to_bsnn_input: required " << required_bytes
                  << " > attr.size " << in_attr.size << std::endl;
        return false;
    }

    cv::Mat cont = bgr_img.isContinuous() ? bgr_img : bgr_img.clone();
    const uint8_t* src = cont.data;
    uint8_t* dst = static_cast<uint8_t*>(dst_buf);
    uint8_t* plane0 = dst;
    uint8_t* plane1 = dst + static_cast<size_t>(pitch_h) * pitch_w;
    uint8_t* plane2 = dst + static_cast<size_t>(2) * pitch_h * pitch_w;

    for (int y = 0; y < h; ++y) {
        const uint8_t* row_src = src + static_cast<size_t>(y) * w * 3;
        uint8_t* r0 = plane0 + static_cast<size_t>(y) * pitch_w;
        uint8_t* r1 = plane1 + static_cast<size_t>(y) * pitch_w;
        uint8_t* r2 = plane2 + static_cast<size_t>(y) * pitch_w;
        for (int x = 0; x < w; ++x) {
            r0[x] = row_src[3 * x + 0];
            r1[x] = row_src[3 * x + 1];
            r2[x] = row_src[3 * x + 2];
        }
    }
    return true;
}

bool superpoint_postprocess(const bsnn_tensor_attr& semi_attr, const void* semi_data,
                            const bsnn_tensor_attr& desc_attr, const void* desc_data,
                            const SuperPointConfig& cfg, SuperPointOutput& out) {
    out.keypoints.clear();
    out.descriptors.clear();
    if (semi_data == nullptr || desc_data == nullptr) return false;

    // DWH layout: dims = [C, W, H, 1], pitches = [pitch_c, pitch_w, pitch_h, 1]
    const int semi_c = static_cast<int>(semi_attr.dims[0]);
    const int feat_w = static_cast<int>(semi_attr.dims[1]);
    const int feat_h = static_cast<int>(semi_attr.dims[2]);
    const int semi_pitch_c = std::max(semi_c, static_cast<int>(semi_attr.pitches[0]));
    const int semi_pitch_w = std::max(feat_w, static_cast<int>(semi_attr.pitches[1]));

    const int desc_c = static_cast<int>(desc_attr.dims[0]);
    const int desc_w = static_cast<int>(desc_attr.dims[1]);
    const int desc_h = static_cast<int>(desc_attr.dims[2]);
    const int desc_pitch_c = std::max(desc_c, static_cast<int>(desc_attr.pitches[0]));
    const int desc_pitch_w = std::max(desc_w, static_cast<int>(desc_attr.pitches[1]));

    if (semi_c != kSemiCh || desc_c != kDescDim || desc_w != feat_w || desc_h != feat_h) {
        std::cerr << "superpoint_postprocess: unexpected tensor dims semi=(" << semi_c << ","
                  << feat_w << "," << feat_h << ") desc=(" << desc_c << "," << desc_w << ","
                  << desc_h << ")" << std::endl;
        return false;
    }

    float semi_scales[kSemiCh];
    for (int c = 0; c < kSemiCh; ++c) semi_scales[c] = get_scale(semi_attr, c);
    float desc_scales[kDescDim];
    for (int c = 0; c < kDescDim; ++c) desc_scales[c] = get_scale(desc_attr, c);

    // 1. Softmax over 65 channels + depth-to-space into [feat_h*8, feat_w*8] heatmap
    const int img_h = feat_h * kCell;
    const int img_w = feat_w * kCell;
    cv::Mat heatmap(img_h, img_w, CV_32F);
    float logits[kSemiCh];

    for (int y = 0; y < feat_h; ++y) {
        for (int x = 0; x < feat_w; ++x) {
            const size_t base = (static_cast<size_t>(y) * semi_pitch_w + x) * semi_pitch_c;
            float max_v = -1e30f;
            if (semi_attr.dtype == BSNN_TENSOR_INT8) {
                const int8_t* p = static_cast<const int8_t*>(semi_data) + base;
                for (int c = 0; c < kSemiCh; ++c) {
                    float v = static_cast<float>(p[c]) * semi_scales[c];
                    logits[c] = v;
                    if (v > max_v) max_v = v;
                }
            } else {
                for (int c = 0; c < kSemiCh; ++c) {
                    float v = read_elem_as_float(semi_data, semi_attr.dtype, base + c) * semi_scales[c];
                    logits[c] = v;
                    if (v > max_v) max_v = v;
                }
            }
            float sum_exp = 0.0f;
            for (int c = 0; c < kSemiCh; ++c) {
                logits[c] = std::exp(logits[c] - max_v);
                sum_exp += logits[c];
            }
            const float inv_sum = 1.0f / sum_exp;
            for (int dy = 0; dy < kCell; ++dy) {
                float* row = heatmap.ptr<float>(y * kCell + dy) + x * kCell;
                for (int dx = 0; dx < kCell; ++dx) {
                    row[dx] = logits[dy * kCell + dx] * inv_sum;
                }
            }
        }
    }

    // 2. NMS + border suppression + threshold + top-K
    cv::Mat nms_map;
    if (cfg.nms_radius > 0) {
        simple_nms(heatmap, cfg.nms_radius, nms_map);
    } else {
        nms_map = heatmap;
    }

    const int b = std::max(0, cfg.remove_borders);
    std::vector<SuperPointKeypoint> kpts;
    kpts.reserve(2048);
    for (int y = b; y < img_h - b; ++y) {
        const float* row = nms_map.ptr<float>(y);
        for (int x = b; x < img_w - b; ++x) {
            if (row[x] > cfg.det_threshold) {
                kpts.push_back(SuperPointKeypoint{static_cast<float>(x), static_cast<float>(y), row[x]});
            }
        }
    }

    if (cfg.max_keypoints > 0 && static_cast<int>(kpts.size()) > cfg.max_keypoints) {
        std::nth_element(kpts.begin(), kpts.begin() + cfg.max_keypoints, kpts.end(),
                         [](const SuperPointKeypoint& a, const SuperPointKeypoint& b) {
                             return a.score > b.score;
                         });
        kpts.resize(cfg.max_keypoints);
    }
    std::stable_sort(kpts.begin(), kpts.end(),
                     [](const SuperPointKeypoint& a, const SuperPointKeypoint& b) {
                         return a.score > b.score;
                     });

    // 3. Per-corner L2-normalised bilinear descriptor sampling + final L2-normalisation
    const size_t N = kpts.size();
    out.keypoints = std::move(kpts);
    out.descriptors.assign(N * kDescDim, 0.0f);

    float corner_vec[kDescDim];
    for (size_t i = 0; i < N; ++i) {
        const float gx = (out.keypoints[i].x + 0.5f) / static_cast<float>(kCell) - 0.5f;
        const float gy = (out.keypoints[i].y + 0.5f) / static_cast<float>(kCell) - 0.5f;
        const int x0 = static_cast<int>(std::floor(gx));
        const int y0 = static_cast<int>(std::floor(gy));
        float* dst = out.descriptors.data() + i * kDescDim;

        for (int dy = 0; dy <= 1; ++dy) {
            const int yi = y0 + dy;
            if (yi < 0 || yi >= desc_h) continue;
            const float wy = 1.0f - std::abs(gy - static_cast<float>(yi));
            for (int dx = 0; dx <= 1; ++dx) {
                const int xi = x0 + dx;
                if (xi < 0 || xi >= desc_w) continue;
                const float w = (1.0f - std::abs(gx - static_cast<float>(xi))) * wy;
                if (w <= 0.0f) continue;
                load_normalized_desc_cell(desc_attr, desc_data, desc_scales, desc_pitch_c,
                                          desc_pitch_w, xi, yi, corner_vec);
                for (int c = 0; c < kDescDim; ++c) {
                    dst[c] += w * corner_vec[c];
                }
            }
        }

        double norm_sq = 0.0;
        for (int c = 0; c < kDescDim; ++c) {
            norm_sq += static_cast<double>(dst[c]) * dst[c];
        }
        float inv_norm = 1.0f / std::max(static_cast<float>(std::sqrt(norm_sq)), 1e-12f);
        for (int c = 0; c < kDescDim; ++c) {
            dst[c] *= inv_norm;
        }
    }
    return true;
}

void draw_superpoint_keypoints(cv::Mat& bgr_img, const std::vector<SuperPointKeypoint>& kpts,
                               int max_draw) {
    const int n = std::min(static_cast<int>(kpts.size()), max_draw);
    for (int i = 0; i < n; ++i) {
        const auto& kp = kpts[i];
        cv::Point pt(static_cast<int>(std::round(kp.x)), static_cast<int>(std::round(kp.y)));
        cv::circle(bgr_img, pt, 3, cv::Scalar(0, 255, 0), -1, cv::LINE_AA);
        cv::circle(bgr_img, pt, 3, cv::Scalar(0, 80, 0), 1, cv::LINE_AA);
    }
    char buf[96];
    std::snprintf(buf, sizeof(buf), "SuperPoint C1200: %zu keypoints", kpts.size());
    cv::putText(bgr_img, buf, cv::Point(12, 28), cv::FONT_HERSHEY_SIMPLEX, 0.65,
                cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
    cv::putText(bgr_img, buf, cv::Point(12, 28), cv::FONT_HERSHEY_SIMPLEX, 0.65,
                cv::Scalar(0, 255, 0), 1, cv::LINE_AA);
}

void draw_superpoint_matches(const cv::Mat& img0, const SuperPointOutput& f0,
                             const cv::Mat& img1, const SuperPointOutput& f1,
                             cv::Mat& vis_out, int& num_matches, float min_sim) {
    const int n0 = static_cast<int>(f0.keypoints.size());
    const int n1 = static_cast<int>(f1.keypoints.size());
    std::vector<int> nn01(n0, -1), nn10(n1, -1);
    std::vector<float> best01(n0, -1.0f), best10(n1, -1.0f);

    for (int i = 0; i < n0; ++i) {
        const float* d0 = f0.descriptors.data() + static_cast<size_t>(i) * kDescDim;
        for (int j = 0; j < n1; ++j) {
            const float* d1 = f1.descriptors.data() + static_cast<size_t>(j) * kDescDim;
            float dot = 0.0f;
            for (int c = 0; c < kDescDim; ++c) dot += d0[c] * d1[c];
            if (dot > best01[i]) {
                best01[i] = dot;
                nn01[i] = j;
            }
            if (dot > best10[j]) {
                best10[j] = dot;
                nn10[j] = i;
            }
        }
    }

    const int H = std::max(img0.rows, img1.rows);
    const int W = img0.cols + img1.cols;
    vis_out = cv::Mat::zeros(H, W, CV_8UC3);
    img0.copyTo(vis_out(cv::Rect(0, 0, img0.cols, img0.rows)));
    img1.copyTo(vis_out(cv::Rect(img0.cols, 0, img1.cols, img1.rows)));

    for (const auto& kp : f0.keypoints) {
        cv::circle(vis_out, cv::Point(static_cast<int>(kp.x), static_cast<int>(kp.y)),
                   2, cv::Scalar(255, 160, 0), -1, cv::LINE_AA);
    }
    for (const auto& kp : f1.keypoints) {
        cv::circle(vis_out, cv::Point(img0.cols + static_cast<int>(kp.x), static_cast<int>(kp.y)),
                   2, cv::Scalar(255, 160, 0), -1, cv::LINE_AA);
    }

    num_matches = 0;
    for (int i = 0; i < n0; ++i) {
        int j = nn01[i];
        if (j >= 0 && nn10[j] == i && best01[i] >= min_sim) {
            cv::Point p0(static_cast<int>(f0.keypoints[i].x), static_cast<int>(f0.keypoints[i].y));
            cv::Point p1(img0.cols + static_cast<int>(f1.keypoints[j].x),
                         static_cast<int>(f1.keypoints[j].y));
            cv::line(vis_out, p0, p1, cv::Scalar(0, 255, 0), 1, cv::LINE_AA);
            cv::circle(vis_out, p0, 2, cv::Scalar(0, 255, 0), -1, cv::LINE_AA);
            cv::circle(vis_out, p1, 2, cv::Scalar(0, 255, 0), -1, cv::LINE_AA);
            ++num_matches;
        }
    }

    char buf[128];
    std::snprintf(buf, sizeof(buf), "SuperPoint C1200: kpts=(%d, %d) mutual_matches=%d (sim>=%.2f)",
                  n0, n1, num_matches, min_sim);
    cv::putText(vis_out, buf, cv::Point(12, 28), cv::FONT_HERSHEY_SIMPLEX, 0.65,
                cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
    cv::putText(vis_out, buf, cv::Point(12, 28), cv::FONT_HERSHEY_SIMPLEX, 0.65,
                cv::Scalar(0, 255, 0), 1, cv::LINE_AA);
}

bool save_lgf1_features(const std::string& path, const SuperPointOutput& out, int max_n) {
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (fp == nullptr) return false;
    const int n = std::min(static_cast<int>(out.keypoints.size()), max_n);
    const char magic[4] = {'L', 'G', 'F', '1'};
    const int32_t header[3] = {n, kDescDim, 0};
    std::vector<float> kpts_xy(static_cast<size_t>(n) * 2);
    for (int i = 0; i < n; ++i) {
        kpts_xy[2 * i + 0] = out.keypoints[i].x;
        kpts_xy[2 * i + 1] = out.keypoints[i].y;
    }
    bool ok = (std::fwrite(magic, 1, 4, fp) == 4) &&
              (std::fwrite(header, 4, 3, fp) == 3) &&
              (std::fwrite(kpts_xy.data(), 4, kpts_xy.size(), fp) == kpts_xy.size()) &&
              (std::fwrite(out.descriptors.data(), 4, static_cast<size_t>(n) * kDescDim, fp) ==
               static_cast<size_t>(n) * kDescDim);
    std::fclose(fp);
    return ok;
}
