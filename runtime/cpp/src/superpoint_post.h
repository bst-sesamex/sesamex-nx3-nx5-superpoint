#ifndef SUPERPOINT_POST_H_
#define SUPERPOINT_POST_H_

#include <cstdint>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "bsnn.h"

struct SuperPointKeypoint {
    float x = 0.0f;
    float y = 0.0f;
    float score = 0.0f;
};

struct SuperPointConfig {
    int nms_radius = 4;
    float det_threshold = 0.005f;
    int remove_borders = 4;
    int max_keypoints = 1000;
};

struct SuperPointOutput {
    std::vector<SuperPointKeypoint> keypoints;
    std::vector<float> descriptors;  // row-major [N, 256], L2-normalised
};

void preprocess_superpoint(const cv::Mat& src_bgr, cv::Mat& dst_bgr, int target_w, int target_h);

bool pack_bgr_to_bsnn_input(const cv::Mat& bgr_img, const bsnn_tensor_attr& in_attr, void* dst_buf);

bool superpoint_postprocess(const bsnn_tensor_attr& semi_attr, const void* semi_data,
                            const bsnn_tensor_attr& desc_attr, const void* desc_data,
                            const SuperPointConfig& cfg, SuperPointOutput& out);

void draw_superpoint_keypoints(cv::Mat& bgr_img, const std::vector<SuperPointKeypoint>& kpts,
                               int max_draw = 1000);

void draw_superpoint_matches(const cv::Mat& img0, const SuperPointOutput& f0,
                             const cv::Mat& img1, const SuperPointOutput& f1,
                             cv::Mat& vis_out, int& num_matches, float min_sim = 0.7f);

bool save_lgf1_features(const std::string& path, const SuperPointOutput& out, int max_n = 512);

#endif  // SUPERPOINT_POST_H_
