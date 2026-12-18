#ifndef REPGHOST_BSNN_MODEL_LOAD_H_
#define REPGHOST_BSNN_MODEL_LOAD_H_

#include <cstdint>
#include <cstring>
#include <dirent.h>
#include <iostream>
#include <string>
#include <sys/stat.h>
#include <vector>

#include "bsnn.h"

class BSNN_MODEL {
public:
    explicit BSNN_MODEL(const std::string& model_dir, bool quiet = false)
        : model_dir_(model_dir), quiet_(quiet) {
        InitModel();
    }
    ~BSNN_MODEL() { ReleaseModel(); }

    BSNN_MODEL(const BSNN_MODEL&) = delete;
    BSNN_MODEL& operator=(const BSNN_MODEL&) = delete;

    // Run inference assuming input_mem_[i]->va buffers have already been filled.
    bool RunPrepared() {
        if (!model_init_succ_) return false;
        for (BSNN_MEM mem : input_mem_) {
            if (!Check(bsnn_mem_sync(ctx_, mem, BSNN_MEM_SYNC_TO_DEVICE),
                       "sync input to device")) {
                return false;
            }
        }

        bsnn_infer infer{};
        infer.non_block = 0;
        infer.timeout_ms = 10000;
        infer.dataunit = dataunit_;
        for (int task = 0; task < task_count_; ++task) {
            infer.task_id = task;
            if (!Check(bsnn_run(ctx_, &infer), "run") ||
                !Check(bsnn_wait(ctx_, &infer), "wait")) {
                return false;
            }
        }

        for (BSNN_MEM mem : output_mem_) {
            if (!Check(bsnn_mem_sync(ctx_, mem, BSNN_MEM_SYNC_FROM_DEVICE),
                       "sync output from device")) {
                return false;
            }
        }
        return true;
    }

    const std::string& MetaPath() const { return meta_path_; }
    const std::vector<bsnn_tensor_attr>& InputAttrs() const { return input_attrs_; }
    const std::vector<bsnn_tensor_attr>& OutputAttrs() const { return output_attrs_; }

    void* InputData(size_t index) {
        return index < input_mem_.size() ? input_mem_[index]->va : nullptr;
    }

    const void* OutputData(size_t index) const {
        return index < output_mem_.size() ? output_mem_[index]->va : nullptr;
    }

    bool model_init_succ_ = false;

private:
    static bool Check(BSNN_RET ret, const char* operation) {
        if (ret == BSNN_SUCCESS) return true;
        std::cerr << "bsnnrt: " << operation << " failed (" << ret << ")" << std::endl;
        return false;
    }

    std::string FindMeta() const {
        struct stat path_stat {};
        if (stat(model_dir_.c_str(), &path_stat) != 0) return {};
        if (S_ISREG(path_stat.st_mode)) {
            return model_dir_.size() >= 5 &&
                           model_dir_.compare(model_dir_.size() - 5, 5, ".meta") == 0
                       ? model_dir_
                       : std::string{};
        }
        if (!S_ISDIR(path_stat.st_mode)) return {};

        DIR* dir = opendir(model_dir_.c_str());
        if (dir == nullptr) return {};
        std::string result;
        while (dirent* entry = readdir(dir)) {
            const std::string name(entry->d_name);
            if (name.size() >= 5 && name.compare(name.size() - 5, 5, ".meta") == 0) {
                result = model_dir_ + "/" + name;
                break;
            }
        }
        closedir(dir);
        return result;
    }

    void InitModel() {
        meta_path_ = FindMeta();
        if (meta_path_.empty()) {
            std::cerr << "bsnnrt: no .meta model found at " << model_dir_ << std::endl;
            return;
        }
        const int flags = BSNN_FLAG_DISABLE_AUTO_FLUSH |
                          BSNN_FLAG_DISABLE_AUTO_INVLD |
                          BSNN_FLAG_ENABLE_BUFFER_OUTSIDE;
        if (!Check(bsnn_init(&ctx_, meta_path_.c_str(), flags, 0, BSNN_CORE_MASK_AUTO),
                   "init")) {
            ReleaseModel();
            return;
        }

        int input_count = 0;
        int output_count = 0;
        int batch_size = 0;
        uint64_t internal_size = 0;
        if (!Check(bsnn_query(ctx_, BSNN_QUERY_MODEL_INPUTS_NUMS, &input_count,
                              sizeof(input_count)),
                   "query input count") ||
            !Check(bsnn_query(ctx_, BSNN_QUERY_MODEL_OUTPUTS_NUMS, &output_count,
                              sizeof(output_count)),
                   "query output count") ||
            !Check(bsnn_query(ctx_, BSNN_QUERY_MODEL_BATCH_SIZE, &batch_size,
                              sizeof(batch_size)),
                   "query batch size") ||
            !Check(bsnn_query(ctx_, BSNN_QUERY_TASK_COUNT, &task_count_,
                              sizeof(task_count_)),
                   "query task count") ||
            !Check(bsnn_query(ctx_, BSNN_QUERY_MODEL_INTERNAL_SIZE, &internal_size,
                              sizeof(internal_size)),
                   "query internal memory size")) {
            ReleaseModel();
            return;
        }
        if (input_count <= 0 || output_count <= 0 || batch_size != 1 || task_count_ <= 0) {
            std::cerr << "bsnnrt: unsupported model config: inputs=" << input_count
                      << ", outputs=" << output_count << ", batch=" << batch_size
                      << ", tasks=" << task_count_ << std::endl;
            ReleaseModel();
            return;
        }

        input_attrs_.resize(input_count);
        output_attrs_.resize(output_count);
        if (!Check(bsnn_query(ctx_, BSNN_QUERY_MODEL_INPUTS_ATTR, input_attrs_.data(),
                              input_attrs_.size() * sizeof(bsnn_tensor_attr)),
                   "query input attributes") ||
            !Check(bsnn_query(ctx_, BSNN_QUERY_MODEL_OUTPUTS_ATTR, output_attrs_.data(),
                              output_attrs_.size() * sizeof(bsnn_tensor_attr)),
                   "query output attributes")) {
            ReleaseModel();
            return;
        }

        for (size_t i = 0; i < input_attrs_.size(); ++i) {
            BSNN_MEM mem = bsnn_mem_create(ctx_, input_attrs_[i].size);
            if (mem == nullptr || mem->va == nullptr) {
                std::cerr << "bsnnrt: failed to create input memory " << i << std::endl;
                ReleaseModel();
                return;
            }
            std::memset(mem->va, 0, input_attrs_[i].size);
            input_mem_.push_back(mem);
            if (!Check(bsnn_set_input_mem(ctx_, static_cast<int>(i), 0, mem),
                       "set input memory")) {
                ReleaseModel();
                return;
            }
        }
        for (size_t i = 0; i < output_attrs_.size(); ++i) {
            BSNN_MEM mem = bsnn_mem_create(ctx_, output_attrs_[i].size);
            if (mem == nullptr || mem->va == nullptr) {
                std::cerr << "bsnnrt: failed to create output memory " << i << std::endl;
                ReleaseModel();
                return;
            }
            output_mem_.push_back(mem);
            if (!Check(bsnn_set_output_mem(ctx_, static_cast<int>(i), 0, mem),
                       "set output memory")) {
                ReleaseModel();
                return;
            }
        }
        if (internal_size > 0) {
            internal_mem_ = bsnn_mem_create(ctx_, internal_size);
            if (internal_mem_ == nullptr ||
                !Check(bsnn_set_internal_mem(ctx_, 0, internal_mem_),
                       "set internal memory")) {
                std::cerr << "bsnnrt: failed to create internal memory" << std::endl;
                ReleaseModel();
                return;
            }
        }
        dataunit_ = bsnn_get_dataunit(ctx_);
        if (dataunit_ == nullptr) {
            std::cerr << "bsnnrt: failed to acquire data unit" << std::endl;
            ReleaseModel();
            return;
        }

        if (!quiet_) {
            bsnn_sdk_version version{};
            if (bsnn_query(ctx_, BSNN_QUERY_SDK_VERSION, &version, sizeof(version)) ==
                BSNN_SUCCESS) {
                std::cout << "bsnnrt: loaded " << meta_path_ << " (inputs=" << input_count
                          << ", outputs=" << output_count << ", tasks=" << task_count_ << ")"
                          << std::endl;
                std::cout << "bsnnrt: userspace=" << version.so_version
                          << ", kernel=" << version.ko_version
                          << ", firmware=" << version.fw_version << std::endl;
            }
        }
        model_init_succ_ = true;
    }

    void ReleaseModel() {
        model_init_succ_ = false;
        if (ctx_ != nullptr && dataunit_ != nullptr) {
            Check(bsnn_put_dataunit(ctx_, dataunit_), "put data unit");
            dataunit_ = nullptr;
        }
        if (ctx_ != nullptr) {
            for (BSNN_MEM mem : output_mem_) {
                Check(bsnn_mem_destroy(ctx_, mem), "destroy output memory");
            }
            for (BSNN_MEM mem : input_mem_) {
                Check(bsnn_mem_destroy(ctx_, mem), "destroy input memory");
            }
            if (internal_mem_ != nullptr) {
                Check(bsnn_mem_destroy(ctx_, internal_mem_), "destroy internal memory");
            }
            Check(bsnn_deinit(ctx_), "deinit");
            ctx_ = nullptr;
        }
        input_mem_.clear();
        output_mem_.clear();
        internal_mem_ = nullptr;
    }

    std::string model_dir_;
    std::string meta_path_;
    bool quiet_ = false;
    BSNN_CTX ctx_ = nullptr;
    BSNN_DATAUNIT dataunit_ = nullptr;
    int task_count_ = 0;
    std::vector<bsnn_tensor_attr> input_attrs_;
    std::vector<bsnn_tensor_attr> output_attrs_;
    std::vector<BSNN_MEM> input_mem_;
    std::vector<BSNN_MEM> output_mem_;
    BSNN_MEM internal_mem_ = nullptr;
};

#endif  // REPGHOST_BSNN_MODEL_LOAD_H_
