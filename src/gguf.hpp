#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace glimmer {

enum class GGMLType : uint32_t {
    F32  = 0,
    F16  = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K   = 13,
    Q6_K   = 14,
    Q8_K   = 15,
    IQ4_NL = 20,
    IQ4_XS = 23,
    BF16   = 30,
};

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> dims; // ggml order: ne[0] is fastest-varying (inner/K dim for 2D weights)
    GGMLType type;
    uint64_t offset;            // offset from start of tensor data section
    size_t   nbytes;
    const uint8_t* data;        // pointer into mmap
};

class GGUFFile {
public:
    GGUFFile() = default;
    ~GGUFFile();

    GGUFFile(const GGUFFile&) = delete;
    GGUFFile& operator=(const GGUFFile&) = delete;

    bool open(const std::string& path);
    void close();

    const TensorInfo* get_tensor(const std::string& name) const;
    const TensorInfo& require_tensor(const std::string& name) const;
    bool has_tensor(const std::string& name) const { return tensors_.count(name) > 0; }

    size_t num_tensors() const { return tensors_.size(); }
    const std::unordered_map<std::string, TensorInfo>& tensors() const { return tensors_; }

private:
    void* file_handle_ = nullptr;
    void* map_handle_  = nullptr;
    const uint8_t* base_ = nullptr;
    size_t file_size_ = 0;
    uint64_t data_offset_ = 0;
    std::unordered_map<std::string, TensorInfo> tensors_;
};

} // namespace glimmer
