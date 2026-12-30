#include "gguf.hpp"
#include "model_config.hpp"
#include <windows.h>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace glimmer {

namespace {

struct Cursor {
    const uint8_t* ptr;
    const uint8_t* end;

    template <typename T>
    T read() {
        if (ptr + sizeof(T) > end) throw std::runtime_error("GGUF unexpected EOF");
        T val;
        std::memcpy(&val, ptr, sizeof(T));
        ptr += sizeof(T);
        return val;
    }

    std::string read_string() {
        uint64_t len = read<uint64_t>();
        if (ptr + len > end) throw std::runtime_error("GGUF string EOF");
        std::string s(reinterpret_cast<const char*>(ptr), len);
        ptr += len;
        return s;
    }

    void skip(size_t n) {
        if (ptr + n > end) throw std::runtime_error("GGUF skip EOF");
        ptr += n;
    }

    void skip_value(uint32_t vtype) {
        switch (vtype) {
            case 0: case 1: case 7: skip(1); break;
            case 2: case 3: skip(2); break;
            case 4: case 5: case 6: skip(4); break;
            case 10: case 11: case 12: skip(8); break;
            case 8: { uint64_t len = read<uint64_t>(); skip(len); break; }
            case 9: {
                uint32_t etype = read<uint32_t>();
                uint64_t cnt   = read<uint64_t>();
                if (etype == 0 || etype == 1 || etype == 7) skip(cnt * 1);
                else if (etype == 2 || etype == 3) skip(cnt * 2);
                else if (etype == 4 || etype == 5 || etype == 6) skip(cnt * 4);
                else if (etype == 10 || etype == 11 || etype == 12) skip(cnt * 8);
                else {
                    for (uint64_t i = 0; i < cnt; ++i) skip_value(etype);
                }
                break;
            }
            default:
                throw std::runtime_error("Unknown GGUF metadata type: " + std::to_string(vtype));
        }
    }
};

size_t compute_tensor_bytes(const std::vector<uint64_t>& dims, GGMLType type) {
    uint64_t ne = 1;
    for (uint64_t d : dims) ne *= d;
    switch (type) {
        case GGMLType::F32:  return ne * 4;
        case GGMLType::F16:  return ne * 2;
        case GGMLType::BF16: return ne * 2;
        case GGMLType::Q4_0: return (ne / 32) * 18;
        case GGMLType::Q4_1: return (ne / 32) * 20;
        case GGMLType::Q5_0: return (ne / 32) * 22;
        case GGMLType::Q5_1: return (ne / 32) * 24;
        case GGMLType::Q8_0: return (ne / 32) * 34;
        case GGMLType::Q8_1: return (ne / 32) * 36;
        case GGMLType::Q2_K: return (ne / QK_K) * 84;
        case GGMLType::Q3_K: return (ne / QK_K) * 110;
        case GGMLType::Q4_K: return (ne / QK_K) * sizeof(block_q4_K);
        case GGMLType::Q5_K: return (ne / QK_K) * 176;
        case GGMLType::Q6_K:   return (ne / QK_K) * 210;
        case GGMLType::Q8_K:   return (ne / QK_K) * 292;
        case GGMLType::IQ4_NL: return (ne / 32)   * 18;
        case GGMLType::IQ4_XS: return (ne / QK_K) * 136;
        default:
            throw std::runtime_error("Unsupported GGMLType: " + std::to_string(static_cast<uint32_t>(type)));
    }
}

} // namespace

GGUFFile::~GGUFFile() {
    close();
}

void GGUFFile::close() {
    if (base_) {
        UnmapViewOfFile(base_);
        base_ = nullptr;
    }
    if (map_handle_) {
        CloseHandle(static_cast<HANDLE>(map_handle_));
        map_handle_ = nullptr;
    }
    if (file_handle_ && file_handle_ != INVALID_HANDLE_VALUE) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
    tensors_.clear();
}

bool GGUFFile::open(const std::string& path) {
    close();
    HANDLE fh = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "[GGUF] Failed to open file: %s (err=%lu)\n", path.c_str(), GetLastError());
        return false;
    }
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(fh, &sz)) {
        CloseHandle(fh);
        return false;
    }
    HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mh) {
        CloseHandle(fh);
        return false;
    }
    const uint8_t* ptr = static_cast<const uint8_t*>(MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0));
    if (!ptr) {
        CloseHandle(mh);
        CloseHandle(fh);
        return false;
    }

    file_handle_ = fh;
    map_handle_  = mh;
    base_        = ptr;
    file_size_   = static_cast<size_t>(sz.QuadPart);

    Cursor c{base_, base_ + file_size_};
    uint32_t magic = c.read<uint32_t>();
    if (magic != 0x46554747u) { // "GGUF"
        fprintf(stderr, "[GGUF] Invalid magic in %s\n", path.c_str());
        close();
        return false;
    }
    uint32_t version   = c.read<uint32_t>();
    uint64_t n_tensors = c.read<uint64_t>();
    uint64_t n_kv      = c.read<uint64_t>();
    (void)version;

    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = c.read_string();
        uint32_t vtype  = c.read<uint32_t>();
        if (key == "general.alignment" && vtype == 4) {
            alignment = c.read<uint32_t>();
        } else {
            c.skip_value(vtype);
        }
    }

    std::vector<TensorInfo> list;
    list.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorInfo info;
        info.name = c.read_string();
        uint32_t ndims = c.read<uint32_t>();
        info.dims.resize(ndims);
        for (uint32_t d = 0; d < ndims; ++d) {
            info.dims[d] = c.read<uint64_t>();
        }
        info.type   = static_cast<GGMLType>(c.read<uint32_t>());
        info.offset = c.read<uint64_t>();
        info.nbytes = compute_tensor_bytes(info.dims, info.type);
        list.push_back(std::move(info));
    }

    uint64_t pos = static_cast<uint64_t>(c.ptr - base_);
    data_offset_ = (pos + alignment - 1) & ~(alignment - 1);

    for (auto& info : list) {
        info.data = base_ + data_offset_ + info.offset;
        tensors_[info.name] = std::move(info);
    }
    return true;
}

const TensorInfo* GGUFFile::get_tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

const TensorInfo& GGUFFile::require_tensor(const std::string& name) const {
    const TensorInfo* t = get_tensor(name);
    if (!t) throw std::runtime_error("Missing required GGUF tensor: " + name);
    return *t;
}

} // namespace glimmer
