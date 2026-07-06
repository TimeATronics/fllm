#include "safetensors_mapper.hpp"
#include <nlohmann/json.hpp>
#include <fstream>
#include <iostream>
#include <cstring>

// Windows memory-mapping headers
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

using json = nlohmann::json;

SafetensorsMapper::~SafetensorsMapper() {
    // Clean up: unmap view and close file handle
    if (m_mapped_file) {
        UnmapViewOfFile(m_mapped_file);
    }
    if (m_file_handle) {
        CloseHandle(m_file_handle);
    }
}

ModelWeights SafetensorsMapper::map_file(const std::string& path, const ModelConfig& config) {
    ModelWeights w = {};

    // 1. Open file
    HANDLE hFile = CreateFileA(
        path.c_str(), GENERIC_READ, FILE_SHARE_READ, NULL,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL
    );
    if (hFile == INVALID_HANDLE_VALUE) {
        std::cerr << "Error: cannot open " << path << "\n";
        return w;
    }

    LARGE_INTEGER fileSize;
    GetFileSizeEx(hFile, &fileSize);
    m_file_size = static_cast<size_t>(fileSize.QuadPart);

    // 2. Create file mapping
    HANDLE hMapping = CreateFileMappingA(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hMapping) {
        CloseHandle(hFile);
        std::cerr << "Error: cannot create file mapping\n";
        return w;
    }

    // 3. Map into memory
    void* base = MapViewOfFile(hMapping, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(hMapping);  // safe to close after mapping
    m_file_handle = hFile;

    if (!base) {
        CloseHandle(hFile);
        std::cerr << "Error: cannot map view of file\n";
        return w;
    }
    m_mapped_file = base;

    // 4. Read safetensors header
    // Format: [8 bytes: header_size (uint64)] [header JSON] [raw tensor data]
    uint64_t header_size;
    std::memcpy(&header_size, base, 8);
    std::string header_json(static_cast<char*>(base) + 8, header_size);
    json header = json::parse(header_json);

    size_t data_start = 8 + header_size;

    // 5. Build tensor lookup map
    // Header is: {"__metadata__": {...}, "tensor_name": {"dtype": "...", "shape": [...], "data_offsets": [start, end]}}
    std::unordered_map<std::string, TensorInfo> tensor_map;
    for (auto& [tensor_name, info] : header.items()) {
        if (tensor_name == "__metadata__") continue;
        TensorInfo ti;
        ti.offset = info["data_offsets"][0].get<size_t>();
        ti.shape = info["shape"].get<std::vector<int64_t>>();
        tensor_map[tensor_name] = ti;
    }

    // Helper: get pointer to tensor data (handles bf16 -> f32 conversion if needed)
    // For now, assumes float32 data. Your actual weights are bfloat16.
    // TODO: detect dtype from header and convert bf16 -> f32 on the fly.
    auto get_tensor = [&](const std::string& name, size_t expected_elems) -> float* {
        if (tensor_map.find(name) == tensor_map.end()) {
            std::cerr << "Warning: tensor " << name << " not found\n";
            return nullptr;
        }
        auto& ti = tensor_map[name];
        // If the file stores bfloat16, we need to convert.
        // For now: placeholder returning nullptr.
        // Implement conversion later.
        (void)expected_elems;
        return nullptr;
    };

    // 6. Populate ModelWeights (will be populated after bf16->f32 conversion is implemented)
    // Example:
    // w.token_embedding_table = get_tensor("model.embed_tokens.weight", config.vocab_size * config.dim);
    //
    // For layers 0..n_layers-1:
    //   w.wq[l * config.dim * config.dim] = get_tensor(
    //       "model.layers." + std::to_string(l) + ".self_attn.q_proj.weight",
    //       config.dim * config.dim);
    //   ... same for wk, wv, wo, w1, w2, w3, rms_att_weight, rms_ffn_weight
    // w.rms_final_weight = get_tensor("model.norm.weight", config.dim);
    // w.lm_head = get_tensor("lm_head.weight", config.vocab_size * config.dim);

    std::cout << "Mapped " << m_file_size << " bytes from " << path << "\n";
    std::cout << "Found " << tensor_map.size() << " tensors\n";
    std::cout << "TODO: implement bf16->f32 conversion to populate ModelWeights\n";

    return w;
}
