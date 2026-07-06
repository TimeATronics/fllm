#pragma once
#include "types.hpp"
#include <string>
#include <cstdint>

// Memory-maps model.safetensors and locates all weight tensors.
//
// Safetensors format:
//   [8 bytes: header_size (uint64)]
//   [header_size bytes: JSON header]
//   [remaining bytes: raw tensor data]
//
// The JSON maps tensor_name -> {dtype, shape, data_offsets[2]}.
// Tensor data starts at: 8 + header_size + data_offsets[0].
//
// What to implement:
//   1. Open the file, read 8-byte header size.
//   2. Parse JSON header into a map: string -> (offset, dtype, shape).
//   3. Memory-map the file (MapViewOfFile on Windows, mmap on POSIX).
//   4. For each weight name in ModelWeights ("model.layers.0.self_attn.q_proj.weight", etc.),
//      look up the offset and compute: ptr = base + header_size + 8 + data_offset.
//   5. Populate ModelWeights struct with these pointers.
//   6. IMPORTANT: safetensors uses bfloat16. You'll need to either:
//      a. Convert bf16 -> f32 at load time (allocating new memory), or
//      b. Write a bf16->f32 conversion kernel for the forward pass.
//      Option (a) is simpler to start with but doubles memory.
//      See references/yalm/src/model.cpp for how they handle the conversion.
//
// Tensor name pattern for TinyLlama:
//   model.embed_tokens.weight
//   model.layers.{i}.input_layernorm.weight
//   model.layers.{i}.self_attn.q_proj.weight
//   model.layers.{i}.self_attn.k_proj.weight
//   model.layers.{i}.self_attn.v_proj.weight
//   model.layers.{i}.self_attn.o_proj.weight
//   model.layers.{i}.post_attention_layernorm.weight
//   model.layers.{i}.mlp.gate_proj.weight
//   model.layers.{i}.mlp.down_proj.weight
//   model.layers.{i}.mlp.up_proj.weight
//   model.norm.weight
//   lm_head.weight

class SafetensorsMapper {
public:
    ~SafetensorsMapper();

    ModelWeights map_file(const std::string& path, const ModelConfig& config);

private:
    void* m_mapped_file = nullptr;
    void* m_file_handle = nullptr;
    size_t m_file_size = 0;

    // Lookup helper: given a raw tensor name, find its offset and validate shape.
    struct TensorInfo {
        size_t offset;
        std::vector<int64_t> shape;
    };
    std::vector<float> m_converted_buffers;  // owned memory for bf16->f32 conversion
};
