#pragma once
#include "types.hpp"
#include <string>

// Reads config.json and populates ModelConfig.
//
// What to implement:
//   1. Open tinyllama/config.json with a JSON parser (nlohmann_json).
//   2. Extract: hidden_size -> dim, intermediate_size -> hidden_dim,
//      num_hidden_layers, num_attention_heads, num_key_value_heads,
//      vocab_size, max_position_embeddings, rms_norm_eps,
//      bos_token_id, eos_token_id.
//   3. Compute derived: head_size = dim / n_heads.
//   4. Return populated ModelConfig.
//
// Reference: yalm's model.h Config struct (references/yalm/src/model.h)
//            for how they parse and store config.

class ConfigLoader {
public:
    ModelConfig load(const std::string& path) const;
};
