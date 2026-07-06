#include "config_loader.hpp"
#include <nlohmann/json.hpp>
#include <fstream>
#include <iostream>

using json = nlohmann::json;

ModelConfig ConfigLoader::load(const std::string& path) const {
    ModelConfig cfg = {};

    std::ifstream file(path);
    if (!file.is_open()) {
        std::cerr << "Error: cannot open " << path << "\n";
        return cfg;
    }

    json j;
    file >> j;

    // Extract from the TinyLlama config.json keys
    cfg.dim          = j.value("hidden_size", 0);
    cfg.hidden_dim   = j.value("intermediate_size", 0);
    cfg.n_layers     = j.value("num_hidden_layers", 0);
    cfg.n_heads      = j.value("num_attention_heads", 0);
    cfg.n_kv_heads   = j.value("num_key_value_heads", cfg.n_heads);  // default = n_heads if not GQA
    cfg.vocab_size   = j.value("vocab_size", 0);
    cfg.max_seq_len  = j.value("max_position_embeddings", 0);
    cfg.rms_norm_eps = j.value("rms_norm_eps", 1e-5f);
    cfg.bos_token_id = j.value("bos_token_id", 1);
    cfg.eos_token_id = j.value("eos_token_id", 2);

    // Derived values
    cfg.head_size = cfg.dim / cfg.n_heads;

    return cfg;
}
