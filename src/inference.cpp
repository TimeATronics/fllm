#include "inference.hpp"
#include <iostream>
#include <cmath>
#include <cstring>

Inference::Inference(const std::string& config_path,
                     const std::string& weights_path,
                     const std::string& tokenizer_path) {
    // Phase 1: Load model config
    m_config = m_config_loader.load(config_path);
    std::cout << "Loaded config: " << m_config.n_layers << " layers, "
              << m_config.dim << " dim, " << m_config.n_heads << " heads\n";

    // Phase 2: Memory-map weights
    m_weights = m_mapper.map_file(weights_path, m_config);

    // Phase 3: Load tokenizer
    m_tokenizer.load(tokenizer_path);

    // Phase 4: Allocate run state
    allocate_run_state();

    // Phase 5: Initialize sampler
    m_sampler = new Sampler(m_config.vocab_size);
}

Inference::~Inference() {
    delete m_sampler;
}

void Inference::allocate_run_state() {
    size_t kv_dim = m_config.dim * m_config.n_kv_heads / m_config.n_heads;
    size_t total = 0;

    total += m_config.dim;                            // x
    total += m_config.dim;                            // xb
    total += m_config.dim;                            // xb2
    total += m_config.hidden_dim;                     // hb
    total += m_config.hidden_dim;                     // hb2
    total += m_config.dim;                            // q
    total += kv_dim;                                  // k
    total += kv_dim;                                  // v
    total += m_config.max_seq_len;                    // att
    total += m_config.vocab_size;                     // logits
    total += m_config.n_layers * m_config.max_seq_len * kv_dim;   // key_cache
    total += m_config.n_layers * m_config.max_seq_len * kv_dim;   // value_cache

    m_state_memory.resize(total, 0.0f);

    // Assign pointers into the single allocation
    float* ptr = m_state_memory.data();
    m_state.x          = ptr; ptr += m_config.dim;
    m_state.xb         = ptr; ptr += m_config.dim;
    m_state.xb2        = ptr; ptr += m_config.dim;
    m_state.hb         = ptr; ptr += m_config.hidden_dim;
    m_state.hb2        = ptr; ptr += m_config.hidden_dim;
    m_state.q          = ptr; ptr += m_config.dim;
    m_state.k          = ptr; ptr += kv_dim;
    m_state.v          = ptr; ptr += kv_dim;
    m_state.att        = ptr; ptr += m_config.max_seq_len;
    m_state.logits     = ptr; ptr += m_config.vocab_size;
    m_state.key_cache  = ptr; ptr += m_config.n_layers * m_config.max_seq_len * kv_dim;
    m_state.value_cache= ptr; ptr += m_config.n_layers * m_config.max_seq_len * kv_dim;

    std::cout << "Allocated run state: " << (total * sizeof(float)) / (1024*1024) << " MB\n";
}

void Inference::forward(int token, int pos) {
    // This is the core forward pass.
    //
    // For now, this is a C++ placeholder that you can implement to
    // verify correctness before connecting Fortran.
    //
    // Eventually this will call:
    //   forward_pass(&m_config, &m_weights, &m_state, &token, &pos);
    //
    // The full forward pass math (from references/llm.f90/llama2.f90:480-640):
    //
    // 1. x = token_embedding_table[token, :]
    // 2. For each layer l:
    //    a. xb = rmsnorm(x, rms_att_weight[l])
    //    b. q = xb @ wq[l]   (matrix-vector multiply)
    //    c. k = xb @ wk[l]
    //    d. v = xb @ wv[l]
    //    e. Apply RoPE to q and k
    //    f. key_cache[l, pos, :] = k
    //    g. value_cache[l, pos, :] = v
    //    h. Compute attention: softmax(q @ K^T / sqrt(head_size)) @ V
    //    i. x += attention_output @ wo[l]
    //    j. xb = rmsnorm(x, rms_ffn_weight[l])
    //    k. hb = xb @ w1[l]         (gate)
    //       hb2 = xb @ w3[l]        (up)
    //       hb = silu(hb) * hb2     (SwiGLU activation)
    //    l. x += hb @ w2[l]          (down projection)
    // 3. x = rmsnorm(x, rms_final_weight)
    // 4. logits = x @ lm_head

    // TODO: implement forward pass (or call Fortran via bind(C))
    (void)token;
    (void)pos;

    // For testing, just write a non-zero value to logits
    m_state.logits[0] = 1.0f;
}

void Inference::generate(const std::string& prompt, int max_tokens, float temperature) {
    // 1. Encode prompt
    std::vector<int> tokens = m_tokenizer.encode(prompt);
    if (tokens.empty()) {
        std::cerr << "Error: failed to encode prompt\n";
        return;
    }

    std::cout << "Prompt: " << tokens.size() << " tokens\n";

    // 2. Prefill KV cache (forward prompt tokens, discard logits except last)
    for (size_t i = 0; i < tokens.size(); i++) {
        forward(tokens[i], static_cast<int>(i));
    }

    // 3. Generation loop
    int next = tokens.back();
    for (int pos = static_cast<int>(tokens.size()); pos < max_tokens; pos++) {
        forward(next, pos);

        // Sample next token
        if (temperature == 0.0f) {
            next = m_sampler->sample_argmax(m_state.logits);
        } else {
            next = m_sampler->sample(m_state.logits, temperature);
        }

        // Decode and print
        std::string piece = m_tokenizer.decode_one(
            pos > static_cast<int>(tokens.size()) ? tokens[pos - 1] : tokens.back(),
            next
        );
        std::cout << piece << std::flush;
        tokens.push_back(next);

        // Stop on EOS
        if (next == m_tokenizer.eos_id) break;
    }
    std::cout << "\n";
}
