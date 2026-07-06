#pragma once
#include <cstdint>
#include <vector>

// These structs are the shared contract between C++ and Fortran.
// They must be POD (plain old data) to pass across iso_c_binding.
// The Fortran mirror lives in fortran/mod_types.f90.

struct ModelConfig {
    int32_t dim;               // 2048
    int32_t hidden_dim;        // 5632
    int32_t n_layers;          // 22
    int32_t n_heads;           // 32
    int32_t n_kv_heads;        // 4
    int32_t vocab_size;        // 32000
    int32_t max_seq_len;       // 2048
    int32_t head_size;         // dim / n_heads = 64
    float rms_norm_eps;        // 1e-5
    int32_t bos_token_id;      // 1
    int32_t eos_token_id;      // 2
};

// Pointers into the memory-mapped safetensors file.
// Fields grouped by: embeddings, per-layer arrays, output.
struct ModelWeights {
    float* token_embedding_table;  // [vocab_size, dim]

    // Per-layer arrays (n_layers entries each, allocated contiguously)
    float* rms_att_weight;         // [n_layers, dim]
    float* rms_ffn_weight;         // [n_layers, dim]
    float* wq;                     // [n_layers, dim, dim]
    float* wk;                     // [n_layers, dim, dim]
    float* wv;                     // [n_layers, dim, dim]
    float* wo;                     // [n_layers, dim, dim]
    float* w1;                     // [n_layers, dim, hidden_dim]  gate
    float* w2;                     // [n_layers, hidden_dim, dim]  down
    float* w3;                     // [n_layers, dim, hidden_dim]  up

    float* rms_final_weight;       // [dim]
    float* lm_head;                // [vocab_size, dim] (usually shared with embedding)
};

// Allocated by C++, populated by Fortran during forward pass.
struct RunState {
    float* x;             // [dim]               current token activation
    float* xb;            // [dim]               buffer for attention output
    float* xb2;           // [dim]               buffer for FFN output
    float* hb;            // [hidden_dim]        buffer for FFN hidden
    float* hb2;           // [hidden_dim]        buffer for FFN hidden
    float* q;             // [dim]               query projection
    float* k;             // [dim * n_kv/n_heads] key projection (grouped)
    float* v;             // [dim * n_kv/n_heads] value projection (grouped)
    float* att;           // [max_seq_len]         attention scores for one head
    float* logits;        // [vocab_size]         output logits
    float* key_cache;     // [n_layers, max_seq_len, dim * n_kv/n_heads]
    float* value_cache;   // [n_layers, max_seq_len, dim * n_kv/n_heads]
};
