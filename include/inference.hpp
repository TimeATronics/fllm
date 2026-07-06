#pragma once
#include "types.hpp"
#include "config_loader.hpp"
#include "safetensors_mapper.hpp"
#include "tokenizer.hpp"
#include "sampler.hpp"
#include <string>
#include <vector>

// Ties everything together: the main inference orchestrator.
//
// Flow:
//   1. Init: load config, map weights, load tokenizer, allocate run state.
//   2. Encode: convert user prompt to token IDs.
//   3. Prefill: run forward pass for each prompt token (updates KV cache).
//   4. Generate: loop:
//      a. Forward pass on last token -> logits
//      b. Sample logits -> next token ID
//      c. Decode token ID -> string, print
//      d. If EOS or max len, stop. Else feed token back.
//
// The forward pass calls into Fortran (mod_interface.f90) via bind(C).
// For now, you can stub it with C++ code matching the reference
// implementation to get things running, then swap in Fortran later.
//
// Reference: references/yalm/src/main.cpp for the full generation loop.
//            references/llm.f90/llama2.f90 for the transformer math.

class Inference {
public:
    Inference(const std::string& config_path,
              const std::string& weights_path,
              const std::string& tokenizer_path);
    ~Inference();

    void generate(const std::string& prompt, int max_tokens, float temperature);

    // Accessors for inspecting state
    const ModelConfig& config() const { return m_config; }

private:
    ModelConfig m_config;
    ModelWeights m_weights;
    RunState m_state;

    ConfigLoader m_config_loader;
    SafetensorsMapper m_mapper;
    Tokenizer m_tokenizer;
    Sampler* m_sampler;

    std::vector<float> m_state_memory;  // owns memory for RunState buffers

    void allocate_run_state();
    void forward(int token, int pos);
};

// Forward declaration of the Fortran entry point.
// Defined in fortran/mod_interface.f90 and linked via C-ABI.
// For now, comment this out until the Fortran module exists.
// extern "C" {
//     void forward_pass(ModelConfig* config, ModelWeights* weights,
//                       RunState* state, int* token, int* pos);
// }
