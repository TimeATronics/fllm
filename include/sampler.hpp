#pragma once
#include <vector>
#include <random>

// Picks the next token from the logits array produced by Fortran.
//
// Two strategies:
//   - Argmax (greedy): pick token with highest probability.
//     Use for deterministic outputs.
//   - Temperature sampling: apply softmax with temperature scaling,
//     then randomly sample from the resulting distribution.
//     Temperature > 1.0 = more random, < 1.0 = more focused.
//
// What to implement:
//   1. sample_argmax(): find index of max element in logits array.
//   2. sample(): apply softmax with temperature, then sample.
//   3. Softmax: for each logit, compute exp(logit / temp), normalize.
//      For numerical stability, subtract max(logits) first.
//   4. Sampling: build CDF from softmax probabilities, draw uniform
//      random number, find first index where CDF exceeds the draw.
//
// The logits array comes from Fortran (via RunState.logits).

class Sampler {
public:
    Sampler(int vocab_size, unsigned seed = std::random_device{}());

    int sample_argmax(const float* logits) const;
    int sample(const float* logits, float temperature);

private:
    int m_vocab_size;
    std::mt19937 m_rng;
    std::vector<float> m_probs;  // scratch buffer
    std::vector<float> m_cdf;    // scratch buffer
};
