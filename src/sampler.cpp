#include "sampler.hpp"
#include <cmath>
#include <algorithm>
#include <cstring>

Sampler::Sampler(int vocab_size, unsigned seed)
    : m_vocab_size(vocab_size)
    , m_rng(seed)
    , m_probs(vocab_size)
    , m_cdf(vocab_size)
{}

int Sampler::sample_argmax(const float* logits) const {
    // Greedy: return index of the maximum logit
    int best_idx = 0;
    float best_val = logits[0];
    for (int i = 1; i < m_vocab_size; i++) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_idx = i;
        }
    }
    return best_idx;
}

int Sampler::sample(const float* logits, float temperature) {
    // Apply softmax with temperature, then sample from the distribution.
    //
    // 1. Find max logit for numerical stability.
    // 2. Compute: prob[i] = exp((logits[i] - max_logit) / temperature)
    // 3. Normalize by sum of probabilities.
    // 4. Build CDF, draw uniform random number, find index.

    if (temperature <= 0.0f) {
        return sample_argmax(logits);
    }

    // Find max logit
    float max_logit = logits[0];
    for (int i = 1; i < m_vocab_size; i++) {
        if (logits[i] > max_logit)
            max_logit = logits[i];
    }

    // Softmax (temperature-scaled)
    float sum = 0.0f;
    for (int i = 0; i < m_vocab_size; i++) {
        m_probs[i] = std::exp((logits[i] - max_logit) / temperature);
        sum += m_probs[i];
    }

    // Normalize
    float inv_sum = 1.0f / sum;
    for (int i = 0; i < m_vocab_size; i++) {
        m_probs[i] *= inv_sum;
    }

    // Build CDF
    m_cdf[0] = m_probs[0];
    for (int i = 1; i < m_vocab_size; i++) {
        m_cdf[i] = m_cdf[i - 1] + m_probs[i];
    }

    // Sample
    float r = std::uniform_real_distribution<float>(0.0f, 1.0f)(m_rng);
    for (int i = 0; i < m_vocab_size; i++) {
        if (r < m_cdf[i])
            return i;
    }

    return m_vocab_size - 1;  // fallback
}
