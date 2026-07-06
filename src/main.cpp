#include "inference.hpp"
#include <iostream>

int main() {
    // Paths
    std::string config_path    = "tinyllama/config.json";
    std::string weights_path   = "tinyllama/model.safetensors";
    std::string tokenizer_path = "tinyllama/tokenizer.json";

    // Initialize inference engine
    Inference engine(config_path, weights_path, tokenizer_path);

    // Generation parameters
    std::string prompt  = "The meaning of life is";
    int max_tokens      = 100;
    float temperature   = 0.7f;

    // Run
    std::cout << "Prompt: " << prompt << "\n";
    std::cout << "Generating...\n";
    engine.generate(prompt, max_tokens, temperature);

    return 0;
}
