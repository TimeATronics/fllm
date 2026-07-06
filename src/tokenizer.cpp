#include "tokenizer.hpp"
#include <nlohmann/json.hpp>
#include <fstream>
#include <iostream>

using json = nlohmann::json;

void Tokenizer::load(const std::string& tokenizer_path) {
    // Load tokenizer.json
    std::ifstream file(tokenizer_path);
    if (!file.is_open()) {
        std::cerr << "Error: cannot open " << tokenizer_path << "\n";
        return;
    }

    json j;
    file >> j;

    // The SentencePiece JSON format has a "model" key containing:
    //   "type": "BPE" (or "UNIGRAM")
    //   "vocab": [["token_str", token_id], ...]
    //   "scores": [score_for_each_token, ...]
    //   "merges": ["left right", ...]  (for BPE models)
    //
    // If the model uses "add_prefix_space" or "byte_fallback", handle accordingly.

    // TODO: implement
    //
    // 1. Extract vocab: iterate j["model"]["vocab"], build m_id_to_token and m_token_to_id.
    // 2. Extract scores from j["model"]["scores"].
    // 3. If "merges" exists (BPE), parse each "A B" pair.
    // 4. Set bos_id and eos_id from special tokens.
    // 5. Compute max_token_length for buffer sizing.

    std::cout << "Tokenizer loaded from " << tokenizer_path << "\n";
    std::cout << "TODO: implement tokenizer loading and BPE encode/decode\n";
}

std::vector<int> Tokenizer::encode(const std::string& text) const {
    // TODO: implement
    // 1. Preprocess: normalize whitespace, handle byte_fallback
    // 2. Split text into unicode bytes (SentencePiece: each byte < 0x80 is ASCII, >= 0x80 encoded as <0xNN>)
    // 3. Convert each byte/piece to its token ID
    // 4. Run BPE merge loop: find pair with highest score, merge, repeat
    // 5. Prepend BOS token
    std::cout << "TODO: implement Tokenizer::encode\n";
    return {};
}

std::string Tokenizer::decode(const std::vector<int>& tokens) const {
    // TODO: implement
    // Simple: concatenate m_id_to_token[t] for each token.
    // Handle special tokens (BOS, EOS) and byte-fallback decoding.
    std::cout << "TODO: implement Tokenizer::decode\n";
    return "";
}

std::string Tokenizer::decode_one(int prev_token, int token) const {
    // Decode a single token, handling piece-level merging with prev_token.
    // Some tokenizers (SentencePiece) have "continue prefix" tokens (▁).
    // This function handles proper spacing between decoded pieces.
    //
    // TODO: implement
    (void)prev_token;
    return decode({token});
}

std::vector<int> Tokenizer::bpe_merge(const std::vector<int>& pieces) const {
    // Core BPE merge loop:
    // Input: list of initial token IDs (unicode bytes or character pieces)
    // Output: list of token IDs after all merges
    //
    // Algorithm:
    //   while true:
    //     find pair (i, i+1) with highest merge rank
    //     if no pair found or best rank is invalid: break
    //     replace pair with merged token ID
    //
    // TODO: implement
    (void)pieces;
    return {};
}

void Tokenizer::encode_byte_fallback(const std::string& text, std::vector<std::string>& pieces) const {
    // Convert each byte of text to SentencePiece byte token representation.
    // ASCII bytes (0x00-0x7F): represented as-is.
    // Non-ASCII bytes (0x80-0xFF): represented as "<0xNN>" where NN is hex.
    //
    // TODO: implement
    (void)text;
    (void)pieces;
}
