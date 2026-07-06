#pragma once
#include <string>
#include <vector>
#include <unordered_map>

// Converts text <-> token IDs using the SentencePiece tokenizer files.
//
// The tokenizer ships as three files:
//   tokenizer.json    - SentencePiece model in JSON format
//   tokenizer.model   - SentencePiece binary model
//   tokenizer_config.json / special_tokens_map.json
//
// What to implement:
//   1. Load tokenizer.json. It contains a "model" key with:
//      - "vocab": array of [token_string, token_id] pairs
//      - "scores": array of log-probabilities (for BPE ranking)
//      - "merges": array of "piece_a piece_b" strings for BPE
//   2. Build:
//      - decoder: std::vector<std::string> mapping id -> string
//      - encoder: std::unordered_map<std::string, int> mapping string -> id
//      Note: SentencePiece uses byte-fallback encoding. Tokens can contain
//      raw bytes encoded as <0xNN>. Handle this in encoding.
//   3. encode(): implement BPE merge logic:
//      a. Convert input string to unicode codepoints/bytes
//      b. Look up each byte as a token (SentencePiece pre-splits by bytes)
//      c. Iteratively merge the pair with the highest score from the merge table
//      d. Return vector of token IDs (prepend BOS token)
//   4. decode(): simple lookup of token IDs to strings, concatenate
//
// Reference:
//   - references/yalm/src/tokenizer.cpp for SentencePiece BPE
//   - references/llm.f90/llama2.f90 lines 658-724 for simple BPE encoding
//   - https://github.com/google/sentencepiece for algorithm details

class Tokenizer {
public:
    void load(const std::string& tokenizer_path);

    std::vector<int> encode(const std::string& text) const;
    std::string decode(const std::vector<int>& tokens) const;
    std::string decode_one(int prev_token, int token) const;

    int bos_id;
    int eos_id;
    int vocab_size;

private:
    std::vector<std::string> m_id_to_token;
    std::unordered_map<std::string, int> m_token_to_id;
    std::vector<float> m_scores;
    std::vector<std::pair<int, int>> m_merges;  // (left_id, right_id) pairs
    std::vector<int> m_merge_ranks;              // priority of each merge
    int m_max_token_length;                      // for buffer sizing

    struct BytePair {
        int left_id;
        int right_id;
    };

    std::vector<int> bpe_merge(const std::vector<int>& pieces) const;
    void encode_byte_fallback(const std::string& text, std::vector<std::string>& pieces) const;
};
