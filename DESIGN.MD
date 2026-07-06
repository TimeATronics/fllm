LLM Inference Engine Design Document

Target Model: TinyLlama-1.1B-Chat-v1.0
Architecture Split: C++ (I/O, Orchestration, Memory) + Fortran (Compute, Kernels, Math)

1. System Overview

The engine operates on a strict Separation of Concerns. C++ acts as the "Host", parsing JSON files, memory-mapping the 2.2GB .safetensors file, and handling string tokenization. Fortran acts as the "Device", receiving raw C-pointers to execute the mathematical graph (RMSNorm, RoPE, Grouped Query Attention, SwiGLU) using OpenBLAS.

The bridge between them is the C-ABI (Application Binary Interface) via Fortran's iso_c_binding.

2. Shared Data Structures (The Contract)

To pass data across the language boundary with zero overhead, both languages must define mirroring structures. C++ will allocate these and pass them as pointers.

A. Model Configuration

Defines the dimensions of the neural network.

Fields: dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, max_seq_len.

Sourced from: config.json.

B. Model Weights (Pointers)

Holds raw memory addresses pointing directly into the memory-mapped .safetensors file.

Fields:

token_embedding_table

Arrays (size n_layers) of pointers for: wq, wk, wv, wo (Attention Projections)

Arrays (size n_layers) of pointers for: w1 (gate), w2 (down), w3 (up) (Feed-Forward)

Arrays (size n_layers) of pointers for: attn_norm, ffn_norm (RMSNorm weights)

final_norm, lm_head (Output generation)

C. Run State (Activations & KV Cache)

Dynamic memory allocated by C++ for the forward pass.

Fields:

x (current token activation vector)

logits (output probabilities)

KV Cache: key_cache and value_cache (Large contiguous buffers to store past tokens' keys and values, dimensioned [n_layers, max_seq_len, n_kv_heads, head_dim]).

3. C++ Orchestration Layer (Host)

You should create the following classes in C++ to handle the non-mathematical heavy lifting.

Class: ConfigLoader

Responsibility: Parse config.json.

Contents: Uses a JSON library to extract parameters. Note that Llama-2 standardizes head_dim = dim / n_heads.

Output: Populates the Shared Model Configuration struct.

Class: SafetensorsMapper

Responsibility: Map weights from disk to RAM without loading them.

Contents:

Opens model.safetensors.

Reads the 8-byte header size.

Parses the JSON header to build a map of tensor_name -> byte_offset.

Calls POSIX mmap() (or Windows MapViewOfFile()) on the file.

Calculates absolute memory addresses: pointer = mmap_base_address + binary_start_offset + tensor_byte_offset.

Output: Populates the Shared Model Weights struct.

Class: Tokenizer

Responsibility: Convert strings to tokens (Prompt) and tokens to strings (Output).

Contents:

Parses tokenizer.json.

Maintains a std::unordered_map<std::string, int> for encoding (matching substrings to IDs via Byte-Pair Encoding logic).

Maintains a std::vector<std::string> for decoding (Index = Token ID).

Reads special_tokens_map.json to identify <bos> (Begin) and <eos> (End) tokens.

Class: Sampler

Responsibility: Pick the next token based on Fortran's output logits.

Contents: Implements argmax (greedy decoding for exact answers) and/or temperature sampling (randomized selection based on softmax probabilities for creative text).

4. Fortran Compute Layer (Device)

Create the following Fortran modules (.f90 files). Fortran will receive the structs from C++, map the raw C-pointers to Fortran arrays, and execute the math.

Module: mod_types

Responsibility: Define the Fortran equivalents of the C++ structs using bind(C).

Module: mod_math

Responsibility: Core mathematical kernels.

Contents:

rms_norm: Normalizes the input vector and multiplies by the layer's RMSNorm weight.

matmul: A clean wrapper around OpenBLAS dgemm or sgemv (matrix-vector multiplication). Handles the Row-Major (C++) to Column-Major (Fortran) discrepancy.

swiglu: Applies the activation function: (x * W1) * sigmoid(x * W1) * (x * W3).

rope: Applies Rotary Positional Embeddings to Queries (Q) and Keys (K) to inject positional context.

Module: mod_attention

Responsibility: Execute Grouped Query Attention (GQA).

Contents:

Projects input x into Q, K, V.

Applies RoPE to Q and K.

Saves K and V into the current position in the KV Cache.

Computes Attention scores: Softmax(Q * K^T / sqrt(head_dim)) * V.

Projects output via wo.

Module: mod_interface

Responsibility: The API surface exposed to C++.

Contents:

subroutine forward_pass(config, weights, state, token_id, pos)

Marked with bind(C, name="forward_pass").

Uses c_f_pointer to convert incoming raw C pointers into multi-dimensional Fortran arrays.

Iterates through 1 to n_layers, calling mod_attention and mod_math (Feed-Forward).

Calculates final logits for the lm_head.

5. System Execution Flow (The Integration)

Here is how you will wire the main.cpp loop to execute inference:

Initialize:

C++ instantiates ConfigLoader, SafetensorsMapper, and Tokenizer.

C++ allocates memory for the RunState (Logits, KV Cache).

Encode Prompt:

User inputs a prompt. C++ Tokenizer converts this into an array of integers (e.g., [1, 314, 52, ...]).

Context Prefill (The Loop):

For each token in the prompt, C++ calls Fortran's forward_pass().

Fortran updates the KV Cache for the prompt's context. (Logits are ignored here).

Generation Loop:

C++ passes the last token of the prompt to Fortran.

Fortran computes the entire network and populates the logits array in C++ memory.

C++ Sampler reads logits and selects the next token_id.

C++ Tokenizer decodes token_id to a string and prints it to the console.

If token_id == EOS_TOKEN, break the loop.

Else, feed token_id back into step 4.

6. Development Milestones

Milestone 1: Parse config.json and successfully mmap the .safetensors file in C++. Prove it works by printing the first 5 floats of the token embedding table.

Milestone 2: Build the C-to-Fortran bridge. Pass a mock vector from C++ to Fortran, multiply it by 2 in Fortran, and print the result in C++.

Milestone 3: Implement the Fortran math kernels (RMSNorm, RoPE) and write isolated unit tests to ensure the math matches PyTorch outputs exactly.

Milestone 4: Implement the C++ Tokenizer and generation loop.

Milestone 5: Connect the full Transformer block and generate your first word!