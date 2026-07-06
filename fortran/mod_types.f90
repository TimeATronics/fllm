! Mirror of C++ structs from include/types.hpp.
! These use bind(C) so they can be passed directly between C++ and Fortran.
!
! Key: Fortran arrays are column-major, C++ arrays are row-major.
! When C++ passes a pointer to a [rows, cols] row-major matrix,
! Fortran sees it as a [cols, rows] column-major array (transposed).
! Either transpose weights at load time or pass the dims swapped.

module mod_types
    use iso_c_binding
    implicit none

    ! Model configuration (matches include/types.hpp ModelConfig)
    type, bind(C) :: model_config
        integer(c_int) :: dim              ! 2048
        integer(c_int) :: hidden_dim       ! 5632
        integer(c_int) :: n_layers         ! 22
        integer(c_int) :: n_heads          ! 32
        integer(c_int) :: n_kv_heads       ! 4
        integer(c_int) :: vocab_size       ! 32000
        integer(c_int) :: max_seq_len      ! 2048
        integer(c_int) :: head_size        ! dim / n_heads = 64
        real(c_float)  :: rms_norm_eps     ! 1e-5
        integer(c_int) :: bos_token_id     ! 1
        integer(c_int) :: eos_token_id     ! 2
    end type model_config

    ! Raw weight pointers (matches include/types.hpp ModelWeights).
    ! C++ passes these as type(c_ptr); use c_f_pointer to convert to Fortran arrays.
    type, bind(C) :: model_weights
        type(c_ptr) :: token_embedding_table    ! [vocab_size, dim]
        type(c_ptr) :: rms_att_weight           ! [n_layers, dim]
        type(c_ptr) :: rms_ffn_weight           ! [n_layers, dim]
        type(c_ptr) :: wq                       ! [n_layers, dim, dim]
        type(c_ptr) :: wk                       ! [n_layers, dim, dim]
        type(c_ptr) :: wv                       ! [n_layers, dim, dim]
        type(c_ptr) :: wo                       ! [n_layers, dim, dim]
        type(c_ptr) :: w1                       ! [n_layers, dim, hidden_dim]
        type(c_ptr) :: w2                       ! [n_layers, hidden_dim, dim]
        type(c_ptr) :: w3                       ! [n_layers, dim, hidden_dim]
        type(c_ptr) :: rms_final_weight         ! [dim]
        type(c_ptr) :: lm_head                  ! [vocab_size, dim]
    end type model_weights

    ! Run state (matches include/types.hpp RunState)
    type, bind(C) :: run_state
        type(c_ptr) :: x             ! [dim]
        type(c_ptr) :: xb            ! [dim]
        type(c_ptr) :: xb2           ! [dim]
        type(c_ptr) :: hb            ! [hidden_dim]
        type(c_ptr) :: hb2           ! [hidden_dim]
        type(c_ptr) :: q             ! [dim]
        type(c_ptr) :: k             ! [dim * n_kv / n_heads]
        type(c_ptr) :: v             ! [dim * n_kv / n_heads]
        type(c_ptr) :: att           ! [max_seq_len]
        type(c_ptr) :: logits        ! [vocab_size]
        type(c_ptr) :: key_cache     ! [n_layers, max_seq_len, dim * n_kv/n_heads]
        type(c_ptr) :: value_cache   ! [n_layers, max_seq_len, dim * n_kv/n_heads]
    end type run_state

end module mod_types
