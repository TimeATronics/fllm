! Grouped Query Attention (GQA) module.
!
! TinyLlama-1.1B: 32 query heads, 4 key/value heads (group size = 8).
! This means each KV head is shared by 8 query heads.
!
! The attention computation per layer:
!   1. Project x to Q, K, V via matrix multiplies
!   2. Apply RoPE to Q and K
!   3. Save K, V into KV cache at current position
!   4. For each query head h:
!        - Compute attention scores: softmax(q_h @ K[:, :pos]^T / sqrt(head_size))
!        - Weighted sum of V values: output_h = sum(att_score * V[group(h), :pos])
!        - Write output_h to output buffer
!   5. Project attention output via wo

module mod_attention
    use iso_c_binding
    implicit none

    subroutine attention_forward(cfg, w, s, pos)
        use mod_types, only: model_config, model_weights, run_state
        use mod_math,  only: rms_norm, matmul, rope

        type(model_config),  intent(in)    :: cfg
        type(model_weights), intent(in)    :: w
        type(run_state),     intent(inout) :: s
        integer(c_int),      intent(in)    :: pos

        ! Locally-accessible Fortran pointers to the weight data
        ! Convert c_ptr to Fortran arrays using c_f_pointer
        !
        ! For example, for a given layer l:
        !   real(c_float), pointer :: wq_l(:,:)
        !   call c_f_pointer(w%wq, wq_l, [cfg%dim, cfg%dim])
        !   ! But to index layer l: advance pointer by l * dim * dim elements
        !   ! Better: store weights as contiguous arrays and compute offsets manually
        !
        ! TODO: implement full attention forward pass
        !
        ! Pseudocode:
        !   integer :: l, h, t, kv_head, kv_mul
        !   real(c_float), pointer :: x(:), xb(:), q(:), k(:), v(:)
        !
        !   call c_f_pointer(s%x,  x,  [cfg%dim])
        !   call c_f_pointer(s%xb, xb, [cfg%dim])
        !
        !   do l = 1, cfg%n_layers
        !       ! RMSNorm
        !       xb = rms_norm(x, rms_att_weight(:,l), cfg%rms_norm_eps)
        !
        !       ! QKV projections
        !       call matmul(wq_l, xb, q, cfg%dim, cfg%dim)
        !       call matmul(wk_l, xb, k, cfg%kv_dim, cfg%dim)
        !       call matmul(wv_l, xb, v, cfg%kv_dim, cfg%dim)
        !
        !       ! RoPE
        !       call rope(q, k, pos, cfg%head_size, cfg%kv_dim)
        !
        !       ! Cache KV
        !       key_cache(:, pos, l) = k
        !       value_cache(:, pos, l) = v
        !
        !       ! Multi-head attention (GQA)
        !       kv_mul = cfg%n_heads / cfg%n_kv_heads
        !       do h = 1, cfg%n_heads
        !           kv_head = (h - 1) / kv_mul + 1
        !           ! Compute scores: q_h @ K[:, :pos]
        !           do t = 1, pos
        !               att(t) = dot_product(q(h), key_cache(:, t, l, kv_head))
        !           end do
        !           att(1:pos) = softmax(att(1:pos))
        !           ! Weighted sum
        !           xb(h) = sum(att * value_cache(:, pos, l, kv_head))
        !       end do
        !
        !       ! Output projection + residual
        !       call matmul(wo_l, xb, ..., ...)  ! add to x
        !   end do

    end subroutine attention_forward

end module mod_attention
