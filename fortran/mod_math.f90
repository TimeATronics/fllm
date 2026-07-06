! Core math kernels for the Transformer forward pass.
!
! These operations are called per-layer during inference.
! The reference implementation is in references/llm.f90/llama2.f90.
!
! Row-major vs Column-major:
!   OpenBLAS expects column-major (Fortran convention).
!   If your weights are stored row-major from Python, you can either:
!     a. Transpose at load time (preferred: do it once)
!     b. Swap M and N arguments in BLAS calls (confusing, error-prone)
!
! The current reference (llm.f90) uses dot_product (O(n^2) naive) for matrix-vector
! multiplication. Replace these with BLAS calls (sgemv) for performance.

module mod_math
    use iso_c_binding
    implicit none

    ! w = weight pointer, x = input, eps = rms_norm_eps
    ! Returns the RMS normalized vector.
    !
    ! Algorithm:
    !   mean_sq = sum(x(i)**2) / size(x) + eps
    !   rms = sqrt(mean_sq)
    !   result(i) = w(i) * x(i) / rms
    !
    ! Reference: llm.f90/llama2.f90:450-456
    function rms_norm(x, w, eps) result(xr)
        real(c_float), intent(in) :: x(:), w(:)
        real(c_float), intent(in) :: eps
        real(c_float) :: xr(size(x))
        real(c_float) :: mean_sq
        ! TODO: implement
        ! Use sum(x*x) / size(x) for mean_sq, then xr = w * x / sqrt(mean_sq + eps)
        xr = 0.0
    end function rms_norm

    ! y = A @ x  (matrix-vector multiply)
    ! A is [rows, cols], x is [cols], y is [rows]
    !
    ! Calls sgemv from OpenBLAS (single-precision BLAS level 2).
    ! For row-major storage, transpose A and call with 'T' (transpose).
    subroutine matmul(A, x, y, rows, cols)
        real(c_float), intent(in)  :: A(rows, *)  ! note: Fortran sees transposed
        real(c_float), intent(in)  :: x(*)
        real(c_float), intent(out) :: y(*)
        integer(c_int), intent(in) :: rows, cols
        ! TODO: implement
        ! call sgemv('N' or 'T', rows, cols, 1.0, A, rows, x, 1, 0.0, y, 1)
        y(1:rows) = 0.0
    end subroutine matmul

    ! SwiGLU activation: result = (gate * sigmoid(gate)) * up
    ! Equivalent to SiLU(gate) * up
    ! SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x))
    !
    ! Reference: llm.f90/llama2.f90:615
    subroutine swiglu(gate, up, result, n)
        real(c_float), intent(in)  :: gate(:), up(:)
        real(c_float), intent(out) :: result(:)
        integer(c_int), intent(in) :: n
        integer :: i
        do i = 1, n
            ! TODO: result(i) = gate(i) * sigmoid(gate(i)) * up(i)
            result(i) = 0.0
        end do
    end subroutine swiglu

    ! Rotary Position Embedding (RoPE).
    ! Applies position-dependent rotation to pairs of elements in q and k.
    !
    ! Algorithm (per head, per pair):
    !   theta = pos / (10000 ** (2 * i / head_size))
    !   cos_theta = cos(theta)
    !   sin_theta = sin(theta)
    !   q[i]   = q[i]*cos_theta - q[i+1]*sin_theta
    !   q[i+1] = q[i]*sin_theta + q[i+1]*cos_theta
    !   (same for k, but only for the first kv_dim elements)
    !
    ! Reference: llm.f90/llama2.f90:543-559
    subroutine rope(q, k, pos, head_size, kv_dim)
        real(c_float), intent(inout) :: q(:)
        real(c_float), intent(inout) :: k(:)
        integer(c_int), intent(in)   :: pos
        integer(c_int), intent(in)   :: head_size
        integer(c_int), intent(in)   :: kv_dim
        integer :: i, head_dim
        real(c_float) :: freq, fval, q0, q1, k0, k1
        ! TODO: implement
        ! Loop over q in steps of 2, apply rotation.
        ! For k, only apply to first kv_dim elements.
    end subroutine rope

end module mod_math
