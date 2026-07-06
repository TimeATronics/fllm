! The C-ABI bridge between C++ and Fortran.
!
! This is the ONLY module that C++ directly calls.
! It receives raw C pointers and converts them to Fortran arrays.
!
! Entry point:
!   void forward_pass(ModelConfig* config, ModelWeights* weights,
!                     RunState* state, int* token, int* pos)
!
! Compiled as a Fortran subroutine with bind(C, name="forward_pass").
!
! Build with either:
!   - CMake (enable_language(Fortran)) — links Fortran into the same executable
!   - Separate compilation: gfortran -shared -o libfortran.dll *.f90
!     Then C++ links against libfortran.dll.

module mod_interface
    use iso_c_binding
    implicit none

contains

    ! C++ calls this. It wraps the full forward pass.
    subroutine forward_pass(config, weights, state, token, pos) bind(C, name="forward_pass")
        use mod_types,     only: model_config, model_weights, run_state
        use mod_attention, only: attention_forward

        type(model_config),  intent(in)    :: config
        type(model_weights), intent(in)    :: weights
        type(run_state),     intent(inout) :: state
        integer(c_int),      intent(in)    :: token
        integer(c_int),      intent(in)    :: pos

        ! TODO: implement full forward pass
        !
        ! 1. Convert c_ptr members of weights/state to Fortran arrays using c_f_pointer
        !    Example:
        !      real(c_float), pointer :: x(:)
        !      call c_f_pointer(state%x, x, [config%dim])
        !
        ! 2. x = token_embedding_table[token, :]
        !
        ! 3. Call attention_forward for all layers
        !
        ! 4. Apply final RMSNorm
        !
        ! 5. Compute logits: logits = x @ lm_head

        ! Placeholder: write a known value into logits for testing
        ! block
        !     real(c_float), pointer :: logits(:)
        !     call c_f_pointer(state%logits, logits, [config%vocab_size])
        !     logits(1) = 1.0
        !     logits(2:) = 0.0
        ! end block

    end subroutine forward_pass

end module mod_interface
