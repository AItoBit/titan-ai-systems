import Std

/- Abstract cost model. A length-n segment recomputes prefixes of lengths 1 through n. Segment boundaries cap this contribution. The binary expansion model assumes two uncached child calls. Counts are not empirical timings.
32 https://github.com/openxla/xla/issues/55350
518 https://github.com/jax-ml/jax/issues/42847
77 https://github.com/openxla/xla/issues/55295
201 https://github.com/NVIDIA/cutlass/issues/3966
477 https://github.com/iree-org/iree/issues/25109
482 https://github.com/openxla/xla/issues/53900
282 https://github.com/iree-org/iree/issues/25280
116 https://github.com/NVIDIA/nccl/issues/2694
11 https://github.com/NVIDIA/nccl/issues/2716
-/
namespace Titan.Recomputation

def work : Nat → Nat
  | 0 => 0
  | n+1 => work n + (n+1)

theorem triangular (n : Nat) : 2 * work n = n * (n+1) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [work, Nat.mul_add, ih, Nat.mul_succ (n+1) (n+1), Nat.succ_mul n (n+1)]
    omega

theorem ten_steps (segments : Nat) :
    segments * work 10 = 55 * segments := by
  rw [show work 10 = 55 by decide, Nat.mul_comm]

def calls : Nat → Nat
  | 0 => 1
  | n+1 => 2 * calls n + 1

theorem doubling (n : Nat) : calls n + 1 = 2^(n+1) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [calls, Nat.pow_succ 2 (n+1), ← ih]
    omega

theorem duplicated (n cost : Nat) (h : 1 < n) (p : 0 < cost) :
    cost < n * cost := by
  simpa using Nat.mul_lt_mul_of_pos_right h p

theorem vector_groups (n : Nat) (h : 1 < n) : (n+3)/4 < n := by omega
theorem two_copies (size : Nat) (h : 0 < size) : size < size + size := by omega
theorem grouped_launch (count : Nat) (h : 0 < count) :
    count - 1 + 1 = count := by omega

end Titan.Recomputation
