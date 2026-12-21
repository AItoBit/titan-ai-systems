import Std

/- Unbounded symbolic divisibility, nonzero divisors for packing and tile counts, ordered sum/carry, and concrete unsigned 8/16-bit examples. The width example concerns a common multiple outside signed i32.
43 https://github.com/apache/tvm/issues/21182
123 https://github.com/llvm/llvm-project/issues/252360
207 https://github.com/iree-org/iree/issues/25316
154 https://github.com/vllm-project/vllm/issues/74215
422 https://github.com/openxla/xla/issues/54200
463 https://github.com/apache/tvm/issues/20996
-/
namespace Titan.IntegerOps

theorem symbolic (a : Int) : a ∣ a * 10 := ⟨10, rfl⟩

theorem packing (bits : Nat) (h : 0 < bits) :
    32 / bits * bits + 32 % bits = 32 ∧ 32 % bits < bits := by
  exact ⟨by rw [Nat.mul_comm]; exact Nat.div_add_mod 32 bits, Nat.mod_lt _ h⟩

theorem tiles (n d : Nat) (hd : 0 < d) :
    (n + d - 1) / d = 0 ↔ n = 0 := by
  constructor
  · intro h
    apply Classical.byContradiction
    intro hn
    have ge : d ≤ n + d - 1 := by omega
    have := Nat.div_pos ge hd
    omega
  · intro h
    exact Nat.div_eq_of_lt (by omega)

def addCarry (m x y : Nat) := ((x + y) % m, (x + y) / m)

theorem zero_addend (m x : Nat) (hx : x < m) :
    addCarry m x 0 = (x, 0) := by
  simp [addCarry, Nat.mod_eq_of_lt hx, Nat.div_eq_of_lt hx]

example : addCarry 256 7 0 ≠ (0, 7) := by decide

example : (255 : Nat) / 2 = 127 ∧ 255 % 2 = 1 ∧ 127 < (255 : Nat) := by decide
example : (65535 : Nat) / 2 = 32767 ∧ 65535 % 2 = 1 ∧ 32767 < (65535 : Nat) := by decide

theorem wide_multiple (n : Nat) (h : 2147483648 ∣ n) (pos : 0 < n) :
    2147483647 < n := by
  have := Nat.le_of_dvd pos h
  omega

end Titan.IntegerOps
