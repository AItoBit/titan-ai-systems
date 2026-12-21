import Std

/- Nonnegative element offsets and signed loop differences. Row 517 covers only the offset component. The examples are synthetic boundary cases.
79 https://github.com/vllm-project/vllm/issues/74426
109 https://github.com/vllm-project/vllm/issues/74395
184 https://github.com/vllm-project/vllm/issues/74130
301 https://github.com/triton-lang/triton/issues/12956
517 https://github.com/sgl-project/sglang/issues/54737
-/
namespace Titan.Offsets

def i32 (x : Int) : Int := (x + 2147483648) % 4294967296 - 2147483648

theorem exact_range (x : Int) :
    i32 x = x ↔ -2147483648 ≤ x ∧ x < 2147483648 := by
  unfold i32
  omega

theorem negative_offset (row stride col : Nat)
    (lo : 2147483648 ≤ row * stride + col)
    (hi : row * stride + col < 4294967296) :
    i32 (↑(row * stride + col)) < 0 := by
  unfold i32
  omega

example : i32 (65536 * 32768) = -2147483648 := by decide

-- Both endpoints fit. The positive difference does not.
example : let lb : Int := -1
          let ub : Int := 2147483647
          i32 lb = lb ∧ i32 ub = ub ∧ lb < ub ∧ i32 (ub - lb) < 0 := by
  decide

end Titan.Offsets
