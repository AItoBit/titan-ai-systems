import Std

/- Pure memory model. A call may mutate one address. Views share underlying addresses. Snapshot and sequential copies are compared on an overlapping shift. This does not model MLIR effects analysis.
3 https://github.com/llvm/llvm-project/issues/252685
93 https://github.com/llvm/llvm-project/issues/252376
99 https://github.com/jax-ml/jax/issues/43233
168 https://github.com/llvm/llvm-project/issues/252252
268 https://github.com/apache/tvm/issues/21121
333 https://github.com/llvm/llvm-project/issues/252013
-/
namespace Titan.Aliasing

abbrev Mem := Nat → Nat
def write (m : Mem) (a v : Nat) : Mem := fun i => if i = a then v else m i

theorem reuse (m : Mem) (readAddr dest v : Nat) :
    write m dest v readAddr = m readAddr ↔ readAddr ≠ dest ∨ v = m readAddr := by
  unfold write
  split <;> simp_all

theorem view (m : Mem) (base off v : Nat) :
    write m (base + off) v (off + base) = v := by
  simp [write, Nat.add_comm]

theorem immutable (m : Mem) (a v : Nat) (changed : v ≠ m a) :
    write m a v ≠ m := by
  intro h
  have he := congrFun h a
  exact changed (by simpa [write] using he)

def snapshot (m : Mem) := write (write m 1 (m 0)) 2 (m 1)
def sequential (m : Mem) :=
  let m' := write m 1 (m 0)
  write m' 2 (m' 1)

theorem shift (m : Mem) : snapshot m 2 = sequential m 2 ↔ m 1 = m 0 := by
  simp [snapshot, sequential, write]

end Titan.Aliasing
