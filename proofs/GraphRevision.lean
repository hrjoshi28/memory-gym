import Std

namespace GraphRevision

inductive Vertex (n : Nat) where
  | hub
  | left (i : Fin n)
  | right (j : Fin n)
  deriving DecidableEq

inductive Edge (n : Nat) where
  | leftHub (i : Fin n)
  | rightHub (j : Fin n)
  | cross (i j : Fin n)
  deriving DecidableEq

abbrev Graph (n : Nat) := Edge n → Bool
abbrev EdgeBits (n : Nat) := Fin n → Fin n → Bool

def Edge.endpoints {n : Nat} : Edge n → Vertex n × Vertex n
  | .leftHub i => (.left i, .hub)
  | .rightHub j => (.right j, .hub)
  | .cross i j => (.left i, .right j)

def Adjacent {n : Nat} (g : Graph n) (u v : Vertex n) : Prop :=
  ∃ e, g e = true ∧ (e.endpoints = (u, v) ∨ e.endpoints = (v, u))

inductive Reachable {n : Nat} (g : Graph n) : Vertex n → Vertex n → Prop where
  | refl {u} : Reachable g u u
  | step {u v w} : Adjacent g u v → Reachable g v w → Reachable g u w

def initialGraph {n : Nat} (bits : EdgeBits n) : Graph n
  | .leftHub _ | .rightHub _ => true
  | .cross i j => bits i j

def allEdges (n : Nat) : List (Edge n) :=
  List.ofFn Edge.leftHub ++ List.ofFn Edge.rightHub ++
    (List.ofFn fun i : Fin n => List.ofFn (Edge.cross i)).flatten

theorem mem_allEdges {n : Nat} (e : Edge n) : e ∈ allEdges n := by
  cases e with
  | leftHub i =>
    simp only [allEdges, List.mem_append, List.mem_ofFn]
    exact Or.inl (Or.inl ⟨i, rfl⟩)
  | rightHub j =>
    simp only [allEdges, List.mem_append, List.mem_ofFn]
    exact Or.inl (Or.inr ⟨j, rfl⟩)
  | cross i j =>
    simp only [allEdges, List.mem_append, List.mem_flatten, List.mem_ofFn]
    exact Or.inr ⟨_, ⟨i, rfl⟩, List.mem_ofFn.mpr ⟨j, rfl⟩⟩

def deleteEdge {n : Nat} (g : Graph n) (edge : Edge n) : Graph n :=
  fun e => if e = edge then false else g e

def isolateSuffix {n : Nat} (i j : Fin n) : List (Edge n) :=
  (allEdges n).filter fun e => decide (e ≠ Edge.cross i j)

theorem afterDeletes {n : Nat} (g : Graph n) (edits : List (Edge n)) (e : Edge n) :
    edits.foldl deleteEdge g e = (if e ∈ edits then false else g e) := by
  induction edits generalizing g with
  | nil => simp
  | cons a rest ih =>
    rw [List.foldl_cons, ih]
    by_cases hRest : e ∈ rest
    · simp [hRest]
    · simp [hRest, deleteEdge]

theorem isolatedEdgeBit {n : Nat} (bits : EdgeBits n) (i j : Fin n) (e : Edge n) :
    (isolateSuffix i j).foldl deleteEdge (initialGraph bits) e =
      (if e = Edge.cross i j then bits i j else false) := by
  by_cases h : e = Edge.cross i j
  · subst e
    simp [afterDeletes, isolateSuffix, initialGraph]
  · simp [afterDeletes, isolateSuffix, mem_allEdges, h]

private theorem symmetric {n : Nat} {g : Graph n} {u v : Vertex n}
    (h : Adjacent g u v) : Adjacent g v u := by
  obtain ⟨e, active, ends⟩ := h
  exact ⟨e, active, ends.symm⟩

private theorem initialToHub {n : Nat} (bits : EdgeBits n) (v : Vertex n) :
    v = .hub ∨ Adjacent (initialGraph bits) v .hub := by
  cases v with
  | hub => exact Or.inl rfl
  | left i => exact Or.inr ⟨.leftHub i, rfl, Or.inl rfl⟩
  | right j => exact Or.inr ⟨.rightHub j, rfl, Or.inl rfl⟩

theorem initiallyConnected {n : Nat} (bits : EdgeBits n) (u v : Vertex n) :
    Reachable (initialGraph bits) u v := by
  have fromHub : Reachable (initialGraph bits) .hub v := by
    rcases initialToHub bits v with rfl | adj
    · exact .refl
    · exact .step (symmetric adj) .refl
  rcases initialToHub bits u with rfl | adj
  · exact fromHub
  · exact .step adj fromHub

private theorem reachable_eq_of_inactive {n : Nat} {g : Graph n} {u v : Vertex n}
    (empty : ∀ e, g e = false) (path : Reachable g u v) : u = v := by
  cases path with
  | refl => rfl
  | step adj _ =>
    obtain ⟨e, active, _⟩ := adj
    rw [empty e] at active
    contradiction

theorem isolateRevealsBit {n : Nat} (bits : EdgeBits n) (i j : Fin n) :
    Reachable ((isolateSuffix i j).foldl deleteEdge (initialGraph bits)) (.left i) (.right j)
      ↔ bits i j = true := by
  constructor
  · intro path
    cases hb : bits i j with
    | true => rfl
    | false =>
      have same := reachable_eq_of_inactive ?_ path
      · cases same
      · intro e
        simp [isolatedEdgeBit, hb]
  · intro hb
    apply Reachable.step (v := Vertex.right j) _ .refl
    exact ⟨.cross i j, by simp [isolatedEdgeBit, hb], Or.inl rfl⟩

/-- Delete every incident edge of left i except the queried cross edge. The query slot
    in the row enumeration carries the left hub spoke. -/
def sparseIsolateSuffix {n : Nat} (i j : Fin n) : List (Edge n) :=
  List.ofFn fun k => if k = j then Edge.leftHub i else Edge.cross i k

theorem sparseSuffixLength {n : Nat} (i j : Fin n) :
    (sparseIsolateSuffix i j).length = n :=
  List.length_ofFn

private theorem sparseDeletesSpoke {n : Nat} (i j : Fin n) :
    Edge.leftHub i ∈ sparseIsolateSuffix i j :=
  List.mem_ofFn.mpr ⟨j, by simp⟩

private theorem sparseDeletesOtherCross {n : Nat} (i j k : Fin n) (other : k ≠ j) :
    Edge.cross i k ∈ sparseIsolateSuffix i j :=
  List.mem_ofFn.mpr ⟨k, by simp [other]⟩

private theorem sparseRetainsQueriedCross {n : Nat} (i j : Fin n) :
    Edge.cross i j ∉ sparseIsolateSuffix i j := by
  intro member
  obtain ⟨k, selected⟩ := List.mem_ofFn.mp member
  by_cases h : k = j <;> simp_all

private theorem sparseNoNeighbor {n : Nat} (bits : EdgeBits n) (i j : Fin n)
    (absent : bits i j = false) (v : Vertex n) :
    ¬ Adjacent ((sparseIsolateSuffix i j).foldl deleteEdge (initialGraph bits)) (.left i) v := by
  rintro ⟨e, active, ends⟩
  have incident : e.endpoints.1 = .left i ∨ e.endpoints.2 = .left i := by
    rcases ends with left | right
    · exact Or.inl (congrArg Prod.fst left)
    · exact Or.inr (congrArg Prod.snd right)
  cases e with
  | leftHub k =>
    have eq : k = i := by simpa [Edge.endpoints] using incident
    subst k
    simp [afterDeletes, sparseDeletesSpoke] at active
  | rightHub k =>
    simp [Edge.endpoints] at incident
  | cross k l =>
    have eq : k = i := by simpa [Edge.endpoints] using incident
    subst k
    by_cases h : l = j
    · subst l
      simp [afterDeletes, sparseRetainsQueriedCross, initialGraph, absent] at active
    · simp [afterDeletes, sparseDeletesOtherCross i j l h] at active

theorem sparseIsolateRevealsBit {n : Nat} (bits : EdgeBits n) (i j : Fin n) :
    Reachable ((sparseIsolateSuffix i j).foldl deleteEdge (initialGraph bits)) (.left i) (.right j)
      ↔ bits i j = true := by
  constructor
  · intro path
    cases hb : bits i j with
    | true => rfl
    | false =>
      cases path with
      | step adj _ => exact False.elim (sparseNoNeighbor bits i j hb _ adj)
  · intro hb
    apply Reachable.step (v := Vertex.right j) _ .refl
    exact ⟨.cross i j, by simp [afterDeletes, sparseRetainsQueriedCross, initialGraph, hb], Or.inl rfl⟩

/-- The writer sees a possibly arbitrary prefix encoder. The reader must be exact after any suffix. -/
def ExactRevision {n : Nat} {State : Type s}
    (encode : EdgeBits n → State) (erase : State → Edge n → State)
    (connected : State → Vertex n → Vertex n → Prop) : Prop :=
  ∀ bits (edits : List (Edge n)) u v,
    connected (edits.foldl erase (encode bits)) u v
      ↔ Reachable (edits.foldl deleteEdge (initialGraph bits)) u v

theorem injectiveOfExactRevision {n : Nat} {State : Type s}
    {encode : EdgeBits n → State} {erase : State → Edge n → State}
    {connected : State → Vertex n → Vertex n → Prop}
    (exactReads : ExactRevision encode erase connected) :
    ∀ {x y}, encode x = encode y → x = y := by
  intro x y same
  funext i j
  have xbit := (exactReads x (isolateSuffix i j) (.left i) (.right j)).trans (isolateRevealsBit x i j)
  have ybit := (exactReads y (isolateSuffix i j) (.left i) (.right j)).trans (isolateRevealsBit y i j)
  rw [same] at xbit
  have equiv := xbit.symm.trans ybit
  cases h1 : x i j <;> cases h2 : y i j <;> simp_all

private theorem le_of_injective_fin {m n : Nat} {f : Fin m → Fin n}
    (hf : Function.Injective f) : m ≤ n := by
  have nodup : (List.ofFn f).Nodup := by
    rw [List.nodup_iff_eq_of_getElem_eq]
    intro i j hi hj same
    rw [List.getElem_ofFn hi, List.getElem_ofFn hj] at same
    exact congrArg Fin.val (hf same)
  have subset : List.ofFn f ⊆ List.ofFn (fun i : Fin n => i) := by
    intro a _
    exact List.mem_ofFn.mpr ⟨a, rfl⟩
  simpa only [List.length_ofFn] using nodup.length_le_of_subset subset

private def rowMajor {n : Nat} (i j : Fin n) : Fin (n * n) :=
  ⟨i.val * n + j.val, by
    have bound := Nat.mul_le_mul_right n (Nat.succ_le_of_lt i.isLt)
    rw [Nat.succ_mul] at bound
    have h := j.isLt
    omega⟩

private theorem rowMajor_surjective {n : Nat} (k : Fin (n * n)) :
    ∃ i j : Fin n, rowMajor i j = k := by
  have hn : 0 < n := by
    cases n with
    | zero => exact Fin.elim0 k
    | succ => omega
  refine ⟨⟨k.val / n, (Nat.div_lt_iff_lt_mul hn).mpr k.isLt⟩,
    ⟨k.val % n, Nat.mod_lt _ hn⟩, ?_⟩
  apply Fin.ext
  change k.val / n * n + k.val % n = k.val
  rw [Nat.mul_comm (k.val / n), Nat.div_add_mod]

private def gridOfBits {n : Nat} (bits : BitVec (n * n)) : EdgeBits n :=
  fun i j => bits.getLsb (rowMajor i j)

private theorem gridOfBits_injective {n : Nat} :
    Function.Injective (gridOfBits (n := n)) := by
  intro x y same
  apply BitVec.eq_of_getLsbD_eq_iff.mpr
  intro k hk
  obtain ⟨i, j, hi⟩ := rowMajor_surjective ⟨k, hk⟩
  have equal := congrFun (congrFun same i) j
  change x.getLsb (rowMajor i j) = y.getLsb (rowMajor i j) at equal
  rwa [hi] at equal

private theorem width_ge_of_injective_edge_bits {n width : Nat}
    {encode : EdgeBits n → BitVec width} (exactInjective : Function.Injective encode) :
    n * n ≤ width := by
  let f : Fin (2 ^ (n * n)) → Fin (2 ^ width) :=
    fun x => (encode (gridOfBits (BitVec.ofFin x))).toFin
  have injective : Function.Injective f := by
    intro x y same
    have compressed := congrArg BitVec.ofFin same
    simp only [f, BitVec.ofFin_toFin] at compressed
    have sameBits := gridOfBits_injective (exactInjective compressed)
    simpa only [BitVec.toFin_ofFin] using congrArg BitVec.toFin sameBits
  exact (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp (le_of_injective_fin injective)

/-- With a fixed-width bit-vector state, exact post-deletion connectivity costs n² bits. -/
theorem bits_ge_of_exact_revision {n width : Nat}
    {encode : EdgeBits n → BitVec width} {erase : BitVec width → Edge n → BitVec width}
    {connected : BitVec width → Vertex n → Vertex n → Prop}
    (exactReads : ExactRevision encode erase connected) : n * n ≤ width :=
  width_ge_of_injective_edge_bits (encode := encode) (fun _ _ same =>
    injectiveOfExactRevision exactReads same)

/-- The same lower bound holds even when reads need only be exact after at most n deletions. -/
theorem bits_ge_of_exact_revision_up_to_n {n width : Nat}
    {encode : EdgeBits n → BitVec width} {erase : BitVec width → Edge n → BitVec width}
    {connected : BitVec width → Vertex n → Vertex n → Prop}
    (exactReads : ∀ bits (edits : List (Edge n)) u v, edits.length ≤ n →
      (connected (edits.foldl erase (encode bits)) u v
        ↔ Reachable (edits.foldl deleteEdge (initialGraph bits)) u v)) :
    n * n ≤ width := by
  apply width_ge_of_injective_edge_bits (encode := encode)
  intro x y same
  funext i j
  have reveals (bits : EdgeBits n) :
      connected ((sparseIsolateSuffix i j).foldl erase (encode bits)) (.left i) (.right j)
        ↔ bits i j = true :=
    (exactReads bits (sparseIsolateSuffix i j) (.left i) (.right j)
      (Nat.le_of_eq (sparseSuffixLength i j))).trans (sparseIsolateRevealsBit bits i j)
  have xbit := reveals x
  rw [same] at xbit
  have equiv := xbit.symm.trans (reveals y)
  cases h1 : x i j <;> cases h2 : y i j <;> simp_all

end GraphRevision
