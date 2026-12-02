import Std

namespace MemoryPower

universe h s q a w

variable {History : Type h} {State : Type s} {Query : Type q} {Answer : Type a} {Write : Type w}

/-- The stored state distinguishes histories whenever a permitted answer differs. -/
def Separates (encode : History → State) (answer : History → Query → Answer) : Prop :=
  ∀ a b, encode a = encode b → ∀ q, answer a q = answer b q

/-- An unrestricted reader can answer every permitted query exactly from the state. -/
def Exact (encode : History → State) (answer : History → Query → Answer) : Prop :=
  ∃ read : State → Query → Answer, ∀ h q, read (encode h) q = answer h q

theorem exact_iff_separates [Nonempty History]
    (encode : History → State) (answer : History → Query → Answer) :
    Exact encode answer ↔ Separates encode answer := by
  constructor
  · rintro ⟨read, correct⟩ a b same q
    rw [← correct a q, ← correct b q, same]
  · intro separates
    classical
    let representative : State → History := fun s =>
      if witness : ∃ h, encode h = s then Classical.choose witness
      else Classical.choice ‹Nonempty History›
    refine ⟨fun s q => answer (representative s) q, ?_⟩
    intro h q
    have witness : ∃ a, encode a = encode h := ⟨h, rfl⟩
    have same : encode (representative (encode h)) = encode h := by
      simpa [representative, witness] using Classical.choose_spec witness
    exact separates _ _ same q

/-- Permitted future observations agree after every suffix of writes. -/
def FutureEquivalent (answer : List Write → Query → Answer) (a b : List Write) : Prop :=
  ∀ suffix q, answer (a ++ suffix) q = answer (b ++ suffix) q

theorem futureEquivalent_append (answer : List Write → Query → Answer)
    {a b : List Write} (same : FutureEquivalent answer a b) (writes : List Write) :
    FutureEquivalent answer (a ++ writes) (b ++ writes) := by
  intro suffix q
  simpa only [List.append_assoc] using same (writes ++ suffix) q

/-- One bit of state cannot return two arbitrary independently queryable bits exactly. -/
theorem no_one_bit_joint_reader (encode : Bool → Bool → Bool)
    (readFirst readSecond : Bool → Bool) :
    ¬ (∀ a b, readFirst (encode a b) = a ∧ readSecond (encode a b) = b) := by
  intro correct
  have distinguish (a b c d : Bool) (same : encode a b = encode c d) : a = c ∧ b = d := by
    obtain ⟨firstA, secondB⟩ := correct a b
    obtain ⟨firstC, secondD⟩ := correct c d
    rw [same, firstC] at firstA
    rw [same, secondD] at secondB
    exact ⟨firstA.symm, secondB.symm⟩
  have collision :
      encode false false = encode false true ∨
      encode false false = encode true false ∨
      encode false true = encode true false := by
    generalize encode false false = x
    generalize encode false true = y
    generalize encode true false = z
    cases x <;> cases y <;> cases z <;> decide
  rcases collision with same | same | same
  · exact Bool.noConfusion (distinguish _ _ _ _ same).2
  · exact Bool.noConfusion (distinguish _ _ _ _ same).1
  · exact Bool.noConfusion (distinguish _ _ _ _ same).1

end MemoryPower
