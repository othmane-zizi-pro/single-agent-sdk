# Failure analysis (plan.md §11) — backed by results

Every failure mode below is **demonstrated with numbers**, not asserted [SU §8.1.1]. Machine-readable evidence: `results/failure_analysis.json`. Concept grounding: reward optimized "relentlessly, literally, forever" [DRL 147]; safety **enforced, not learned** [DRL 153]; PPO trust region [SU §16]; ≥3-seed variance + honest held-out gap [SU §10.4] ([[reinforcement-learning]], [[evals]], [[guardrails]]).

| Failure mode | How it shows up | Demonstration (real numbers) | Mitigation |
|---|---|---|---|
| **Reward hacking** | `b ≫ h` → hoard for service; `h ≫ b` → starve | tuned (s,S) b/h sweep: at b/h=16 service rises to 0.981 with mean on-hand=10.1 (**hoards** safety stock to lift the proxy); at b/h=0.25 it holds only 6.1 units and accepts the lowest service 0.915 / highest stockout freq 0.19 (**starves**) | weight `b/h` to *real* costs; report the trade-off; capacity cap bounds the hoard |
| **Unsafe behavior** | order exceeds capacity / negative inventory | clamp held for **all 9 menu actions** at full stock (placed order=0); non-negativity=True; passed=True | hard clamp `order ≤ I_max−(on_hand+pipeline)`, ≥0 — **enforced, not learned** [DRL 153] |
| **Instability** | large/constant α or γ=1.0 → greedy argmax never settles | converged held-out profit=1419 vs worst constant-α=963 (**drop 457**); per-seed bands reported (≥3 seeds) | small α₀ + Robbins–Monro decay; PPO clipped surrogate / trust region [SU §16]; seeds expose variance |
| **Overfitting** | policy fit to one regime fails under a shift | Q-learning train=1449 vs held-out=1439 (**gap 10**); worst regime edge = `high_stockout` (Q−binned(s,S) profit -328) | evaluate on disjoint seeds + shifted regimes; report the gap honestly [SU §10.4] |

## Three-way decision split (also in the business memo) [[autonomy-and-risk]]
- **Policy decides:** the order quantity each period (what Q-learning / PPO learns).
- **Code decides (enforced):** capacity cap, non-negativity — boundaries the policy "may optimize within but may not discover by running into the wall" [DRL 153].
- **Human decides:** deploy / shadow / reject, and sign-off on orders above a threshold.

### Reward-hacking trade-off (full b/h sweep)

| b/h | profit | service | mean on-hand | stockout freq |
|---|---|---|---|---|
| 0.25 | 1671 | 0.915 | 6.1 | 0.190 |
| 1 | 1638 | 0.915 | 6.1 | 0.190 |
| 4 | 1557 | 0.968 | 8.6 | 0.088 |
| 8 | 1488 | 0.975 | 9.7 | 0.071 |
| 16 | 1401 | 0.981 | 10.1 | 0.057 |

