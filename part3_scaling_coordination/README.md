# Part 3: Scaling RSI, coordination and swarms (labs 10.09–10.11)

| Lab | File | Command |
|---|---|---|
| 10.09 Compare scaling approaches | this README (below) | read |
| 10.10 Leader-follower coordination | `leader_follower.py` | `python part3_scaling_coordination/leader_follower.py` |
| 10.11 Swarm evolution | `swarm.py` | `python part3_scaling_coordination/swarm.py` |

## Lab 10.09: AReaL-RSI vs SwarmRSI
Source status: SwarmRSI (arXiv:2610.20431) verified from its abstract. **AReaL-RSI (arXiv:2610.18083) could not be found online**, so its column relies only on the course summary.

| Aspect | AReaL-RSI (course description) | SwarmRSI (abstract) |
|---|---|---|
| Coordination | leader picks orientation; specialist roles | peer swarm |
| Memory | conditional: resolved findings vs unresolved problems | inherited research states (hypotheses, programs, evidence) |
| Evolution | evidence-based review between campaigns | feedback-guided mutation + complementary recombination |
| **Key advantage** | does not repeat dead ends; easy to steer toward a goal | reuses *components* from agents whose overall score is low |
| **Key limitation** | one orientation at a time, so it stalls when progress needs two coordinated changes (seen in 10.10) | needs component-level evidence; recombination collapses diversity (seen in 10.11/10.17) |
| **Choose when** | a clear objective, persistent program, need for auditability | open search space, many partial ideas worth combining |

## Lab 10.10 results (`outputs/leader_follower_run.txt`), 10 seeds, matched edit evaluations
| | held-out % |
|---|---|
| Leader + 2 researchers, shared conditional memory | 20.3 ± 6.2 |
| 2 independent researchers, best of 2 | 21.2 ± 5.2 |

**No advantage (−0.9 pts; better in 5/10 seeds).** The seed-0 log shows why: 5 of 6 campaigns found no *supported* finding. Most formats need two coordinated edits (a rule plus level aliases), and single-edit researchers can't show a gain from either half. Memory correctly stops repeats, but it can't create a two-step fix. In my first version the leader re-picked the same orientation 3 times; I then added the "evidence-based review" step from the mechanism description (halve the priority after a failed campaign).

## Lab 10.11 results (`outputs/swarm_run.txt`), 5 agents, 10 cycles, 65 evaluations each
| Variant | held-out % | final diversity |
|---|---|---|
| **Guided mutation + component recombination** | **35.8 ± 9.5** | 0.19 |
| Guided mutation + whole-program crossover | 31.4 ± 6.2 | 0.25 |
| Independent random edits | 32.7 ± 8.4 | 0.58 |
| Guided mutation only | 21.2 ± 3.9 | 0.57 |

Recombination at the *component* level is the best variant, but its margin over random edits is small relative to the SDs. Guided mutation *alone* is the worst: guidance locks each agent onto one format, where single edits often can't help. Diversity falls exactly when recombination copies winners (lab 10.17: Spearman −0.51 between diversity and best score).

## Video script, Part 3 (~8 min)
1. **0:00** The 10.09 table, including the source-status note.
2. **1:30** `leader_follower.py`: `ConditionalMemory.store/retrieve`, leader orientation with review discount, the verification role. Run it and read the campaign log.
3. **4:00** Explain the null result (two-edit dependencies).
4. **4:45** `swarm.py`: `mutate` (hypothesis vs implementation revision), `recombine_components`, budget matching. Run it and read the table and the per-cycle diversity.
5. **7:00** Takeaway: sharing *components* helped; sharing *conclusions* didn't, in this domain.
