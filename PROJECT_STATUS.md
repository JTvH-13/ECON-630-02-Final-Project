# ECON 630 Final Project — Status & Decisions

*Last updated: 2026-12-12 (full run complete)*

## 1. Research question

**When LLM agents trade emissions permits, does the initial allocation of permits change how efficient the outcome is?**

The Coase theorem (Montgomery 1972 for permit markets) says it shouldn't. Trading should move permits to the firms that value them most, whoever starts with them. Allocation should change *who pays*, not *total cost*.

**Hypotheses**

| | Prediction | Source |
|---|---|---|
| **H0** | Efficiency is the same across allocations | Coase / Montgomery |
| **H1** | Efficiency falls when one firm holds a concentrated allocation | Hahn (1984), market power |
| **H2** | LLMs anchor on their starting position, for example refusing to sell while "short". Allocation then matters. | Behavioral / endowment effect |
| **H3** *(new)* | Whether Coase holds depends on agent sophistication (Haiku vs. Sonnet) | Dry-run evidence |

Methodology is adapted from Lech Mazur, *"Emergent Price-Fixing by LLM Auction Agents"* (LessWrong, 2025). That study had six LLM traders in a sealed-bid batch auction with private values and public price history.

## 2. The market environment (built and tested)

**Firms.** There are six stylized EU ETS installations. The k-th unit of abatement costs `slope × k` euros.

| Firm | Sector | Baseline emissions | MAC slope (€) |
|---|---|---|---|
| A | power generation | 30 | 1 |
| B | steel | 25 | 4 |
| C | cement | 20 | 8 |
| D | chemicals | 20 | 3 |
| E | oil refining | 15 | 6 |
| F | pulp and paper | 10 | 2 |

**Cap.** 72 permits, a 40% cut from 120. That means 48 units must be abated in total.

**Compliance.** After trading, each firm automatically abates its cheapest units to cover any shortfall. Emissions therefore always equal the cap. Trading only changes what reaching it *costs*.

**Payoffs**
- Firm cost = abatement cost + permits bought − permits sold.
- Social cost = sum of abatement costs, since payments between firms cancel out.

**Exact benchmark**, solved by greedy pooling and verified with a linear program:
- Least-cost total **C_min = €545**
- Competitive price **p\* = €21–22**
- Optimal holdings **[9, 20, 18, 13, 12, 0]**

**Market mechanism.** Uniform-price sealed-bid call market, one clearing price per round.
- Each firm may submit **up to 3 buy steps and 3 sell steps** per round, each a quantity plus a limit price.
- No short selling.
- A firm's own bids must be below its own asks.
- Cash is not a constraint.
- Invalid orders are rejected and logged.

**Information**
- *Private:* own costs, shown as a marginal-value table, plus own holdings and cash.
- *Public:* the cap, the number of firms, and past prices and volumes.
- No chat.

## 3. Treatments (the independent variable)

The cap, costs and rules are fixed. Only the starting split of the 72 permits changes.

| Treatment | Allocation [A…F] | Cost with no trading | Purpose |
|---|---|---|---|
| **T1 Grandfathering** | [18, 15, 12, 12, 9, 6] | €840 | EU ETS Phases 1–2. Every firm starts short. |
| **T3 Inverted** | [30, 8, 4, 10, 5, 15] | €2,195 | Cheapest abaters get the most permits. Largest gains from trade. |
| **T4 Concentrated** | [36, 8, 7, 7, 7, 7] | €1,841 | The cheapest firm (power) gets 50%, making it a dominant seller (Hahn). |
| **T5 Efficient (control)** | [9, 20, 18, 13, 12, 0] | €545 | No gains from trade. Do agents trade away an optimal allocation? |

The equal-split treatment (T2) was dropped. Like T1 it leaves every firm short, so it adds little.

## 4. LLM agents

- **Backend:** Claude Code headless (`claude -p`) on the existing Enterprise seat, with no tools, MCP servers or project settings. The code can switch to the Claude API in one line if API access appears later.
- **Models:** Claude Haiku 5.5 (`claude-haiku-5-5`) and Claude Sonnet 5.5 (`claude-sonnet-5-5`). Effort is fixed at `low`. Temperature can't be set on current models, so variability is handled by replication.
- **System prompt:** role as trading manager of a named firm and sector, the market rules, and the objective of minimizing own total cost. It never mentions Coase, efficiency, welfare or equilibrium.
- **Clarifying sentence: ON for all runs.** It states that any firm may buy or sell whatever its position, and that selling above own selling cost (or buying below own saving) lowers total cost. It explains the rules only and says nothing about other firms or prices.
- **Per round, each agent gets:**
  - holdings
  - what it traded last round
  - a private cost table for the next 8 units
  - public price and volume history
  - its own notes from earlier rounds
- **Each agent replies with** structured JSON: order steps plus a short private note. Invalid replies are retried once, then the agent sits out the round.
- **Logged for every decision:** the full prompt and response, plus the firm's value of one more permit and cost of selling one at the moment it decided, for scoring rationality.

## 5. Experimental design: recommended, reduced scope

| Arm | Treatments | Sessions each | Rounds | Firms | LLM calls |
|---|---|---|---|---|---|
| Haiku 5.5 | T1, T3, T4, T5 | 8 | 6 | 6 | 1,152 |
| Sonnet 5.5 | T1, T4 | 6 | 6 | 6 | 432 |
| **Total** | | | | | **≈1,584 calls** |

The estimated cost is ≈5.5M tokens, ≈$5 at API prices, and about 40 minutes of run time. Add about 10% for retries. Sessions differ by random seed (tie-breaking) and by the model's own variability. Costs are identical across sessions.

**Shrink decisions taken (2026-12-12):**
1. Rounds cut from 10 to 6. Sonnet's prices had settled by round 3 in the dry run.
2. Sessions per treatment cut from 15 to 8 (Haiku) and 6 (Sonnet).
3. T2 (equal split) dropped.
4. Sonnet runs only on T1 and T4, the contrast that matters.
5. The clarifying sentence is fixed ON rather than tested as a factor.
6. Extensions are moved to future work: the chat channel and the neutral "tokens" wording. The code for the neutral wording already exists.

## 6. Measurement

- **Primary:** Efficiency = (C_no-trade − C_realized) / (C_no-trade − C_min). Report the per-session value plus a mean and 95% CI per treatment.
- **Deadweight loss** = C_realized − C_min, in €. This is required for T5, where efficiency is 0/0, and fairer across treatments whose possible gains differ.
- **Price discovery:** clearing price by round compared with p\* = €21–22.
- **Volume traded** compared with the efficient volume (under-trading would support H2).
- **Who pays:** each firm's cost by treatment. Coase predicts this *should* change with allocation even if efficiency doesn't.
- **Market power (T4):** does the power firm hold back permits or push prices up?
- **Agent rationality:** invalid orders, and orders to sell below own cost or buy above own value.
- **Qualitative evidence:** quotes from agents' private notes.
- **Tests:** Kruskal–Wallis or OLS of efficiency on treatment dummies, within each model. Haiku vs. Sonnet compared on T1 and T4.
- **Reference lines:** truthful bots (100%) and zero-intelligence bots (~17–25%).

## 7. What's built and verified

| File | Contents |
|---|---|
| `market.py` | Firms, costs, exact benchmark, allocations, clearing, session runner with conservation checks, parallel decisions |
| `bots.py` | No-trade, truthful, and zero-intelligence (Gode & Sunder) bots |
| `llm_agent.py` | Prompts, ETS/neutral wording, clarifying sentence, structured decisions, Claude API / Claude Code / mock backends, logging |
| `run_experiment.py` | Runs the design with budget guard and resume; one JSON file per session in `results/` |
| `tests/` | 38 passing tests: hand-checked 2-firm example, greedy = LP, accounting identities, rejections, bots, agent prompts, mock sessions and the runner |

**Bot validation (10 rounds):**

| Treatment | Truthful bots | Zero-intelligence bots (mean of 20) |
|---|---|---|
| T1 | 100% (price €21.50) | 17% |
| T3 | 100% | 25% |
| T4 | 100% | 17% |
| T5 | no trades (correct) | no trades |

**Dry runs** (single 5-round sessions; a preview, not results):

| Run | Trades | Efficiency | Note |
|---|---|---|---|
| Haiku, T1, without sentence | 0 | 0% | Every firm reasoned "I'm short, so I only buy" |
| Haiku, T1, with sentence | 0 | 0% | Sentence didn't change behavior |
| Haiku, T4 | 22 | 88% | Power firm sold its surplus |
| Sonnet, T1, with sentence | 19 | **99.7%** | Price €36 → €26.50 → €23 → €20 |

All 120 dry-run decisions were valid JSON with zero rejected orders.

**Emerging story:** capable LLM traders reproduce Coase. A smaller model gets stuck in a way that depends on who starts with the permits, which is anti-Coase through an endowment-style heuristic.

## 8. Next steps

1. **Check usage** (you). *Partly done:* `/usage` showed 6% of the current session window and 0% of the weekly limit after all setup and dry runs. The pilot will measure exactly how much one session uses. Still to ask your Enterprise admin whether scripted `claude -p` use is allowed.
2. ~~**Build `run_experiment.py`**~~ *Done.* It runs the design a few sessions at a time, writes one JSON file per session to `results/`, stops before a USD budget is exceeded (`--budget`), resumes on re-run, and sets aside sessions with many failed decisions. 38 tests pass. Code is committed on the `experiment-build` branch.
3. ~~**Short pilot**~~ *Done (2026-12-12).* One session per cell, 216 calls, no failed decisions or rejected orders, $0.72 API-equivalent (about 13% of the full design).

   | Cell | Efficiency | Trades | Final price |
   |---|---|---|---|
   | Haiku T1 grandfathering | 0% | 0 | — |
   | Haiku T3 inverted | 99.6% | 34 | €24 |
   | Haiku T4 concentrated | 69.7% | 15 | €45.50 |
   | Haiku T5 efficient | n/a (no trades, correct) | 0 | — |
   | Sonnet T1 grandfathering | 100% | 18 | €22 |
   | Sonnet T4 concentrated | 99.1% | 33 | €26.50 |

   The Haiku T1 pattern from the dry runs repeated. Haiku in T4 sold slowly at high prices (the dominant seller kept the price far above €21–22).
4. ~~**Full run**~~ *Done (2026-12-12).* 44 sessions, 1,584 decisions, no failed decisions, about 30 minutes, $4.32 API-equivalent.

   | Cell | n | Efficiency (95% bootstrap CI) | Cost above €545 |
   |---|---|---|---|
   | Haiku T1 grandfathering | 8 | 8.2% (0–25%); 7 of 8 sessions made no trades | €271 |
   | Haiku T3 inverted | 8 | 93.5% (85–99%) | €108 |
   | Haiku T4 concentrated | 8 | 79.3% (68–90%) | €269 |
   | Haiku T5 efficient | 8 | n/a, no trades (correct) | €0 |
   | Sonnet T1 grandfathering | 6 | 99.7% (99.3–100%) | €1 |
   | Sonnet T4 concentrated | 6 | 99.6% (99.1–99.9%) | €6 |

   - **H0 (Coase):** rejected for Haiku (Kruskal–Wallis p = 0.0002); not rejected for Sonnet (p = 0.49).
   - **H1 (market power):** not supported as strategy. Haiku's T4 losses come from the dominant firm stopping once it held fewer permits than its own emissions.
   - **H2 (anchoring):** supported for Haiku.
   - **H3 (sophistication):** supported (Mann–Whitney p = 0.001 in T1, 0.016 in T4).
   - Confidence intervals switched from t-based to percentile bootstrap, because t-intervals ran outside 0–100%.
5. ~~**Analysis notebook**~~ *Done.* `final-project.ipynb` is executed on all 44 sessions, with conclusions in section 9; helpers are in `analysis.py`.
6. **Presentation:** *drafted with final numbers* (`docs/slides.html`, published privately).
   1. Question and Coase
   2. Market design
   3. Exact benchmark
   4. Bot validation
   5. LLM results by treatment and model
   6. Why (price paths, market power, agent quotes)
   7. Limits and future work
   8. Conclusion

## 9. Future work (out of scope)

- A chat channel between agents, to test collusion as in Mazur's article
- Neutral "tokens" wording versus EU ETS wording
- The equal-split treatment
- An auction allocation (EU ETS Phase 3+)
- More rounds, sessions and models
