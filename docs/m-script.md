# M's script: Do AI traders obey Coase?

M presents slides 2, 4 and 6 of the 7-slide talk (about 4:00 of the 8 minutes).
The same slides are also at the end of Julia's deck (`docs/slides.html`, slides 16–18), and this script is in the speaker notes of `docs/presentation.html` (press N).

---

## Slide 2: Background (about 1:15)

"The Coase theorem says that if rights can be traded and trading is cheap, they end up with whoever values them most, no matter who starts with them.

Montgomery applied this to pollution permits: set a cap, hand out the permits however you like, and trading gets you to the least-cost way of meeting it. The starting allocation only decides who pays whom.

This isn't just theory. The EU's Emissions Trading System gave most permits away for free in its early phases, based on past emissions. That's called grandfathering. Hahn pointed out the exception: if one firm holds a lot of permits, it can use market power, and then the allocation does matter.

Trading is increasingly done by software, so we asked: does Coase still hold when the traders are AI agents? Our null, H0, is that Coase holds: same efficiency under every allocation. We test it against three ways it could fail: market power, anchoring on your starting position, and the agent simply not being capable enough."

**→ Hand to J (design).**

---

## Slide 4: Results (about 1:45)

"Here's what we found. Each bar is the share of the possible savings the market captured. 100% is the Coase outcome.

Sonnet, the larger model, gets 99.7% under grandfathering and 99.6% under the concentrated allocation. That's essentially the optimum, and there's no difference between the two: p = 0.49. So for Sonnet, Coase holds.

Haiku is a different story. Under grandfathering it captures only 8%: in 7 of 8 markets, nobody traded at all. Concentrated gets 79%, inverted 94%. The allocation clearly matters for Haiku: p = 0.0002.

On the right are prices. Sonnet's price falls to the competitive level, around €21–22, by round 4. Haiku's prices are trending down too, but they're still above it when the session ends. So it's moving in the right direction, just more slowly."

**→ Hand to J (discussion: the agents).**

*If asked:* Haiku and Sonnet differ in both treatments they share (Mann–Whitney p = 0.001 in T1, 0.016 in T4). In the T5 control, where permits already start in the efficient place, no Haiku session traded, which is correct.

---

## Slide 6: Discussion, what it means (about 1:00)

"What does this mean beyond our lab market? First, the part of Coase about who pays still shows up. Sonnet's power firm reaches the same efficient outcome in both allocations, but it ends up €21 ahead under grandfathering and €761 ahead when it starts with half the permits.

Second, Hahn's market-power worry didn't appear as strategy. The dominant firm didn't hold back to push prices up; Haiku's firm stopped selling because it thought of itself as short.

And the allocation that broke Haiku was grandfathering, the one the EU actually used. So if firms hand trading to AI agents, allocation can matter for efficiency again, unless the agents are good enough."

**→ Hand to J (limitations).**

---

### Key numbers to remember

| | |
|---|---|
| Sonnet efficiency | 99.7% (T1), 99.6% (T4); no allocation effect, p = 0.49 |
| Haiku efficiency | 8% (T1), 94% (T3), 79% (T4); allocation effect p = 0.0002 |
| Haiku T1 | 7 of 8 markets never traded |
| Competitive price | €21–22; Sonnet reaches it by round 4 |
| Who pays (Sonnet's power firm) | +€21 (T1), +€761 (T4) |
| Scale | 44 sessions, 1,584 agent decisions |
