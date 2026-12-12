# Can a cell grow a body that works?

Can local neural rules develop functional, adaptive and regenerating organisms using only feedback about what the organism accomplishes?

**Start here.** A cell starts at 1 and adds the same weight twice. At weight 2 it ends at 5. Predict the effect of raising the weight by 0.01. Then try the [lab](backprop.py) from the repo root with `.venv/bin/python research/backprop.py`. Each prompt accepts a rough guess. Press Enter to reveal a check or q to stop. Resume with a section number, e.g. `.venv/bin/python research/backprop.py 3`.

> Your ability to produce sophisticated implementations can substantially outpace your ability to understand them.

The aim is to be able to reconstruct the important code, predict how a change will affect it, and defend a claim under questioning. Give yourself the first attempt. Then use AI to find the hole in your explanation.

## The first week, at your pace

| Try | Evidence you can move on |
| --- | --- |
| One weight used twice | Trace the loss backward by hand. Explain why two contributions reach the same weight. |
| A small reverse-mode autodiff engine | Implement scalar addition and multiplication, then walk the graph backwards. Check a reused input against PyTorch and explain why gradients accumulate. |
| A batch of cells | Write the backward pass for a shared linear layer. Explain every sum and transpose. |
| A tiny simulator | Change the step count. Compare manual gradients, PyTorch and finite differences. Explain a disagreement. |
| A birth | Trace [selection and mass](../src/mitosis_nca/model.py#L400) into [the loss](../src/mitosis_nca/model.py#L544). Predict which parent scores receive gradients. |
| A research result | Enumerate both outcomes of a stochastic birth. Compare a surrogate with the exact expected gradient and a sampled REINFORCE estimate. Explain bias and variance separately. |

**First investigation.** Can a birth receive a signal to become less likely even when removing it would make the final loss worse? Hold the starting state fixed. Force birth and no birth, replay both, then compare their loss difference to the mass gradient. Try a near and a distant daughter. Repeat with more steps. A forced choice measures consequences. A deterministic threshold has zero derivative away from a switch. Define a stochastic objective before calling anything an unbiased estimator.

## Where this leads

First grow two connected particles with a learnable actuator. Check forces and finite differences before adding contact. For locomotion, fix the mass and membership during scoring. Measure horizontal centre-of-mass displacement, the mass-weighted mean x at the end minus the same quantity at the start. A stationary parent at 0 budding a child at 2 shifts that mean to 1 without taking a step.

Later, remove the target field and its hand-coded guidance. Compare damage-trained and undamaged controls on unseen cuts. Measure displacement before and after damage separately from shape similarity. Include a no-regrowth control and inspect disconnected debris. A changed body that recovers its gait would be especially interesting.

**Finish line.** A reproducible experiment with an explicit baseline, held-out tests, uncertainty across seeds, a short visual explanation and an account of what could still explain the result. The [v5 log](../docs/exp_v5_log.md) says the ten benchmark shapes informed tuning. Reserve fresh cases for confirmatory claims.

## Read when a question comes up

- How can local rules repair damage? [Growing Neural Cellular Automata](https://distill.pub/2020/growing-ca/) shows why the training states matter.
- How do we backpropagate through simulation? [DiffTaichi](https://arxiv.org/abs/1910.00935) connects a simulation loop to its reverse pass.
- What if a decision is sampled? [Stochastic Computation Graphs](https://arxiv.org/abs/1506.05254) gives the gradient rules. [Jax-Morph, figures 1 and 4](https://arxiv.org/html/2407.06295v1) applies them to cells. The authors trained for a V-shaped region and tested random removal. Their stochastic division mechanism makes a useful comparison to our deterministic parent ranking. Shape recovery alone says little about walking.
- Later, compare [Sims's creatures](https://www.karlsims.com/evolved-virtual-creatures.html) and [evolution strategies](https://arxiv.org/abs/1703.03864). Ask which information each optimizer uses and count simulator calls.

## When to post

Post when you have one surprising observation you can show and explain. A ten-second clip with a control is enough. Implementation difficulty ages quickly. A good question and visible evidence remain interesting.

Already shareable after checking the clip against the shipped settings — show growth, a cut and recovery on one unseen mesh. Say the frozen rule still has the target map. Ask what happens when the map disappears after growth. Save that answer for the next post.
