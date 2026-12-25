# REINFORCE with a baseline vs. vanilla REINFORCE

## 1. Did the baseline help?

Yes. With the learned baseline, all three seeds reached a smoothed episode length of 500 steps by about episode 280. In the vanilla runs, seed 0 never reached 500 and seed 2 first reached it after episode 400.

The seeds also agreed more closely late in training. Around episode 400, all three baseline curves were at 500, while the vanilla curves ranged from roughly 45 to 375 steps. The improvement was not permanent. Baseline seed 2 dropped to about 230 steps near episode 485 before recovering to about 405. These three runs suggest faster learning and better late-stage agreement, with some instability remaining.

## 2. Why can a baseline reduce variance without adding bias?

REINFORCE weights each policy score by the return $G_t$. Subtracting a learned state value gives the sampled advantage $A_t=G_t-V(s_t)$ and the gradient estimate

$$
\hat g=\sum_t \nabla_\theta\log\pi_\theta(a_t\mid s_t)\,[G_t-V(s_t)].
$$

**Bias.** For a fixed state, the baseline is independent of the sampled action. We detach it in the policy loss, so its expected contribution is zero.

$$
\mathbb E_{a\sim\pi_\theta(\cdot\mid s)}[V(s)\nabla_\theta\log\pi_\theta(a\mid s)]
=V(s)\nabla_\theta\sum_a\pi_\theta(a\mid s)
=V(s)\nabla_\theta 1=0.
$$

**Variance.** A long episode can still be worse than expected from a favorable state. The advantage captures this difference. A good value estimate removes predictable variation in returns across states, which can reduce gradient variance. A poor estimate can increase it.

The proof compares the baseline with raw returns. The vanilla implementation also normalizes returns within each episode, so the plotted methods differ in update scale too.
