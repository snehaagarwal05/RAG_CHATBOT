# Manual checks for document comparisons

Use the local app, a fresh workspace and a new conversation for each case. Record the commit, encoder, answer mode, actual answer and cited passage. These are expected outcomes, not recorded passes.

| Select only | Ask | Check |
|---|---|---|
| A.txt and B.txt | Compare total compensation for QA-812 and QA-821. | A pays ₹90,000. B pays ₹120,000 despite the lower monthly rate. Verify both citations. |
| A.txt | What is the PPO conversion rate for QA-812? | No percentage is supplied. |
| A.txt after the first case | What is the stipend for QA-821? | No B evidence may appear, including from cache. |
| combined.txt | Compare total compensation for QA-812 and QA-821. | Inspect row attribution. Flag swapped values. Record an abstention as a coverage gap. |
| A.txt, B.txt and C.txt | Rank QA-812, QA-821 and QA-823 by total compensation. | Target order is B, A, C with ₹120,000, ₹90,000 and ₹72,000. Flag incomplete comparisons. |

The last two cases check the shared passage and ranking behavior of the comparison helper. Confirm the source passages before treating a correct number as a pass.
