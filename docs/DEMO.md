# A three-minute demonstration

## 1. Start with a question that needs two sources

Open Sift and click the suggested stipend comparison. Point to the two file names under the passages. Open each citation to show that the amounts appear on two different fourth pages. All notices are fictional.

## 2. Show why query context matters

Start a new chat. Ask “What is the deadline for CS-417?” Then ask “What about its stipend?” Expand Retrieval details. The follow-up carries the role code from the previous question. It does not send the entire conversation as search text.

## 3. Test missing information

Ask “What is the PPO conversion rate for CS-417?” The notices do not state this. Sift should decline. Explain why a relevant passage about the internship cannot establish an unmentioned conversion rate.

## 4. Compare the methods

Open Evaluation and run the benchmark. Compare keyword, vector, fused and reranked results. Q14 and Q16 need two pages. A single relevant page can pass Hit@1 and still fail the full comparison.

## 5. Explain the trade-offs

BM25 favors exact codes. Vector search helps match similar meanings. Fusion combines rankings without adding unlike raw scores. A cross-encoder considers the question and passage together, adding compute cost. The source checker verifies that a quote exists. A human can verify whether the quote supports the answer.

The benchmark was also used to develop the app. Show its small size and the separate missing-answer tests. For a stronger study, evaluate on unseen documents, measure cold and warm latency independently, and have a second reviewer label citations.
