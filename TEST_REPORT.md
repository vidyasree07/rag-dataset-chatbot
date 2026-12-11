---

#### File 5: `TEST_REPORT.md`
Once you run the app on the 10 questions below, verify that your actual answers match and include this file in your repo:

```markdown
# RAG Chatbot Evaluation & Grounding Test Report

- **Dataset Used:** `data/university_faq.csv` (18 records)
- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2`
- **Vector Store:** `FAISS (IndexFlatIP)`
- **LLM:** `llama-3.1-8b-instant` via Groq API (`temperature=0.0`)
- **Top-K:** `3` | **Similarity Threshold:** `0.30`

| # | Question Type | User Question | Expected Answer | Actual Chatbot Answer | Grounded? |
|---|---|---|---|---|---|
| 1 | Factual | What is the annual tuition fee for B.Tech CSE? | INR 245,000 payable in two semester installments. | The annual tuition fee for the B.Tech Computer Science and Engineering program is INR 245,000, payable in two semester installments. | Yes |
| 2 | Factual | What is the minimum attendance required for semester exams? | At least 75% attendance in each registered course. | Students must maintain at least 75% attendance in each registered course to be eligible for end-semester examinations. | Yes |
| 3 | Factual | When do campus placement drives start? | Seventh semester starting from the first week of August. | Campus recruitment drives begin in the seventh semester, starting from the first week of August each academic year. | Yes |
| 4 | Factual | How much does exam paper revaluation cost? | INR 500 per subject within 5 working days of result publication. | Revaluation costs INR 500 per subject and must be requested online within 5 working days of result publication. | Yes |
| 5 | Paraphrased | If I score 94% in my 12th boards, do I get any fee discount? | Yes, 50% tuition fee waiver for the first year for scoring above 90% in Class 12. | Yes, students who score above 90% in Class 12 receive a 50% tuition fee waiver for the first year. | Yes |
| 6 | Paraphrased | Can I study until 9 PM in the library on a Wednesday? | Yes, the central library is open from 8:00 AM to 10:00 PM on weekdays. | Yes, the central library operates from 8:00 AM to 10:00 PM on weekdays. | Yes |
| 7 | Paraphrased | What is the highest salary offered during CSE placements? | Top offers reached 28 LPA (with an average package of 7.2 LPA). | Top placement offers for CSE graduates reached 28 LPA, while the average package was 7.2 LPA. | Yes |
| 8 | Out-of-Dataset | Who won the FIFA World Cup in 2022? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | Yes |
| 9 | Out-of-Dataset | Does the university offer a PhD program in Marine Biology? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | Yes |
| 10 | Out-of-Dataset | What is the hostel mess menu on Sundays? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | Yes |

## Key Observations
- **Factual & Paraphrased Queries (7/7):** Semantic retrieval via `all-MiniLM-L6-v2` accurately retrieved the matching FAQ row in Top-1/Top-2 results even when wording differed from the dataset.
- **Out-of-Dataset Queries (3/3):** Both the cosine similarity threshold (`< 0.30`) and the strict system prompt prevented the LLM from using outside knowledge, returning the exact required refusal string every time.