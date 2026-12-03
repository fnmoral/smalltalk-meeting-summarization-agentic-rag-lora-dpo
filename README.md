# SmallTalk

**Can a 1.7B Model with LoRA Fine-Tuning (SFT + DPO) and Agentic RAG Match Larger Off-the-Shelf Models in Meeting Summarization?**

NLP 2 class project, Fanshawe College. Author: Francis Neil Moral.

## The idea in plain words

Small AI models are cheap and can run on a normal laptop, but they usually write worse summaries than bigger models. This project tests whether a small model (1.7 billion parameters) can match models two to five times its size if we give it two kinds of help:

1. **Better reading.** A one-hour meeting is too long for the model to read at once. So we give it only the parts of the meeting that relate to the question, and tools to look up more if those parts are not enough.
2. **Extra training.** We train the small model on examples of good meeting summaries, then train it again to prefer summaries that stick to what was actually said.

The task: given a meeting transcript and a question such as "What did the team decide about the budget?", write a short summary that answers it.

## How one question is answered

```mermaid
flowchart LR
    T[Meeting transcript] --> C[Cut into chunks<br>of about 200 words]
    C --> S[Search index]
    Q[Question] --> S
    S --> R[8 most related chunks]
    R --> M[Small model]
    M -->|chunks are enough| A[Summary]
    M -->|something is missing| X[Tools: search again,<br>list topics, read a topic,<br>find what a speaker said]
    X --> M
```

We compare three ways of answering:

| Mode | What the model gets | In plain words |
|---|---|---|
| `zeroshot` | The first 6,000 tokens of the transcript | Read the start of the meeting and answer |
| `rag` | The 8 most related chunks | Read only the related parts and answer |
| `agent` | The same 8 chunks, plus tools it may call up to 4 times | Read the related parts, then decide if you need to look up more |

RAG means retrieval-augmented generation: search first, then write. "Agentic" means the model itself decides if it needs another search.

## How the small model is trained

```mermaid
flowchart LR
    B[Base 1.7B model] -->|Step 1: SFT<br>learn from human summaries<br>and when to use tools| S[1.7B + SFT]
    S -->|Step 2: DPO<br>learn to prefer faithful summaries| D[1.7B + SFT + DPO]
    D --> E{Compare}
    G[3B to 8B models<br>not trained] --> E
```

- **SFT (supervised fine-tuning):** the model sees a question, the related chunks, and the summary a person wrote. It learns to write in that style. About a third of the examples are written as agent conversations, so it also learns when to use a tool (see below).
- **DPO (direct preference optimization):** the trained model writes 4 summaries for the same question, one the way it answers at test time and three with some randomness. Each one is scored on how well it sticks to the chunks, how close it is to the human summary in words and in length, and whether it repeats itself. The best and the worst become a pair, and the model learns to prefer the best one.
How one DPO pair is built:

```mermaid
flowchart LR
    Q[Training question<br>+ 8 chunks] --> M[1.7B + SFT]
    M --> C1[1 greedy summary]
    M --> C2[3 sampled summaries]
    C1 --> R[Score each:<br>faithfulness + ROUGE-L<br>x no repetition x right length]
    C2 --> R
    R --> P[Best = chosen<br>worst = rejected]
    P --> D[DPO training]
```

- **LoRA:** we do not retrain the whole model. We train a small add-on (an adapter) on top of the model loaded in 4-bit (QLoRA), which is what makes training possible on a laptop GPU.

## Models

| Role | Model | Size |
|---|---|---|
| Small, fine-tuned | Qwen3-1.7B | 1.7B |
| Bigger, same family | Qwen3-4B | 4B |
| Bigger, different family | Ministral 3 3B | 3.8B (3.4B language model + vision part, only text is used) |
| Extra reference | Qwen3-8B | 8B |

Every model is loaded in 4-bit and answers the same 150 test questions, so the comparison is fair. None of the bigger models are trained.

**Why the bigger models are not trained.** The point of the project is to show that a bigger model is not always the best choice for a task. A small, light model tailored to one task can often be the better option, so the question is how a tuned small model compares with the bigger models people would otherwise use as they are. Training the bigger models too would answer a different question (does fine-tuning help in general), and they would need more GPU memory than this project had.

## Dataset

[QMSum](https://github.com/Yale-LILY/QMSum) (Zhong et al., NAACL 2021): 232 meetings with 1,810 questions and human-written answers. The meetings are product design meetings, academic meetings and parliament committee meetings. Many questions also mark which part of the transcript holds the answer. We use those marks, called gold spans, to check if the search finds the right chunks.

## Why each method

| Part | What it does | Why it was chosen |
|---|---|---|
| RAG (bge-small + FAISS, 8 chunks of about 200 words) | Gives the model only the parts of the meeting related to the question | A meeting is often over 10,000 tokens, too long for a small model to read well and too heavy for a small GPU. Search cuts the input to about 2,000 tokens. Every model gets the same chunks, so RAG helps all of them equally |
| Agent (ReAct, 4 tools) | The model may look up more of the meeting before it answers | Search sometimes misses the evidence (the 8 chunks miss the gold span for 8% of the questions that have one, and often hold only part of it). Tools let the model fix that itself. Starting from the same chunks as RAG makes the two modes directly comparable |
| 4-bit loading (QLoRA) | Stores the model weights in 4 bits instead of 16 | Cuts memory by about 4x, so training and every comparison model fit on one consumer GPU. All models use it, so the comparison stays fair |
| LoRA (r=16, all linear layers) | Trains a small add-on instead of the whole model | Only 17.4M parameters (about 1%) are trained, so SFT took 33 minutes in under 3.4 GB, and the result is a 35 MB file. Full fine-tuning of 1.7B parameters would not fit on a small GPU |
| SFT | Learns from question, chunks and human summary | Teaches the task and the style first: short, plain summaries that use only the given text. 30% of the examples teach when to use a tool, since the base model almost never did |
| DPO | Learns to prefer the better of two of its own summaries | SFT copies human summaries but does not teach what to avoid. DPO trains directly on good vs bad pairs, here faithful vs made-up or repetitive. Unlike RLHF with PPO it needs no separate reward model and no live sampling during training, so it fits on a small GPU |
| Off-the-shelf bigger models | Qwen3-4B, Ministral 3 3B and Qwen3-8B, not trained | The question is whether a small tailored model can replace a bigger general one, so the bigger models are used the way people would use them |

## How the results are measured

| Measure | What it tells us |
|---|---|
| ROUGE-1/2/L | How many words and phrases match the human summary. The standard QMSum measure, so results can be compared with the paper |
| BERTScore | How close the meaning is to the human summary. Catches correct answers written in other words, which ROUGE misses |
| Faithfulness (HHEM) | Is the summary supported by the text the model read? Under 0.5 counts as a hallucination. ROUGE and BERTScore can be high for a summary that makes things up, so this measures the main risk of a summarizer directly. HHEM is open, small and built for this. The `zeroshot` 6,000-token input needs about 8 GB of GPU memory in HHEM, so those runs were scored separately on a 16 GB cloud GPU |
| Faithfulness (MiniCheck) | A second, independent faithfulness judge (section 8). HHEM is part of the DPO reward, so the model could have learned to please it. MiniCheck was never used in training. Under 0.5 counts as unsupported. Zero-shot is skipped |
| Hit, Recall, Precision, MRR, NDCG | Did the search find the chunks that hold the answer, and rank them high? Separates a search failure from a writing failure |
| Loop rate | Share of answers stuck repeating a phrase (under 80% distinct 4-grams). Added after SFT made the model loop with greedy decoding |
| Tool use rate, format errors | How the agent behaved: does it use tools at all, and can it follow the tool format |
| Gap closed | `(tuned small - base small) / (bigger model - base small)`. 0 means no progress, 1 means the small model caught up, above 1 means it passed the bigger model. One number that answers the project question |
| 95% paired bootstrap | Is a difference real or luck? Scores between models are often close, so every comparison with the tuned model gets an interval over the same questions |
| Time | Seconds per answer for every run, and minutes for each training step (SFT data, SFT, DPO candidates, DPO). A small model is only worth it if it is also cheaper, so cost is measured, not assumed |
| GPU memory | Peak GPU memory of every run and training step |
| Compute (FLOPs) | Estimated from the tokens each model read and wrote: 2 x parameters x tokens to answer, 6 x for SFT with LoRA, 8 x for DPO |

Two extra checks for the agent:

- **Did tools help?** The agent starts with the same chunks as `rag` mode. So on the questions where it chose to use a tool, we compare its answer with the plain `rag` answer from the same model.
- **Did it know when to use a tool?** For questions with gold spans we know if the starting chunks already held the answer. A model with good judgment should use tools more often when they did not.

## Which metrics come first, and the ones left out

**Why ROUGE-L, BERTScore, faithfulness, loop rate and cost come first.** The project question is whether a small tuned model can replace a bigger one for this task. A user only sees the summary and pays for the hardware, so the main metrics judge the written answer and its cost:

- **ROUGE-L:** is the summary close to what a person wrote? The standard QMSum measure, so results can be compared with the paper.
- **BERTScore:** same question, but it accepts other wording.
- **Faithfulness (HHEM, then MiniCheck):** does it make things up? This is the main risk of a summarizer.
- **Loop rate:** a failure this project actually ran into after SFT.
- **Cost:** the reason to pick a small model in the first place.

All of these work the same way for every model, whatever its tokenizer, and they score the text that comes out, not what happens inside the model.

**Measured but not used to rank the models: retrieval.** Hit, Recall, Precision, MRR and NDCG are the same for every model, because every model gets the same retrieved chunks. They do not separate the models. They show how much evidence the models had to work with. NDCG@k (section 8.8) gives a relevant chunk more credit the higher it is ranked:

| Test set, 130 questions with gold spans | @3 | @5 | @8 (used) | @10 |
|---|---|---|---|---|
| Hit@k | 0.738 | 0.838 | 0.915 | 0.931 |
| Recall@k | 0.304 | 0.426 | 0.566 | 0.605 |
| Precision@k | 0.410 | 0.351 | 0.307 | 0.268 |
| NDCG@k | 0.461 | 0.479 | 0.522 | 0.532 |

MRR is 0.648. QMSum only says if a chunk overlaps the answer or not, so NDCG uses yes/no relevance and mostly agrees with MRR and Recall. It would matter more with a reranker or fewer chunks, where the order inside the top 8 decides what the model sees.

**Measured but not used to rank the models: log-likelihood, perplexity and entropy.** Section 8.8 checks how likely each Qwen model finds the human summary when it reads the same rag prompt. These are 11,144 summary tokens over 150 test questions:

| Model | Log-likelihood per token | Perplexity | Entropy |
|---|---|---|---|
| Base Qwen3-1.7B | -5.53 | 252.7 | 0.65 |
| Qwen3-4B | -4.72 | 112.4 | 0.68 |
| 1.7B + SFT | -2.27 | 9.7 | 2.27 |
| 1.7B + SFT + DPO | -2.31 | 10.1 | 1.94 |

Perplexity is exp(-log-likelihood): lower means the human wording is less surprising to the model. Entropy is how spread out the model's next-token guesses are: low means confident.

What this shows:

- **SFT is where the model learned the QMSum style.** Perplexity drops about 26x, from 253 to 9.7.
- **DPO makes perplexity slightly worse (9.7 to 10.1) while the summaries get clearly better.** Rag-mode faithfulness goes from 0.654 to 0.879 and loops from 26% to 5%. DPO moves the model away from copying the human wording, towards answers the reward prefers. This is the main reason perplexity is not used to rank the models: it can go the wrong way while quality improves.
- **The base models are confident but wrong about the wording.** Their entropy is low (about 0.65) while their perplexity is high. They are sure about their own phrasing, which is not the human one.
- **The bigger model predicts the human wording better without writing better summaries.** Qwen3-4B has half the perplexity of the base 1.7B (112 vs 253), but in rag mode its ROUGE-L is about the same (0.205 vs 0.203).
- **Only the Qwen models are compared.** Perplexity is per token, and Ministral splits text into different tokens, so its numbers would not be comparable. Qwen3-8B does not fit on a small GPU.

**Why these other metrics still matter.**

- Perplexity and loss are the right tools for watching training. The SFT eval loss (perplexity about 6.9 on the 60 held-out questions, measured in the training format, so not directly comparable with the table above) kept going down, so the model was learning without overfitting.
- Entropy can show overconfidence and helps when choosing sampling settings.
- NDCG and the other retrieval metrics are what you tune when changing the retriever, the chunk size or K. They are how K = 8 was chosen: 10 chunks add little recall for more prompt tokens.
- Top-k sampling would matter if answers were sampled. Test answers use greedy decoding so every run is repeatable, and the DPO candidates use top-p 0.95, which already limits the choices.

## Design choices and why

**A 1.7B model instead of a 4B model.** The project first fine-tuned Qwen3-4B and compared it with Qwen3-8B. Two things changed the plan:

- The first runs showed the base 4B and 8B models were already very close (about 0.01 ROUGE-1 apart). With such a small gap, "gap closed" swings wildly from small changes and says little.
- Training a 4B model and running 8B models needs a 16 GB GPU, and free cloud GPUs kept disconnecting or running out of quota.

Moving one size down keeps the same question. A 1.7B model can be trained and every comparison model can run on a laptop GPU under 12 GB, and the gap to the 4B model is expected to be larger, so it is easier to see how much of it the training closes. The finished 4B and 8B runs are reused: the 4B becomes the same-family bigger model, and the 8B stays as an extra reference.

**Chunks are capped by words, not by speaker turns.** Committee meetings have very long turns. A chunk of "5 turns" could be 100 words in one meeting and 3,000 in another.

**The agent starts with chunks instead of nothing.** If the agent saw no transcript at all, it would have to call a tool every time, and we could never test if it knows when a tool is needed. Starting from the same chunks as `rag` also makes the two modes directly comparable.

**Gold evidence goes into the training prompt first.** During SFT only, we add up to 2 chunks that hold the real answer, in case the search missed them. Without this, the model would be trained to write facts that are not in its prompt, which teaches it to make things up.

The prompt has a token limit, so some chunks often have to be dropped. An earlier version put all chunks in meeting order and cut the end. That meant an answer discussed late in the meeting lost its evidence, which brought back the same problem. Now chunks are added by priority until the limit is reached: gold chunks first, then the searched chunks from most to least related. Only after that are they put back in meeting order. The chunks that get dropped are the least related ones, never the evidence.

Gold chunks are never added at test time. That would be cheating, because a real user does not have them.

**The small model is taught when to use a tool.** In the first runs the base Qwen3-4B model called a tool on only 2% of questions, while Qwen3-8B did on almost half. Smaller models are expected to use tools even less. A small model that never uses its tools gets nothing from agentic RAG, so 30% of the SFT examples are written in the agent format. They are built from the gold spans, with no model involved:

- In half of them the starting excerpts hold the evidence, and the target answer is given right away. This teaches the model not to call tools it does not need.
- In the other half the gold chunks are removed from the starting excerpts on purpose. The target is a tool call that brings them back (checked against the real tool output), followed by the answer. This teaches the model to notice when evidence is missing.

The bigger models are not trained, so this does not change the baselines. The tool checks in section 7.9 show if the trained model uses tools more when its excerpts miss the evidence, and if those answers are better.

**Small differences are tested.** Summary scores between models are often close, so every comparison with the tuned small model gets a 95% interval from a paired bootstrap over the same test questions. A difference only counts if the interval does not include 0.

**Training examples are capped at 3,072 tokens.** This holds a median of 8 chunks plus the answer, the same as at test time. Measured on the longest examples, SFT of the 1.7B model peaks at about 3.4 GB of GPU memory and DPO at about 2.8 GB, so both fit on a small GPU. DPO prompts are cut to the same limit together with the longest possible answer, so the summaries being compared are never cut off.

**Cost is measured, not only quality.** A small model is only worth it if it is also cheaper, so every answer saves its time, its GPU and its token counts, and every training step logs its time, peak GPU memory and tokens to `results/timings.csv`. FLOPs are estimated with the standard rule from Kaplan et al. (2020): a forward pass costs about 2 FLOPs per parameter per token. SFT with LoRA costs about 6, because the gradients still pass back through the frozen model and gradient checkpointing repeats the forward pass. DPO costs about 8, because the frozen reference model adds another forward pass. Loading in 4-bit saves memory but not FLOPs, since the GPU computes in 16-bit. Times are only compared on the same GPU. The Qwen3-4B runs were made on Colab before timing was added, so section 4.6 times a sample of 20 questions again on the local GPU. The 8B reference does not fit on a small GPU, so its time is not reported.

**DPO also fixes repetition loops.** Test answers use greedy decoding (always the most likely next word) so results can be repeated. After SFT, the small model sometimes got stuck repeating a phrase with greedy decoding, in about a quarter of its answers, while no base model did. The first DPO run sampled all 4 candidates with randomness, and sampled answers almost never loop, so DPO never saw the problem. Now one candidate is written greedily, and the score is multiplied by the share of distinct 4-grams, so a loop always ends up as the rejected summary. The DPO learning rate was also raised from 5e-6 to 5e-5, because the lower rate barely changed the LoRA adapter. That run fixed the loops but made answers half the human length, so the score is now also multiplied by the length ratio to the human summary, and the SFT loss on the chosen summary is added to the DPO loss (RPO), which keeps the model close to the good summaries. A repetition penalty at test time was not used, because it would change the answers of every model and the baselines would need to be rerun. See `report_notes.md` for the numbers.

**The DPO reward is custom.** DPO itself is standard (Rafailov et al., 2023), and so is building pairs from the best and worst of the model's own scored answers, but the score was made for this task:

`reward = (0.5 x faithfulness + 0.5 x ROUGE-L) x distinct 4-gram share x min(words, human words) / max(words, human words)`

- **Faithfulness and ROUGE-L** are both needed. Faithfulness alone rewards copying a sentence from the chunks, and ROUGE-L alone rewards sounding right with made-up facts.
- **The two factors** fixed the first two DPO attempts: repetition loops, then answers that kept getting shorter (DPO is known to exploit length, Park et al., 2024).
- **They multiply** so that a loop or a far-off length sinks a summary however good its other scores are.
- **Not tuned:** the weights were not tuned and the formula was not compared with other options.

**DPO uses different questions than SFT.** 300 training questions are kept aside for DPO only, so the model is not judged on summaries it already memorized.

**Faithfulness is checked against what the model read.** This is fair inside `rag` mode, where every model reads the same chunks. In `agent` mode each model may read extra text through tools, so faithfulness there is read together with ROUGE and BERTScore, which do not depend on what the model read.

## Main results

Agent mode, 150 test questions. Every difference between the tuned 1.7B and the other models in ROUGE-L, HHEM and MiniCheck is significant (95% paired bootstrap).

| Model | ROUGE-L | BERTScore | HHEM | MiniCheck |
|---|---|---|---|---|
| Tuned Qwen3-1.7B (SFT + DPO) | **0.245** | 0.242 | **0.858** | **0.738** |
| Base Qwen3-1.7B | 0.202 | 0.227 | 0.702 | 0.525 |
| Qwen3-4B | 0.211 | 0.248 | 0.726 | 0.613 |
| Qwen3-8B | 0.214 | 0.243 | 0.722 | 0.594 |
| Ministral 3 3B | 0.152 | 0.073 | 0.293 | 0.365 |

**Cost.** In rag mode the tuned 1.7B uses about 7.3 TFLOPs per answer against 17.0 for Qwen3-4B (2.3x less), takes 4.9 s against 6.4 s, and peaks at 2.7 GB of GPU memory against 3.9 GB. In agent mode it still uses about half the compute (10.2 vs 19.4 TFLOPs), but it is slower (9.3 vs 7.9 s), because it calls tools on 23% of questions against 2% for Qwen3-4B, and every tool call is another round of writing. Training took about 2.5 hours on one consumer GPU with a 3.4 GB peak. The adapter file is 35 MB (17.4M trained parameters, about 1% of the model). In 4-bit the 1.7B weights take about 1 GB, which is in the range of phone-class hardware. This was not tested on a phone.

## Extra checks (section 8)

Three checks for the obvious doubts about the main result.

```mermaid
flowchart TB
    T[Tuned 1.7B] --> M[Main test: 150 questions<br>ROUGE, BERTScore, HHEM]
    M --> C1[Second judge<br>MiniCheck]
    M --> C2[Unseen meetings<br>150 new questions]
    M --> C3[Second DPO seed<br>+ rerun in a fresh install]
    C1 --> V[Result holds,<br>smaller lead on unseen meetings]
    C2 --> V
    C3 --> V
```

**1. A second faithfulness judge.** HHEM is part of the DPO reward, so a higher HHEM score could mean the model learned to please HHEM rather than to stay faithful. MiniCheck (Flan-T5-Large, Tang et al. 2024) was never used in training and gives the same ranking. The tuned 1.7B scores 0.738 in agent mode against 0.613 for Qwen3-4B and 0.594 for Qwen3-8B. Its unsupported-answer rate is 21% against 30% and 38%. The two judges agree moderately on single answers (Spearman 0.52 over 1,800 answers), which is expected since they work differently, but they agree on the ranking of the models.

**2. Unseen meetings.** The test set was used to compare the three DPO attempts, so the final settings could fit the test set a little. To check, every model answered 150 questions from 26 meetings that no step of the project had looked at. They come from QMSum's validation split, minus the meetings used for the SFT loss check, and share no meeting with training or test.

| Agent mode | ROUGE-L test | ROUGE-L unseen | HHEM unseen | MiniCheck unseen | BERTScore unseen |
|---|---|---|---|---|---|
| Tuned 1.7B | 0.245 | **0.220** | **0.852** | **0.712** | 0.200 |
| Base 1.7B | 0.202 | 0.195 | 0.700 | 0.549 | 0.189 |
| Qwen3-4B | 0.211 | 0.206 | 0.715 | 0.617 | 0.217 |
| Ministral 3 3B | 0.152 | 0.151 | 0.311 | 0.392 | 0.039 |

The tuned model still beats every other model on ROUGE-L, HHEM and MiniCheck on the unseen meetings, and every one of those differences is significant. But its lead is smaller: the ROUGE-L gain over the base model drops from +0.043 to +0.025, while the untrained models score about the same on both sets. So part of the test-set gain came from tuning on the test set, and the unseen numbers are the fairer estimate. On BERTScore, Qwen3-4B is ahead in agent mode (0.217 vs 0.200), and the tuned model is ahead in rag mode (0.211 vs 0.204). Qwen3-8B needs a 16 GB GPU, so it was not run on the unseen meetings.

**3. Training luck.** DPO was trained a second time with a different seed (7 instead of 42), from the same SFT adapter and pairs. The second run scores almost the same (agent ROUGE-L 0.238 vs 0.245, HHEM 0.849 vs 0.858, MiniCheck 0.734 vs 0.738), none of these differences are significant, and it still beats Qwen3-4B and Qwen3-8B on ROUGE-L, HHEM and MiniCheck (all significant). The final adapter was also run again in a fresh install with newer libraries: all 150 answers were identical to the saved ones.

## Files

| File | What it does |
|---|---|
| `config.yaml` | Every setting in one place: models, hyperparameters, prompts, and where to run |
| `smalltalk.py` | All the functions the notebook calls, in the same order as the notebook: setup, data, retrieval, agent, models, running experiments, SFT, DPO, metrics, cost, analysis. It also reads `config.yaml` |
| `SmallTalk.ipynb` | The whole project in one notebook: 1 data, 2 retrieval, 3 agent tools, 4 baselines, 5 LoRA SFT, 6 DPO, 7 evaluation, 8 extra checks (second faithfulness judge, unseen meetings, second DPO run, NDCG and perplexity), 9 findings |
| `report_notes.md` | Changes made during the project and the reason for each, for the report |
| `runs/` | Every model answer, one jsonl file per run (`<model>_<stage>_<mode>`), with the context it read, its tool calls, time and token counts. `runs/old/` holds the two earlier DPO attempts, described in `report_notes.md`. Section 8 writes `runs/unseen/` (unseen meetings), `runs/seed7/` (second DPO run) and `runs/repro/` (the rerun in a fresh install) |
| `results/` | Result tables (csv), the main chart, saved faithfulness scores (`faith/`, `minicheck/`), training logs and the timing logs (`timings_checks.csv` for section 8). Section 8 also writes `retrieval_ndcg.csv` and `likelihood.csv` |
| `adapters/` | The final LoRA adapters of the 1.7B model after SFT and after DPO, and the second DPO run (`qwen3_17b_dpo_seed7`) |
| `data/` | The DPO candidates: 4 summaries per DPO question with their faithfulness and ROUGE-L scores |

## How to run

Open `SmallTalk.ipynb` and run the Setup cells, then the sections in order. The first cell installs the libraries (pinned versions listed in that cell). The Config cell downloads QMSum, and copies the saved runs, adapters and scores from this repo if they are missing (`SAVED_REPO` in `config.yaml`, `null` to redo everything). So the notebook, `smalltalk.py` and `config.yaml` are the only files needed to run it. Each section can also run on its own after Setup (sections 5 and 6 also need the first cell of section 5), which helps when a cloud session disconnects. Sections 5 and 6 tune one small model; change `MODEL_KEY` in `config.yaml` to tune another. Section 8 takes about 7 hours on a small GPU. `CHECK_PARTS` in `config.yaml`, or the `SMALLTALK_PARTS` environment variable (`seed`, `unseen_small`, `unseen_big`, `likelihood`), splits it into shorter sessions.

To change a setting, edit `config.yaml`, save it, and run the Config cell of the notebook again. The functions live in `smalltalk.py` so the notebook shows the steps and results without long helper code, and the settings live in `config.yaml` so they can be changed without touching code. Write small numbers with a dot (`2.0e-4`, not `2e-4`), otherwise YAML reads them as text.

Nothing is downloaded twice. The dataset and the base models go into one downloads folder (`QMSum/` and `models/` inside it). The notebook checks that folder first and only downloads what is missing. The fine-tuned adapters are saved in `adapters/`, and sections 5 and 6 skip training when an adapter is already there (set `RETRAIN: true` to train again). The downloads folder is `downloads/` next to the notebook on the server, and `~/smalltalk_downloads` on a local computer so the large model files stay out of a cloud-synced project folder. On Colab it is `/content/downloads` on the Colab disk, because the models are too large for a free Google Drive. That folder is emptied when the Colab session ends, so models download again in a new session. Results and fine-tuned adapters are still saved on Drive. Set `DOWNLOADS` in `config.yaml` to use another folder.

`RUN_ON` in `config.yaml` says where the notebook runs:

| `RUN_ON` | Machine | What changes |
|---|---|---|
| `'colab'` | Google Colab with a T4 GPU | Batch size 2, everything runs, including the 8B reference |
| `'server'` | Remote GPU server | Batch size 8, everything runs, including the 8B reference |
| `'local'` | Computer with a small GPU (under 12 GB) | Batch size 2, models up to 4B run (the 8B reference is skipped), training runs |
| `'auto'` | Detects one of the above | Default |

The setting only changes speed and what fits in memory. It never changes an experiment setting, so results from different machines can be combined.

On Colab, put `smalltalk.py` and `config.yaml` in `MyDrive/smalltalk/`. Results are saved there one line at a time, so after a disconnect you can run the same cell again and it continues where it stopped.

## Running it from this repo on another machine

Everything needed is in the repo except the dataset and the base models, which the notebook downloads on its own.

1. Clone the repo. On Linux or WSL (native Windows Python does not handle 4-bit loading well), make a Python 3.12 environment with Jupyter. The first notebook cell installs the other libraries.
2. Run `SmallTalk.ipynb` from the top. It skips work that is already done:
   - **Answers:** a run whose file in `runs/` already has all 150 answers is skipped.
   - **Training:** if the adapter is in `adapters/`, training is skipped.
   - **Faithfulness:** scores saved in `results/faith/` are reused.

   So on a fresh clone, the notebook rebuilds every table and the chart without generating any answers or training.
3. To redo something, remove what it produced:
   - **One run:** delete its file in `runs/`.
   - **Training:** set `RETRAIN: true` in `config.yaml`, or delete the adapter.
   - **DPO pairs:** the candidates are kept in `data/`. Changing the reward only needs sections 6.2 and 6.3, not new candidates.
4. To add a new test, for example another model, add it to `BIG_MODELS` and `PARAMS_B` in `config.yaml` and run section 4. Only the new runs are generated.

Times in `results/` were measured on one local GPU. They are only comparable with times from the same GPU, so a new machine should time its own runs.

## Status

- Baselines done for every model, SFT done
- All runs done. In agent mode the tuned 1.7B beats Qwen3-4B, Qwen3-8B and Ministral 3 3B on ROUGE-L and faithfulness (all differences significant), with BERTScore level. See `results/` and `report_notes.md`
- Extra checks done (section 8): the result holds with a second faithfulness judge, on unseen meetings (with a smaller lead) and with a second DPO seed
- Metrics left out of the main tables measured (section 8.8): NDCG@k for retrieval, and log-likelihood, perplexity and entropy of the human summaries

Search quality on the 130 test questions with gold spans: MRR 0.648, Hit@8 0.915, Recall@8 0.566.

Locally, run the notebook from WSL (Linux) in a Python 3.12 environment with Jupyter. Native Windows Python does not support `bitsandbytes` 4-bit loading well.
