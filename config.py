"""SmallTalk settings: everything you may want to change is in this file.

Edit a value, save, then run the Config cell of the notebook again.
"""

# Where it runs

RUN_ON = 'auto'    # 'local' (GPU under 12 GB), 'colab' (T4), 'server' (remote GPU server) or 'auto' to detect
DOWNLOADS = None   # folder for the dataset and base models, None uses the profile default below

# per machine: only speed and what fits in memory change, never the experiment itself
# 'max_params_b' = biggest model (billions of parameters) this GPU runs, bigger ones are skipped
# 'downloads' paths that are not absolute start at the working folder
PROFILES = {
    # a computer with a small GPU (under 12 GB): models up to 4B, training the 1.7B model fits
    # downloads go to the home folder so large model files stay out of a cloud-synced project folder
    'local': {'batch_size': 2, 'max_params_b': 4.5, 'train': True, 'downloads': '~/smalltalk_downloads'},
    # T4 16GB. downloads go to the Colab disk, the models are too big for a free Google Drive
    'colab': {'batch_size': 2, 'max_params_b': 9.5, 'train': True, 'downloads': '/content/downloads'},
    # remote GPU server, lower the batch size if its GPU is small
    'server': {'batch_size': 8, 'max_params_b': 9.5, 'train': True, 'downloads': 'downloads'},
}

# Models (key = short name used in file names, value = Hugging Face ID)

SMALL_MODELS = {
    'qwen3_17b': 'Qwen/Qwen3-1.7B',
}   # fine-tuned
BIG_MODELS = {
    'qwen3_4b': 'Qwen/Qwen3-4B',
    'ministral3_3b': 'mistralai/Ministral-3-3B-Instruct-2512-BF16',   # the plain repo is FP8, which needs a newer GPU
    'qwen3_8b': 'Qwen/Qwen3-8B',
}   # comparison only, never trained
FAMILY = {
    'qwen3_17b': 'qwen3_4b',
}   # same-family bigger model for each small model
CROSS_FAMILY = 'ministral3_3b'   # bigger model from another family
REFERENCE = ['qwen3_8b']         # extra upper reference, needs a 16 GB GPU (its runs were made on Colab)
# billions of parameters, used to skip models a GPU can't hold and to estimate FLOPs
# (Ministral counts its language model only, its unused vision part adds 0.4B)
PARAMS_B = {'qwen3_17b': 1.7, 'qwen3_4b': 4.0, 'ministral3_3b': 3.4, 'qwen3_8b': 8.2}
LOAD_4BIT = True   # same 4-bit setting for every model keeps the comparison fair

EMBED_MODEL = 'BAAI/bge-small-en-v1.5'
BGE_QUERY_PROMPT = 'Represent this sentence for searching relevant passages: '
HHEM_MODEL = 'vectara/hallucination_evaluation_model'
NLI_MODEL = 'cross-encoder/nli-deberta-v3-base'   # used only if HHEM fails to load
QMSUM_REPO = 'https://github.com/Yale-LILY/QMSum.git'

# Experiment

SEED = 42
N_TEST = 150             # fixed test subset used by every run, None uses all 281 test questions
K = 8                    # chunks retrieved per question
CHUNK_WORDS = 200        # most spoken words in one chunk
PIECE_WORDS = 150        # a longer speaker turn is cut into pieces of this many words
CHUNK_OVERLAP = 1        # pieces shared between one chunk and the next
ZEROSHOT_TOKENS = 6000   # zeroshot mode reads this many tokens from the start of the transcript
MAX_NEW_TOKENS = 350     # longest answer a model may write
PREFILL_CHUNK = 1024     # a longer prompt is read in pieces of this many tokens to save GPU memory
TOP_P = 0.95             # only used when sampling (DPO candidates), test runs are greedy
TIME_SAMPLE = 20         # runs made on another GPU are timed again on this one with this many questions

# Agent

AGENT_MAX_STEPS = 4        # most tool calls per question
TOOL_MAX_CHARS = 3500      # a longer tool result is cut
SEARCH_TOOL_CHUNKS = 4     # new chunks returned by search_transcript
TOPIC_TOOL_CHUNKS = 3      # chunks returned by get_topic_segment
SPEAKER_TOOL_CHUNKS = 6    # chunks searched by get_speaker_turns

# Prompts

SUMMARY_SYSTEM = (
    'You summarize meetings. Answer the question using only the transcript text you are given. '
    'Write a clear summary of 3 to 6 sentences in plain English. '
    'Mention who said what when it matters. Do not add facts that are not in the transcript.')

# keep {tools} and {max_steps}, and keep the words 'Action:', 'Observation' and 'Final Answer:' (the code looks for them)
AGENT_SYSTEM = """You are a meeting assistant. You get a question and some excerpts from the meeting transcript.
If the excerpts are enough to answer the question, answer right away. If something is missing, use a tool to read more of the meeting.

Tools:
{tools}

To use a tool, reply in this exact format:
Thought: what is missing
Action: tool_name[input]

You will then get an Observation with the tool result. You can use at most {max_steps} actions.
When you have enough information, reply with:
Final Answer: a clear summary of 3 to 6 sentences that answers the question, using only facts from the excerpts and observations."""

AGENT_LAST_CALL = 'You have used all your actions. Write the Final Answer now.'

# Fine-tuning (notebook 2)

MODEL_KEY = 'qwen3_17b'  # the small model to fine-tune (run notebook 2 once per small model)
RETRAIN = False          # False reuses a saved adapter instead of training again
MAX_LEN = 3072           # most tokens in one training example (prompt + answer), the 1.7B model trains in about 3.5 GB at this length
PROMPT_RESERVE = 300     # tokens kept free for the system prompt, question and chat template
GOLD_CHUNKS = 2          # gold evidence chunks added to each SFT prompt
N_DPO = 300              # train questions kept aside for DPO only
N_VAL = 60               # validation questions used during SFT
SMOKE_STEPS = 5          # training steps in the smoke test

# agent SFT: some training questions are written in the agent format, so the model learns when to use a tool
AGENT_SFT_SHARE = 0.3        # share of SFT questions in the agent format, the rest use the plain rag format
AGENT_SFT_TOOL_SHARE = 0.5   # share of those (specific questions) where the gold chunks are hidden and a tool brings them back
AGENT_PROMPT_RESERVE = 700   # tokens kept free for the agent instructions, tool list, question and chat template
SFT_THOUGHT_ANSWER = 'The excerpts cover this question.'
SFT_THOUGHT_TOOL = 'The excerpts do not cover this question well enough, so I will read more of the meeting.'

LORA = dict(r=16, lora_alpha=32, lora_dropout=0.05, target_modules='all-linear')

SFT = dict(num_train_epochs=1, learning_rate=2e-4, lr_scheduler_type='cosine', warmup_steps=10,
           per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=8,
           gradient_checkpointing=True, logging_steps=10, save_steps=20, save_total_limit=2)   # about 120 steps, a checkpoint every 20 limits what a disconnect loses
SFT_EVAL_STEPS = 50

DPO_CANDIDATES = 4          # summaries per question
DPO_GREEDY = 1              # of those, written greedily like at test time, so greedy repetition loops get into the pairs
DPO_TEMPERATURE = 0.9       # the rest are sampled
DPO_MAX_NEW_TOKENS = 300
REWARD_FAITH_WEIGHT = 0.5   # reward = (this x faithfulness + the rest x ROUGE-L) x distinct 4-gram share x length ratio
DPO_MIN_GAP = 0.1           # best vs worst pairs with a smaller reward gap are dropped

# 5e-6 barely moved the LoRA adapter in the first run (loss 0.693 to 0.688), LoRA DPO usually needs about 10x more
# 'sft' adds the SFT loss on the chosen summary (RPO), so DPO can't drift to very short answers
DPO = dict(beta=0.1, loss_type=['sigmoid', 'sft'], loss_weights=[1.0, 1.0], num_train_epochs=1, learning_rate=5e-5, lr_scheduler_type='cosine', warmup_steps=5,
           per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=8,
           gradient_checkpointing=True, logging_steps=5, eval_steps=20, save_steps=10, save_total_limit=2)   # about 30 steps in total

# Evaluation (notebook 3)

HALLUCINATION_BELOW = 0.5                      # a faithfulness score under this counts as a hallucination
LOOP_BELOW = 0.8                               # an answer with a smaller share of distinct 4-grams counts as a repetition loop
FAITH_SKIP_MODES = ['zeroshot']                # zeroshot needs about 8 GB in HHEM, scored once on a 16 GB cloud GPU (see report_notes.md)
GAP_MODE = 'agent'                             # mode used for the gap-closed table and the main chart
FINAL_RUN = 'runs/qwen3_17b_dpo_agent.jsonl'   # run shown in the error analysis

# Extra checks (notebook 4)

MINICHECK_MODEL = 'lytang/MiniCheck-Flan-T5-Large'   # second faithfulness judge, never used in training
MINICHECK_CHUNK_WORDS = 500    # context chunk size the MiniCheck authors use for this model
MINICHECK_MAX_TOKENS = 2048    # longest chunk + sentence input, also from the authors
MINICHECK_BATCH = 4            # chunks scored at once, 8 crashed the GPU driver twice in long runs on a small GPU
MINICHECK_SKIP_MODES = ['zeroshot']   # 10 chunks per 6,000-token transcript took about 30 s per answer, and zeroshot is only a baseline
SEED_CHECK = 7                 # DPO is trained again with this seed (the first run used SEED) to see how much training luck moves the scores
