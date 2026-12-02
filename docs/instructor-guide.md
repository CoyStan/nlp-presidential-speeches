# Instructor guide

This course teaches how large language models work by building one from U.S. presidential speeches. It was written for graduate and advanced undergraduate students in public administration and public policy. Students do not need to know how to code. They need to be willing to run cells, change a word or a number, and look at what happens.

## Learning objectives

By the end, students can:

1. Explain in plain language how a language model produces text: next-token probabilities, sampling and temperature.
2. Describe what tokens, embeddings, attention and training are, and how a small model relates to ChatGPT-scale systems.
3. Explain why LLMs hallucinate, memorize training data and reproduce the biases of their training text, with evidence they produced themselves.
4. Evaluate a proposed public-sector AI use: what to ask about training data, freshness, reproducibility, privacy, bias, grounding and human oversight.

## Formats

| Format | Notebooks | Notes |
|---|---|---|
| **Full module** (7 sessions of 75 min) | 1 through 7, one per session | Recommended. Each session: 10 min framing, 45 min notebook in pairs, 20 min discussion. |
| **Short module** (3 sessions) | 1+2, 3+4, 7 | Skips embeddings and transformers. Students still see prediction, sampling, memorization and hallucination. |
| **Single workshop** (2-3 hours) | 2, 3, 7 | Start with the [web explorer](index.html) as a warm-up. |
| **Guest lecture** (60 min) | Live demo of 2, 3 and 7 | Project the explorer and notebook 7; no student setup. |

Pairs work better than individuals: one student drives, the other reads the explanations aloud and keeps notes on the "Try it" questions.

## Before class

- Run every notebook once in Colab from the link in the README to check that it works with the current Colab environment.
- For notebook 6, tell students to switch Colab to a GPU runtime (*Runtime > Change runtime type > T4 GPU*). It also works on CPU, just slower.
- The notebooks are saved with their outputs, so students can read results on GitHub even if Colab is unavailable.

## Session notes

### 1 · Corpus & tokens
- **Hook:** "Whose words will this model learn to speak?" Show the bar chart of words per president before explaining anything.
- **Key moment:** the duplicate speeches. Ask how a vendor would find duplicates in a trillion-word dataset.
- **Discussion:** What would be missing from a model trained only on this data? Who decides what goes into training data for commercial models?

### 2 · Next-word probabilities
- **Hook:** Ask the room to finish "the public ___" and "my public ___" before running the cells. Compare their guesses with the model.
- **Key moment:** the two trigram bar charts side by side. This is the single most important idea in the course: more context, better prediction.
- **Discussion:** Our model can name the speech behind every prediction. Why can't ChatGPT? Should it have to?

### 3 · Generating text
- **Hook:** Greedy decoding repeating "the united states, and the united states...".
- **Key moment:** same prompt, different outputs, then identical outputs with the same seed.
- **Discussion:** An agency uses an LLM to draft benefit-denial letters. What must it log so a denial can be reviewed on appeal?

### 4 · Why n-grams break
- **Hook:** "If more context is better, why not use 50 words?"
- **Key moment:** the 4-gram model copying 10+ words from a real speech, and naming the speech.
- **Discussion:** If a model is fine-tuned on case files, what could it reveal to the next user? How would you test for it?

### 5 · Embeddings
- **Hook:** The policy-word map. Ask students to predict which cluster "terrorism" or "constitution" falls into.
- **Key moment:** the era table: *welfare*, *energy*, *union* and *relief* change meaning between 1789-1899 and 1945-2023.
- **Discussion:** The "crime" association chart. What would a fair bias audit compare? What would you do if a procurement candidate failed one?

### 6 · Attention & a tiny GPT
- **Hook:** "Union" in "the union army", "the soviet union" and "labor union members".
- **Key moment:** the learning-curve chart. After a few minutes of training the transformer still loses to counting; after 20 minutes it beats the best n-gram model on unseen speeches. Use it to explain why scale (data and compute) is the central story of modern AI, and why compute and data are now policy topics.
- **Discussion:** Instruction tuning and preference tuning are made of human choices. Whose preferences should a government chatbot reflect?

### 7 · Hallucination & governance
- **Hook:** "When was the Constitution adopted?" The model says 1868. Ask students to guess why before revealing Grant's 1874 sentence about Arkansas.
- **Key moment:** retrieval returning confident-looking but irrelevant citations for "current unemployment rate".
- **Discussion:** Use the five discussion questions at the end of the notebook. The checklist table works well as the basis for a group assignment.

## The graded assignment (notebook 8)

Notebook 8 puts students in the role of a state policy analyst auditing *SpeechWriter*, a vendor's AI drafting tool. Questions 1-9 check themselves as students go (a wrong answer stops with a hint); question 10 is a recommendation memo you grade. See the **[grading note](assignment-grading.md)** for points, a memo rubric, and how to make a new version.

## Using the web explorer in class

- **Warm-up (5 min):** project the *Next word* tool, ask the room to guess what follows "the public", then switch to *Compare eras*.
- **Tokens (10 min):** before notebook 1's BPE section, have students paste a paragraph from their own agency's website into *How a model reads words* and compare its tokens per word with plain English.
- **Attention (10 min):** after notebook 6, pick the Eisenhower passage, switch to *Surprise*, and ask why "military-industrial" is dotted (outside the vocabulary) and which words surprised the model.

## More assignment ideas

1. **Procurement memo (individual, 2 pages).** A city agency proposes an LLM chatbot for resident questions. Using the notebook 7 checklist, write a memo to the agency head recommending approval, approval with conditions, or rejection.
2. **Model audit (pairs).** Pick a policy term. Using notebooks 2 and 5, document how presidents' use of it changed over time and what a model trained on these speeches would "believe" about it. Include at least two charts.
3. **Red-team exercise (groups).** Using notebooks 3 and 7, find three prompts that make the model state something false with high probability. For each, explain the mechanism (backoff, missing context, copied text).
4. **Reflection (individual, 1 page).** Describe something an AI tool told you that turned out to be wrong. Which mechanism from this course best explains it?

## Common student questions

**"Is ChatGPT just a bigger version of this?"** Partly. It has the same core loop (predict a probability distribution, sample, repeat) and the same transformer building blocks as notebook 6. It is roughly 100,000 times larger, trained on far more text, and then tuned with human feedback to follow instructions.

**"Does the model understand what it says?"** It learns statistical patterns of language that capture a lot of meaning (notebook 5), but it has no built-in way to check facts against the world (notebook 7). Researchers disagree about what "understanding" means for these systems; the practical point for an agency is that output must be verified.

**"Why does the 4-gram model do worse than the trigram on new speeches?"** It has more to memorize and less evidence per context. Most 4-word sequences in a new speech were never seen in training (notebook 4, section 2).

**"Can I use my own documents?"** Yes. Replace `data/presidential-speeches.json` with a JSON list of records with a `transcript` field (plus `title`, `date`, `president` and `url`), or adapt `load_speeches()` in `src/speechlm/data.py`. Avoid anything confidential: this runs on Google's servers when used in Colab.

## Troubleshooting

| Problem | Fix |
|---|---|
| Colab: "No module named speechlm" | Run the *Setup* cell first. If you restarted the runtime, run it again. |
| Colab: Setup cell fails to clone | The repository must be public for Colab to download it. While it is private, upload the repository folder to Colab or Google Drive instead. |
| Notebook 6 is slow | Switch to a GPU runtime, or set `steps = 300` in the training cell. The pretrained model in `models/` gives the same results afterwards. |
| Out of memory (rare) | Restart the runtime and run only the current notebook. Each notebook is independent. |
