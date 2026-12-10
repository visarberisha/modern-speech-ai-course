#!/usr/bin/env python3
"""Exercise C: compare greedy CTC decoding with KenLM beam search on the same logits.

The acoustic model is facebook/wav2vec2-base-960h, a character-level CTC model
fine-tuned on LibriSpeech 960h. Each utterance is run through it once, and the
resulting framewise log probabilities are decoded twice:

	greedy  argmax per frame, merge repeats, drop blanks (no language model)
	kenlm   SpeechBrain CTCBeamSearcher with shallow fusion of the official
	        LibriSpeech pruned 3-gram (OpenSLR 11), weight --alpha, bonus --beta

Each hypothesis is scored on two axes:

	language plausibility  KenLM log10 probability of the whole sentence, and the
	                       number of out-of-vocabulary (non-)words
	acoustic faithfulness  word/character errors against the reference, and the
	                       CTC log-likelihood log P(text | audio), which sums
	                       over every alignment of the text to the frames

The script prints corpus WER/CER for both decoders, then lists the utterances
where the LM made the text more plausible but less faithful: higher KenLM score
and more word errors than greedy. Per-utterance results go to a CSV.

Setup (one time):
	pip install pygtrie https://github.com/kpu/kenlm/archive/master.zip
	curl -L https://www.openslr.org/resources/11/3-gram.pruned.1e-7.arpa.gz | gunzip > LM_PATH
"""

import argparse
import csv
import difflib
import glob
import os
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

from speechbrain.decoders.ctc import CTCBeamSearcher


LIBRISPEECH_DIR = "/home/charlie/asu/Speech_Audio_Proc_IS/data/LibriSpeech/dev-clean"
LM_PATH = "/home/charlie/asu/Speech_Audio_Proc_IS/data/librispeech_lm/3-gram.pruned.1e-7.arpa"
OUTPUT_CSV = "/home/charlie/asu/Speech_Audio_Proc_IS/modern-speech-ai-course/week06_alignment_ctc/greedy_vs_kenlm.csv"
MODEL_NAME = "facebook/wav2vec2-base-960h"
SAMPLE_RATE = 16000


def parse_args():
	parser = argparse.ArgumentParser(description="Greedy vs. KenLM beam-search CTC decoding on the same logits.")
	parser.add_argument("--librispeech_dir", default=LIBRISPEECH_DIR)
	parser.add_argument("--lm_path", default=LM_PATH)
	parser.add_argument("--output_csv", default=OUTPUT_CSV)
	parser.add_argument("--model_name", default=MODEL_NAME)
	parser.add_argument("--num_utts", type=int, default=100,
						help="Utterances sampled (seeded) from the split; 0 = all.")
	parser.add_argument("--seed", type=int, default=1234)
	parser.add_argument("--alpha", type=float, default=0.5, help="LM weight.")
	parser.add_argument("--beta", type=float, default=1.5, help="Word insertion bonus.")
	parser.add_argument("--beam_size", type=int, default=100)
	parser.add_argument("--show", type=int, default=15, help="Flagged examples to print.")
	return parser.parse_args()


def load_utterances(librispeech_dir, num_utts, seed):
	"""Return a sorted, seeded sample of (utt_id, flac_path, reference) triples.

	The search is recursive, so it works whatever folder nesting the archive
	was unpacked into.
	"""
	utterances = []
	for trans_path in sorted(glob.glob(os.path.join(librispeech_dir, "**", "*.trans.txt"), recursive=True)):
		chapter_dir = os.path.dirname(trans_path)
		with open(trans_path) as f:
			for line in f:
				utt_id, text = line.strip().split(" ", 1)
				utterances.append((utt_id, os.path.join(chapter_dir, utt_id + ".flac"), text))
	if not utterances:
		raise FileNotFoundError(f"No *.trans.txt files under {librispeech_dir}")
	if num_utts and num_utts < len(utterances):
		rng = np.random.default_rng(seed)
		keep = sorted(rng.choice(len(utterances), size=num_utts, replace=False))
		utterances = [utterances[i] for i in keep]
	return utterances


def build_vocab(processor):
	"""Return the decoder's vocabulary list, indexed by the model's output classes.

	The word delimiter "|" becomes a space so both decoders produce plain words.
	<s>, </s> and <unk> are never targets in CTC fine-tuning; mapping them to
	the empty string makes them harmless if they ever win a frame.
	"""
	vocab = processor.tokenizer.get_vocab()
	vocab_list = [""] * len(vocab)
	for token, index in vocab.items():
		vocab_list[index] = token
	delimiter = processor.tokenizer.word_delimiter_token
	for index, token in enumerate(vocab_list):
		if token == delimiter:
			vocab_list[index] = " "
		elif token in ("<s>", "</s>", "<unk>"):
			vocab_list[index] = ""
	blank_index = processor.tokenizer.pad_token_id
	return vocab_list, blank_index


def compute_log_probs(model, processor, path):
	"""Return (frames, classes) log probabilities for one utterance."""
	waveform, sample_rate = sf.read(path, dtype="float32")
	assert sample_rate == SAMPLE_RATE, f"{path}: expected 16 kHz, got {sample_rate}"
	# The processor applies the per-utterance zero-mean/unit-variance
	# normalization this checkpoint was fine-tuned with.
	inputs = processor(waveform, sampling_rate=SAMPLE_RATE, return_tensors="pt")
	with torch.no_grad():
		logits = model(inputs.input_values).logits[0]
	return logits.log_softmax(dim=-1)


def greedy_decode(log_probs, vocab_list, blank_index):
	"""Best path: argmax per frame, merge adjacent repeats, then drop blanks."""
	best_path = log_probs.argmax(dim=-1)
	merged = torch.unique_consecutive(best_path).tolist()
	text = "".join(vocab_list[i] for i in merged if i != blank_index)
	return normalize(text)


def normalize(text):
	return " ".join(text.split())


def ctc_log_likelihood(log_probs, text, char_to_index, blank_index):
	"""log P(text | audio): log-sum over every CTC alignment of text to the frames.

	Unlike the greedy path score, this counts all alignments, so it is the
	acoustic model's own judgement of how well the text matches the audio.
	"""
	targets = [char_to_index[c] for c in text.replace(" ", "|")]
	loss = F.ctc_loss(
		log_probs.unsqueeze(1),  # (T, batch=1, C)
		torch.tensor([targets], dtype=torch.long),
		input_lengths=torch.tensor([log_probs.shape[0]]),
		target_lengths=torch.tensor([len(targets)]),
		blank=blank_index,
		reduction="sum",
	)
	return -loss.item()


def edit_distance(ref, hyp):
	"""Levenshtein distance between two sequences."""
	previous = list(range(len(hyp) + 1))
	for i, r in enumerate(ref, 1):
		current = [i]
		for j, h in enumerate(hyp, 1):
			current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (r != h)))
		previous = current
	return previous[-1]


def lm_scores(lm, text):
	"""Return (KenLM log10 P(sentence) with <s> and </s>, number of OOV words)."""
	words = text.split()
	return lm.score(text, bos=True, eos=True), sum(word not in lm for word in words)


def word_diff(a, b):
	"""Show b relative to a, marking changed spans as [a-words -> b-words]."""
	a_words, b_words = a.split(), b.split()
	parts = []
	for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a_words, b=b_words).get_opcodes():
		if op == "equal":
			parts.append(" ".join(a_words[i1:i2]))
		else:
			parts.append(f"[{' '.join(a_words[i1:i2]) or '-'} -> {' '.join(b_words[j1:j2]) or '-'}]")
	return " ".join(parts)


def main():
	args = parse_args()
	utterances = load_utterances(args.librispeech_dir, args.num_utts, args.seed)
	print(f"Utterances: {len(utterances)} from {args.librispeech_dir}")

	processor = Wav2Vec2Processor.from_pretrained(args.model_name)
	model = Wav2Vec2ForCTC.from_pretrained(args.model_name).eval()
	vocab_list, blank_index = build_vocab(processor)
	char_to_index = processor.tokenizer.get_vocab()

	print(f"Loading {args.lm_path} (an ARPA file takes a minute or so)...")
	searcher = CTCBeamSearcher(
		blank_index=blank_index,
		vocab_list=vocab_list,
		space_token=" ",
		kenlm_model_path=args.lm_path,
		alpha=args.alpha,
		beta=args.beta,
		beam_size=args.beam_size,
	)
	# Reuse the searcher's KenLM model to score hypotheses, rather than loading it twice.
	lm = searcher.kenlm_model

	rows = []
	totals = {"words": 0, "chars": 0, "greedy_word_err": 0, "kenlm_word_err": 0,
			  "greedy_char_err": 0, "kenlm_char_err": 0}
	start = time.time()
	for n, (utt_id, path, reference) in enumerate(utterances, 1):
		# One forward pass: both decoders see exactly the same log probabilities.
		log_probs = compute_log_probs(model, processor, path)
		greedy = greedy_decode(log_probs, vocab_list, blank_index)
		kenlm_hyp = normalize(searcher(log_probs.unsqueeze(0))[0][0].text)

		row = {"utt_id": utt_id, "frames": log_probs.shape[0], "reference": reference}
		for name, hyp in (("greedy", greedy), ("kenlm", kenlm_hyp)):
			lm_log10, oov = lm_scores(lm, hyp)
			row[f"{name}_hyp"] = hyp
			row[f"{name}_word_err"] = edit_distance(reference.split(), hyp.split())
			row[f"{name}_char_err"] = edit_distance(reference, hyp)
			row[f"{name}_lm_log10"] = round(lm_log10, 3)
			row[f"{name}_oov"] = oov
			row[f"{name}_ctc_loglik"] = round(ctc_log_likelihood(log_probs, hyp, char_to_index, blank_index), 3)
			totals[f"{name}_word_err"] += row[f"{name}_word_err"]
			totals[f"{name}_char_err"] += row[f"{name}_char_err"]
		totals["words"] += len(reference.split())
		totals["chars"] += len(reference)
		rows.append(row)
		if n % 10 == 0 or n == len(utterances):
			print(f"  {n}/{len(utterances)} decoded ({time.time() - start:.0f} s)")

	# Corpus-level error rates.
	print(f"\nDecoder settings: beam_size={args.beam_size}, alpha={args.alpha}, beta={args.beta}")
	print(f"{'':8s}{'WER':>8s}{'CER':>8s}")
	for name in ("greedy", "kenlm"):
		wer = 100 * totals[f"{name}_word_err"] / totals["words"]
		cer = 100 * totals[f"{name}_char_err"] / totals["chars"]
		print(f"{name:8s}{wer:7.2f}%{cer:7.2f}%")

	# Per-utterance outcomes. "Plausible" = higher KenLM score; "faithful" = fewer word errors.
	changed = [r for r in rows if r["greedy_hyp"] != r["kenlm_hyp"]]
	more_plausible = [r for r in changed if r["kenlm_lm_log10"] > r["greedy_lm_log10"]]
	flagged = [r for r in more_plausible if r["kenlm_word_err"] > r["greedy_word_err"]]
	fixed = [r for r in changed if r["kenlm_word_err"] < r["greedy_word_err"]]
	print(f"\nHypothesis changed by the LM:           {len(changed)}/{len(rows)}")
	print(f"  LM fixed word errors:                 {len(fixed)}")
	print(f"  more plausible but LESS faithful:     {len(flagged)}")
	print(f"  OOV words, greedy -> kenlm:           "
		  f"{sum(r['greedy_oov'] for r in rows)} -> {sum(r['kenlm_oov'] for r in rows)}")

	# Most damaging cases first.
	flagged.sort(key=lambda r: r["kenlm_word_err"] - r["greedy_word_err"], reverse=True)
	for r in flagged[:args.show]:
		print(f"\n{r['utt_id']}  word errors {r['greedy_word_err']} -> {r['kenlm_word_err']}, "
			  f"LM log10 {r['greedy_lm_log10']:.1f} -> {r['kenlm_lm_log10']:.1f}, "
			  f"CTC loglik {r['greedy_ctc_loglik']:.1f} -> {r['kenlm_ctc_loglik']:.1f}")
		print(f"  REF    {r['reference']}")
		print(f"  greedy {word_diff(r['reference'], r['greedy_hyp'])}")
		print(f"  kenlm  {word_diff(r['reference'], r['kenlm_hyp'])}")

	with open(args.output_csv, "w", newline="") as f:
		writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
		writer.writeheader()
		writer.writerows(rows)
	print(f"\nPer-utterance results: {args.output_csv}")


if __name__ == "__main__":
	main()
