"""Capture one batch from a SpeechBrain CTC recipe.

From the recipe, call ``capture_one_batch(self, batch)`` at the start of the
Brain's ``fit_batch`` (not from ``compute_objectives``: this function calls
``compute_objectives`` itself, so that would recurse forever). It uses the
recipe's own forward pass and objective, but does not update model weights.

With ``stage=Stage.TRAIN`` the recipe's waveform augmentation runs, and
``concat_original: True`` doubles the batch, so the CTC output has twice as
many rows as ``waveform_shape``.
"""

import json
from pathlib import Path

import torch


def _field(batch, name):
	return batch[name] if isinstance(batch, dict) else getattr(batch, name)


def _tensor_and_lengths(value):
	"""Unpack a SpeechBrain padded value (tensor, relative_lengths)."""
	if isinstance(value, (tuple, list)):
		return value[0], value[1] if len(value) > 1 else None
	return value, None


def _item_lengths(lengths, padded_size):
	if lengths is None:
		return None
	values = torch.as_tensor(lengths).detach().cpu().flatten().tolist()
	return [round(x * padded_size) if 0 <= x <= 1 else int(x) for x in values]


def _first_tensor(value):
	if torch.is_tensor(value):
		return value
	if isinstance(value, (tuple, list)):
		for item in value:
			result = _first_tensor(item)
			if result is not None:
				return result
	if isinstance(value, dict):
		for item in value.values():
			result = _first_tensor(item)
			if result is not None:
				return result
	return None


def _encoder_module(brain):
	modules = getattr(brain, "modules", None)
	if modules is None or not hasattr(modules, "named_modules"):
		return None
	for name, module in modules.named_modules():
		if name.rsplit(".", 1)[-1].lower() in {
			"enc", "encoder", "acoustic_encoder"
		}:
			return module
	return None


def _greedy_decode(log_probs, relative_lengths, blank_id):
	if log_probs.ndim != 3:
		raise ValueError(
			"CTC predictions must have shape [batch, time, vocabulary]; "
			f"received {tuple(log_probs.shape)}"
		)
	frame_lengths = _item_lengths(relative_lengths, log_probs.size(1))
	if frame_lengths is None:
		frame_lengths = [log_probs.size(1)] * log_probs.size(0)
	paths = log_probs.argmax(dim=-1).detach().cpu()
	hypotheses = []
	for path, length in zip(paths, frame_lengths):
		collapsed, previous = [], None
		for token in path[:length].tolist():
			if token != previous and token != blank_id:
				collapsed.append(token)
			previous = token
		hypotheses.append(collapsed)
	return hypotheses


def _decode_text(brain, hypotheses):
	tokenizer = getattr(brain, "tokenizer", None)
	if tokenizer is None:
		tokenizer = getattr(getattr(brain, "hparams", None), "tokenizer", None)
	if tokenizer is None:
		return None
	# SpeechBrain's SentencePiece wrapper keeps the processor in ``.sp``.
	tokenizer = getattr(tokenizer, "sp", tokenizer)
	if hasattr(tokenizer, "decode_ids"):
		return [tokenizer.decode_ids(ids) for ids in hypotheses]
	if hasattr(tokenizer, "decode_batch"):
		return tokenizer.decode_batch(hypotheses)
	return None


def capture_one_batch(
	brain, batch, output_path="ctc_batch_capture.json", blank_id=0, stage=None
):
	"""Run and save a one-batch trace; batch needs ``sig`` and ``tokens`` fields.

	``blank_id`` must match the recipe's CTC vocabulary. The returned report
	records waveform sample counts, encoder and CTC shapes, target token
	counts, loss, and greedy-decoded hypotheses.
	"""
	if stage is None:
		try:
			from speechbrain import Stage

			stage = Stage.TRAIN
		except ImportError:
			stage = "train"

	if hasattr(batch, "to") and getattr(brain, "device", None) is not None:
		batch = batch.to(brain.device)

	waveforms, waveform_lengths = _tensor_and_lengths(_field(batch, "sig"))
	targets, target_lengths = _tensor_and_lengths(_field(batch, "tokens"))

	encoder_shape = {}
	encoder = _encoder_module(brain)
	hook = None
	if encoder is not None:
		def save_encoder_shape(_module, _inputs, output):
			tensor = _first_tensor(output)
			if tensor is not None:
				encoder_shape["shape"] = list(tensor.shape)

		hook = encoder.register_forward_hook(save_encoder_shape)

	try:
		with torch.no_grad():
			predictions = brain.compute_forward(batch, stage)
			loss = brain.compute_objectives(predictions, batch, stage)
	finally:
		if hook is not None:
			hook.remove()

	# SpeechBrain CTC recipes commonly return (log_probs, relative_frame_lengths).
	# Keep those encoder-frame lengths separate from waveform-relative lengths.
	if isinstance(predictions, (tuple, list)):
		log_probs = predictions[0]
		frame_lengths = predictions[1] if len(predictions) > 1 else None
	else:
		log_probs, frame_lengths = predictions, None
	if not torch.is_tensor(log_probs):
		raise TypeError("compute_forward must return CTC log-probabilities")

	waveform_counts = _item_lengths(waveform_lengths, waveforms.size(1))
	target_counts = _item_lengths(target_lengths, targets.size(1))
	hypotheses = _greedy_decode(log_probs, frame_lengths, blank_id)
	report = {
		"waveform_shape": list(waveforms.shape),
		"waveform_lengths_samples": waveform_counts,
		"encoder_output_shape": encoder_shape.get("shape"),
		"ctc_output_shape": list(log_probs.shape),
		"ctc_frame_lengths": _item_lengths(frame_lengths, log_probs.size(1)),
		"target_shape": list(targets.shape),
		"target_lengths_tokens": target_counts,
		"blank_id": blank_id,
		"loss": float(torch.as_tensor(loss).detach().float().mean().cpu()),
		"greedy_token_ids": hypotheses,
		"decoded_hypotheses": _decode_text(brain, hypotheses),
	}
	Path(output_path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
	return report
