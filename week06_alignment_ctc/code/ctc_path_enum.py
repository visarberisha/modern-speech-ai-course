"""Enumerate a tiny CTC example and verify transcript probabilities with PyTorch."""

from collections import defaultdict
from itertools import product
import math

import torch


# CTC includes blank as a frame-level class, then removes it when producing
# the transcript. The class order also determines PyTorch's blank index.
BLANK = "_"
SYMBOLS = (BLANK, "a", "b")  # Two output symbols plus the required blank.


def collapse(path):
	"""Apply the CTC path-to-transcript rule.

	Adjacent repeated labels are merged before blanks are removed. Thus a blank
	between two identical labels keeps them as two transcript symbols.
	"""
	# Retain the first label and each label that differs from its predecessor.
	merged = [symbol for i, symbol in enumerate(path) if i == 0 or symbol != path[i - 1]]
	# Remove blank markers after merging and return a hashable transcript tuple.
	return tuple(symbol for symbol in merged if symbol != BLANK)


def main():
	# Rows are frames and columns follow SYMBOLS; each row is a normalized
	# probability distribution over the labels the model can emit at that frame.
	probabilities = torch.tensor(
		[[0.50, 0.30, 0.20], [0.40, 0.35, 0.25], [0.45, 0.20, 0.35]],
		dtype=torch.float64,
	)
	# Validate normalization so products of frame probabilities are valid path
	# probabilities. Double precision also helps the later numerical comparison.
	assert torch.allclose(probabilities.sum(dim=1), torch.ones(3, dtype=torch.float64))

	# Store every path under the transcript it collapses to. Distinct paths may
	# represent the same transcript, and all of their probabilities must be added.
	paths_by_transcript = defaultdict(list)
	path_probabilities = {}
	# Enumerate every possible three-frame alignment (3 labels at each frame).
	for path in product(SYMBOLS, repeat=3):
		# Assuming frame outputs are independent, multiply the selected class
		# probability from each frame to obtain this path's joint probability.
		path_probability = math.prod(
			probabilities[frame, SYMBOLS.index(symbol)].item()
			for frame, symbol in enumerate(path)
		)
		transcript = collapse(path)
		paths_by_transcript[transcript].append(path)
		path_probabilities[path] = path_probability

	# PyTorch expects log probabilities in (time, batch, classes) order. Add a
	# one-item batch dimension to the (time, classes) probability matrix.
	log_probs = probabilities.log().unsqueeze(1)
	# Sum the loss so it remains the negative log probability for this example.
	ctc_loss = torch.nn.CTCLoss(blank=0, reduction="sum")

	print("Path groups (paths are shown as framewise symbols):")
	# Compare explicit enumeration with PyTorch for each possible transcript.
	for transcript in sorted(paths_by_transcript):
		paths = paths_by_transcript[transcript]
		# The direct CTC probability is the sum over all paths in this group.
		enumerated_probability = sum(path_probabilities[path] for path in paths)
		# Targets contain only transcript labels; blank is represented by index 0
		# in the input classes but does not appear in the target sequence.
		target = torch.tensor(
			[SYMBOLS.index(symbol) for symbol in transcript], dtype=torch.long
		)
		loss = ctc_loss(
			log_probs,
			target,
			torch.tensor([3]),
			torch.tensor([len(transcript)]),
		).item()
		# CTCLoss returns negative log probability, so exponentiate its negation.
		ctc_probability = math.exp(-loss)
		# Confirm the dynamic-programming implementation agrees with exhaustive
		# enumeration, allowing for insignificant floating-point rounding error.
		assert math.isclose(enumerated_probability, ctc_probability, rel_tol=1e-10)

		# Show each framewise alignment and render the empty transcript explicitly.
		shown_paths = ["".join(path) for path in paths]
		text = "".join(transcript) or "<empty>"
		print(
			f"  {text:7s}: {', '.join(shown_paths)}\n"
			f"           enumerated={enumerated_probability:.10f}, "
			f"CTC loss={loss:.10f}, exp(-loss)={ctc_probability:.10f}"
		)

	# Sum the group sizes to report how many framewise paths were checked.
	print(f"Verified {sum(map(len, paths_by_transcript.values()))} paths.")


# Keep importing this module from running the demonstration as a side effect.
if __name__ == "__main__":
	main()
