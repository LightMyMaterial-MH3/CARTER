# Prior work and AI assistance

## Before the launch (Tue Dec 15, 2026, 16:30 CET)
The challenges were released on Mon Dec 14. Before the launch the team explored the challenge 3.10
data and wrote a physics-based GLR-CUSUM detector, which served as a comparison baseline. It is not
part of this repository or of the submitted system. Its code and history are kept in the team's
working repository, with the full list of pre-launch files.

## During the event
Everything in this repository was built during the event:

- **Dec 15 to 16:** the stream model, the whole-scan classifier, the simulated training sets and
  the evaluation protocol, first written as hackathon prototype code.
- **Dec 16:** that code was rewritten into this package. The rewrite loads the same checkpoints and
  reproduces the submitted system's outputs bit for bit: on all 50 public validation scans through
  the organizers' `blind_submit.py`, and in `tests/test_submitted_system.py`.

## Third-party code and data
The organizers' simulator and evaluation code are used as published with the challenge and are
not redistributed. No external images were used for training.

## AI assistance
<DRAFT, team to confirm> Claude Code (Anthropic), including custom review subagents, was used to
draft and run code, launch and evaluate experiments, check rules and literature, and review designs
and results. Its outputs were checked by tests, by the organizers' official harness and causality
audit, by a pre-registered protocol with held-out sets opened once, and by team review. The team
is responsible for all results.
