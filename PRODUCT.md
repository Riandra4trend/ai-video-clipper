# AI Video Clipper

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

A creator working locally on a Mac, turning YouTube videos into downloadable clips.

## Product Purpose

Paste a YouTube link, find as many worthwhile moments as the content supports, preview the
results, rate each clip from one to five stars with an optional comment, and download it.
The user's initial editorial preference is a mix of humor, insights, stories, and debate,
provided the moment is strong and understandable.

## Operating Context

The existing Python CLI performs local media analysis and rendering. Codex CLI supplies
editorial reasoning through the user's existing login. The browser UI runs locally and
reuses the same workspace, artifacts, and caches. No public hosting or accounts are requested.

## Capabilities and Constraints

- AI picks must preserve context and avoid repetitive, incomplete clips.
- YouTube replay heatmaps are an additional signal only when actually available.
- The number of delivered clips follows quality, with no fixed six-clip output target.
- Star ratings and optional comments persist locally and inform subsequent editorial prompts.
  They do not fine-tune model weights.
- Preview, individual and bulk feedback, progress, error recovery, per-clip downloads, a
  source-title archive of all clips, and editable captions with the source link are in scope.
- A full video editor, publishing integrations, billing, and team features are out of scope.

## Evidence on Hand

The workspace has a real five-minute Rockaroma ID sample and a manually selected 27-second
test clip rendered in two aspect ratios. It must be labeled manual, never presented as an AI pick.

## Product Principles

- A complete moment matters more than producing a target count.
- Explain why a clip was chosen and distinguish AI, replay evidence, and manual selections.
- Feedback belongs next to the clip and remains editable.
- Keep the paste-to-download flow simple and accessible.
