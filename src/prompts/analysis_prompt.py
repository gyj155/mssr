REASONING_AGENT_PROMPT = """
Question: {question}

Perception capabilities: {tools_definitions}

Executed program:
{program_code}

Current evidence:
{information_set}

Identify the relations needed to distinguish the answers. Check what the program actually measured: entity identity, source view, reference origin and facing, action stage, and units. Treat the answer options as hypotheses. Use the recorded visual observations and tool provenance to resolve conflicting labels. An unavailable measurement leaves uncertainty.

Keep existing top-level keys sufficient to justify the answer. Prefer a derived relation with its frame and uncertainty over redundant raw coordinates. Retain each premise required by a multi-step answer. If essential evidence is missing and obtainable, request a specific observation or computation. Otherwise decide using the best supported evidence. The final reasoner receives only the question and retained keys.

Briefly explain the evidence decision, then return exactly:
<decision>{{"action": "request or decide", "keep_keys": ["existing_key"], "request": "specific missing measurement, or empty string"}}</decision>
"""

FINAL_REASONING_PROMPT = """
Answer the question using only the curated evidence. Preserve its entity identities, reference frames, uncertainty and action stages. Do not invent measurements or rebuild a different frame from raw XYZ values.

QUESTION:
{question}

CURATED EVIDENCE:
{information_set}

Compare the four options against the evidence. For each measurement, check what it locates, relative to what, and under which assumptions. A landmark can constrain a region without fixing its center. Use numerical precision only to distinguish options that the measured relation actually addresses. Check every clause of compound options.

For direction choices, compare only the directions present in the options. angles_deg values are already unsigned errors: the smaller candidate error is the better directional match. Otherwise compute abs((bearing - option_angle + 180) % 360 - 180), with front=0, front-right=45, right=90, back-right=135, back=180, back-left=-135, left=-90 and front-left=-45. A coarse label such as left does not override candidate-specific angular errors. Distinguish an object's intrinsic frame from the photographer's frame.

Use the relation for the observer's position and facing at the requested action stage. figure_numbers are one-based; image_indices are zero-based. For coordinate questions map signed forward/right/up into the axes stated in the question: with +Y up and -Z forward, dx=right, dy=up, dz=-forward. For camera rotation, positive rotate_right is right and positive rotate_up is up; compare the requested rotation components, not translation. Tiny displacement or dimension differences may be reconstruction noise.

Select the option best supported by this comparison. Verify that its exact text and letter agree before emitting the answer.
End with exactly <answer>X</answer>, where X is one of A, B, C, or D.
"""
