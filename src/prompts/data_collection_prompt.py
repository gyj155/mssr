PA_EXECUTION_RULES = """
Collect visual and geometric evidence for a separate reasoner. Return a short <measurement_plan> identifying the required observations and reference frame, then executable Python inside <program></program>. Leave the answer choice to the reasoner.

Use the supplied tools, NumPy, math and standard Python. The runtime provides images, extrinsics, intrinsics, depth_maps, world_points, ground_info, ground_normal and ground_centroid. Keep arrays and complete calibration objects in Python variables. Write compact measurements to analysis_data, naming the entities, source figures, reference frame, units and uncertainty. The reasoner cannot see the images; record relevant visible facts.

Ground the target, observer position and observer facing independently. Use a known relation in the question to establish a frame; treat answer options as hypotheses. Match the same instance across views and distinguish direct observations from reflections. For counts, enumerate distinct visible instances. For motion, distinguish camera translation, camera rotation and object movement. Track the observer's position and facing after each stated action.

Check unavailable values before measuring. Try a justified alternative view or description when useful; otherwise record the missing dependency. Reconstruction units require a measured scale before conversion to physical units.
"""

DATA_COLLECTION_PROMPT_INITIAL = """
Question: {question}

Available tools:
{predef_signatures}

Establish the visible entities and measurements needed for this question. Store your observations in analysis_data.
"""

DATA_COLLECTION_PROMPT_TARGETED = """
Question: {question}
Reasoner's request: {request}
Retained evidence: {current_information_set}

Previously executed code:
{previous_codes}

Available tools:
{predef_signatures}

Perform the requested measurement or correct its assumptions using the current scene. Reuse surviving Python variables. Read only retained evidence keys; assign new or corrected measurements to analysis_data without restoring pruned entries.
"""

DATA_COLLECTION_PROMPT_MMSI = DATA_COLLECTION_PROMPT_INITIAL
