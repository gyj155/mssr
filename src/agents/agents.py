import os
import sys
import json
import base64
import io
import re
import ast
from tqdm import tqdm
from PIL import Image

module_path = os.path.abspath(os.path.join(".."))
if module_path not in sys.path:
    sys.path.append(module_path)

from engine.engine_utils import DEFAULT_MODEL, Generator
from prompts.analysis_prompt import REASONING_AGENT_PROMPT, FINAL_REASONING_PROMPT
from prompts.data_collection_prompt import PA_EXECUTION_RULES


class Agent:
    def __init__(
        self,
        model_name=DEFAULT_MODEL,
        write_results=True,
        dataset="mmsi-bench",
    ):
        self.generator = Generator(model_name)
        self.write_results = write_results
        self.dataset = dataset


class ProgramAgent(Agent):
    def __init__(
        self, api_agent=None, model_name=DEFAULT_MODEL, write_results=True, dataset="mmsi-bench", predef_signatures=None, prompt_mode="with-image"
    ):
        super().__init__(model_name, write_results, dataset=dataset)
        self.api_agent = api_agent
        self.programs = []
        self.predef_signatures = predef_signatures
        self.prompt_mode = prompt_mode

    def remove_substring(self, output, substring):

        if substring in output:
            return output.replace(substring, "")
        else:
            return output

    def _recover_program(self, output, messages):
        attempts = []
        for attempt in range(3):
            attempts.append(output)
            output = re.sub(r"```(?:python)?", "", output, flags=re.IGNORECASE).strip()
            program = re.findall(r"<program>(.*?)</program>", output, re.DOTALL | re.IGNORECASE)
            if not program:
                candidate = output
                if len(re.findall(r"<program>", output, re.IGNORECASE)) == 1 and not re.search(r"</program>", output, re.IGNORECASE):
                    candidate = re.split(r"<program>", output, flags=re.IGNORECASE)[1].strip()
                try:
                    tree = ast.parse(candidate)
                    if any(isinstance(node, ast.Name) and node.id == "analysis_data" for node in ast.walk(tree)):
                        program = [candidate]
                except SyntaxError:
                    pass
            if program and program[0].strip():
                return program, output, messages, attempts
            if attempt < 2:
                messages = list(messages) + [{"role": "user", "content": "No executable program was found. Return Python code inside <program></program>, using the available tools and writing analysis_data. Collect observations and measurements; do not answer the multiple-choice question. If a measurement is unavailable, record the missing dependency in analysis_data. Do not add comments."}]
                output, messages = self.generator.generate(None, messages)
        return [], output, messages, attempts

    def _generate_with_scene(self, prompt, image_paths, folder):
        content = prompt
        if self.prompt_mode == "with-image":
            content = [{"type": "text", "text": prompt}]
            for index, path in enumerate(image_paths):
                with Image.open(os.path.join(folder or "", path)) as image, io.BytesIO() as buffer:
                    image.save(buffer, format="PNG")
                    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
                content.append({"type": "text", "text": f"Figure {index + 1}, available as images[{index}]"})
                content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}})
        messages = [{"role": "system", "content": PA_EXECUTION_RULES}, {"role": "user", "content": content}]
        return self.generator.generate("", messages=messages)

    def __call__(self, question, prompt, images_folder_path=None):

        prompt_text = prompt.format(predef_signatures=self.predef_signatures, question=question["question"])

        output, messages = self._generate_with_scene(prompt_text, question["image_paths"], images_folder_path)

        output = self.remove_substring(output, "```python")
        output = self.remove_substring(output, "```")
        program, output, messages, attempts = self._recover_program(output, messages)
        self.programs.append(
            {
                "image_paths": question["image_paths"],
                "question_index": question["id"],
                "program": program,
                "prompt": prompt_text,
                "output": output,
                "generation_attempts": attempts,
                "messages": messages,
                "model_name": self.generator.model_name,
            }
        )

        return program, output

    def generate_targeted(self, question, prompt_template, request_text, current_info_set, images_folder_path=None):
        """Generate a targeted data collection program based on a reasoning agent's request.

        Args:
            question: Question data dict
            prompt_template: The targeted prompt template
            request_text: The specific request from the reasoning agent
            current_info_set: The current information set as formatted text
            images_folder_path: Path to images

        Returns:
            tuple: (program_code_list, raw_output)
        """
        prompt_text = prompt_template.format(
            predef_signatures=self.predef_signatures,
            question=question["question"],
            request=request_text,
            current_information_set=current_info_set,
            previous_codes="\n\n".join(p.get("executed_code", "\n".join(p["program"])) for p in self.programs),
        )

        output, messages = self._generate_with_scene(prompt_text, question["image_paths"], images_folder_path)

        output = self.remove_substring(output, "```python")
        output = self.remove_substring(output, "```")
        program, output, messages, attempts = self._recover_program(output, messages)
        self.programs.append(
            {
                "image_paths": question["image_paths"],
                "question_index": question["id"],
                "program": program,
                "prompt": prompt_text,
                "output": output,
                "generation_attempts": attempts,
                "messages": messages,
                "model_name": self.generator.model_name,
                "iteration_type": "targeted",
                "request": request_text,
            }
        )

        return program, output

    def get_programs(
        self,
        questions_data,
        images_folder_path,
        results_folder_path,
        prompt,
    ):

        folder_name = "program_generator"
        results_folder_path = os.path.join(
            results_folder_path,
            f"{folder_name}",
        )
        os.makedirs(results_folder_path)

        for question_data in tqdm(questions_data):
            html_path = os.path.join(
                    results_folder_path,
                    f"question_{question_data['id']}.html",
                )

            question = question_data["question"]
            program, output = self(question_data, prompt, images_folder_path=images_folder_path)

            if self.write_results:
                with open(html_path, "wb+") as file:

                    # Write question
                    file.write((f"<h1>{question}</h1>\n").encode("utf-8"))

                    # Handle multiple images
                    if "image_paths" in question_data:
                        for i, image_path in enumerate(question_data["image_paths"]):
                            image = Image.open(
                                os.path.join(images_folder_path, image_path)
                            )
                            image.thumbnail((640, 640), Image.Resampling.LANCZOS)
                            rgb_image = image.convert("RGB")
                            image_io = io.BytesIO()
                            rgb_image.save(image_io, format="PNG")
                            image_bytes = base64.b64encode(image_io.getvalue()).decode("ascii")

                            file.write((f"<h2>Image {i+1}</h2>\n").encode("utf-8"))
                            file.write(
                                (f"<img src='data:image/jpeg;base64,{image_bytes}'>\n").encode(
                                    "utf-8"
                                )
                            )
                    elif "image_filename" in question_data:
                        image = Image.open(
                            os.path.join(
                                images_folder_path, question_data["image_filename"]
                            )
                        )
                        image.thumbnail((640, 640), Image.Resampling.LANCZOS)
                        rgb_image = image.convert("RGB")
                        image_io = io.BytesIO()
                        rgb_image.save(image_io, format="PNG")
                        image_bytes = base64.b64encode(image_io.getvalue()).decode("ascii")

                        file.write(
                            (f"<img src='data:image/jpeg;base64,{image_bytes}'>\n").encode(
                                "utf-8"
                            )
                        )


                    file.write((f"<h1>Prompt</h1>\n").encode("utf-8"))
                    file.write(
                        (
                            f"<code>{prompt.format(predef_signatures=self.predef_signatures, question=question_data['question'])}</code>\n".replace(
                                "\n", "<br>"
                            )
                        ).encode("utf-8")
                    )

                    file.write((f"<h1>LLM Outputs</h1>\n").encode("utf-8"))
                    if isinstance(output, list):
                        for out in output:
                            file.write(
                                (f"<code>{out}</code>\n".replace("\n", "<br>")).encode(
                                    "utf-8"
                                )
                            )
                    else:
                        file.write(
                            (f"<code>{output}</code>\n".replace("\n", "<br>")).encode(
                                "utf-8"
                            )
                        )

                    file.write((f"<h1>Program</h1>\n").encode("utf-8"))
                    if len(program) > 0:
                        file.write(
                            (f"<code>{program[0]}</code>\n".replace("\n", "<br>")).encode(
                                "utf-8"
                            )
                        )
                    else:
                        file.write((f"<p>No program found</p>").encode("utf-8"))

                    file.close()


        return self.programs


class AnalysisAgent(Agent):
    def __init__(
        self, model_name=DEFAULT_MODEL, write_results=True, dataset="mmsi-bench", max_retries=3
    ):
        super().__init__(model_name, write_results, dataset=dataset)
        self.analyses = []
        self.max_retries = max_retries

    def remove_substring(self, output, substring):
        if substring in output:
            return output.replace(substring, "")
        else:
            return output

    def _geometry_audit(self, program_code):
        try:
            tree = ast.parse(program_code)
        except SyntaxError:
            return []
        bindings = {ast.unparse(target): node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
                    for target in node.targets if isinstance(target, (ast.Name, ast.Subscript))}
        def resolve(node, depth=0):
            if isinstance(node, ast.Call) and node.args and ((isinstance(node.func, ast.Attribute) and node.func.attr in ("array", "asarray")) or (isinstance(node.func, ast.Name) and node.func.id in ("array", "asarray"))):
                return resolve(node.args[0], depth + 1) if depth < 8 else node
            if isinstance(node, (ast.Name, ast.Subscript)) and ast.unparse(node) in bindings and depth < 8:
                return resolve(bindings[ast.unparse(node)], depth + 1)
            return node
        def argument(call, index, name):
            return next((k.value for k in call.keywords if k.arg == name),
                        call.args[index] if len(call.args) > index else ast.Constant(None))
        def same(left, right):
            return ast.dump(resolve(left)) == ast.dump(resolve(right))
        def camera_component(node):
            node = resolve(node)
            if not isinstance(node, ast.Subscript) or not isinstance(node.slice, ast.Constant):
                return None
            if node.slice.value not in ("forward", "right", "up"):
                return None
            call = resolve(node.value)
            if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.func.id != "object_relative_to_camera":
                return None
            index = resolve(argument(call, 1, "image_id"))
            if isinstance(index, ast.Constant) and type(index.value) is int:
                return node.slice.value, index.value
            return None
        notes = []
        frame_pairs = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
                left, right = camera_component(node.left), camera_component(node.right)
                if left and right and left[0] == right[0] and left[1] != right[1]:
                    pair = tuple(sorted((left[1], right[1])))
                    if pair not in frame_pairs:
                        frame_pairs.add(pair)
                        notes.append({"line": node.lineno, "issue": f"Subtracted components use different camera frames (image_id {pair[0]} and {pair[1]}). This is not a displacement in one fixed frame. For object motion, transform both world positions with the same reference image_id before subtracting; distinguish this from changes in camera-relative observations."})
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                continue
            if node.func.id == "relative_position_from_observer":
                facing = resolve(argument(node, 1, "observer_facing"))
                normal = resolve(argument(node, 3, "ground_normal"))
                for label, value in (("Observer facing", facing), ("Ground normal", normal)):
                    if isinstance(value, (ast.List, ast.Tuple)):
                        notes.append({"line": node.lineno, "issue": label + " is a literal vector. Verify it matches a retained measurement or an explicit coordinate premise. An assumed world axis cannot replace measured facing or the reconstructed ground normal; request the missing measurement before using this frame."})
                if isinstance(facing, ast.BinOp) and isinstance(facing.op, ast.Sub) and same(facing.left, argument(node, 2, "object_position")) and same(facing.right, argument(node, 0, "observer_position")):
                    notes.append({"line": node.lineno, "issue": "Observer facing is defined toward the queried target. This is justified only when the question explicitly says the observer faces that target; otherwise it forces the answer to be front."})
            if node.func.id == "calibrate_from_vector":
                vector = resolve(argument(node, 1, "direction_vector"))
                if isinstance(vector, ast.Call) and isinstance(vector.func, ast.Attribute) and vector.func.attr in ("array", "asarray") and vector.args:
                    vector = resolve(vector.args[0])
                if isinstance(vector, (ast.List, ast.Tuple)):
                    try:
                        ast.literal_eval(vector)
                        notes.append({"line": node.lineno, "issue": "Calibration uses a literal world vector. A statement such as 'the window faces north' does NOT establish that its facing is world +Z. First measure that facing using SOG or a justified reference, then label it north. A literal vector is valid only when the question explicitly maps the reconstruction axis itself, or the values come from a recorded measurement."})
                    except (ValueError, TypeError):
                        pass
            if node.func.id != "calculate_direction":
                continue
            target = argument(node, 1, "target_3d_point")
            center = argument(node, 2, "center_3d_point")
            if isinstance(target, ast.Constant) and target.value is None:
                notes.append({"line": node.lineno, "issue": "The target is the scene centroid. This does not identify which candidate object or area lies in a requested direction."})
            calibration = resolve(argument(node, 0, "calibration_info"))
            if not isinstance(calibration, ast.Call) or not isinstance(calibration.func, ast.Name):
                continue
            circular = False
            if calibration.func.id == "calibrate_directions":
                circular = same(target, argument(calibration, 1, "target_3d_point")) and same(center, argument(calibration, 2, "center_3d_point"))
            elif calibration.func.id == "calibrate_from_vector":
                vector = resolve(argument(calibration, 1, "direction_vector"))
                circular = isinstance(vector, ast.BinOp) and isinstance(vector.op, ast.Sub) and same(vector.left, target) and same(vector.right, center)
            if circular:
                notes.append({"line": node.lineno, "issue": "The queried relation is also the calibration reference. This can check an explicitly known relation, but cannot establish an unknown direction or facing."})
        return notes

    def curate_and_decide(self, question_data, program_code, tools_definitions, information_set_text, iteration=0, force_decide=False):
        valid_keys = set(json.loads(information_set_text))
        prompt = REASONING_AGENT_PROMPT.format(question=question_data["question"],
            program_code=program_code, tools_definitions=tools_definitions,
            information_set=information_set_text)
        prompt += f"\nCurrent PA-RA cycle: {iteration + 1}."
        prompt += "\nOnly these top-level keys can appear in keep_keys: " + json.dumps(sorted(valid_keys))
        geometry_audit = self._geometry_audit(program_code)
        prompt += "\nGeometry checks requiring review against the question: " + json.dumps(geometry_audit)
        previous_requests = [a["request_text"] for a in self.analyses
                             if a.get("question_id") == question_data["id"] and a.get("request_text")]
        prompt += "\nRequests already executed: " + json.dumps(previous_requests)
        if force_decide:
            prompt += "\nThis is the final cycle. Curate the best available evidence and select decide."
        validation_errors = []
        for attempt in range(3):
            output, messages = self.generator.generate("", messages=[
                {"role": "system", "content": "Curate the evidence for a separate final reasoner. Decide whether the perception agent should collect anything else."},
                {"role": "user", "content": prompt}])
            try:
                result = self._parse_decision(output)
                if set(result["keep_keys"]) - valid_keys:
                    raise ValueError("Unknown top-level keys: " + json.dumps(sorted(set(result["keep_keys"]) - valid_keys)) + ". Select only from: " + json.dumps(sorted(valid_keys)) + ". Nested fields must be selected using their existing top-level parent.")
                if result["type"] == "request" and not force_decide and result["request_text"].strip() in [r.strip() for r in previous_requests]:
                    raise ValueError("This request was already executed. Choose a different justified operation or decide from the available evidence.")
                if force_decide:
                    result["type"] = "decide"
                break
            except (ValueError, json.JSONDecodeError) as exc:
                validation_errors.append({"attempt": attempt + 1, "error": str(exc), "output": output})
                if attempt == 2:
                    result = {"type": "decide", "answer": None, "keep_keys": sorted(valid_keys),
                              "request_text": "", "curated_set": "", "curation_failed": True}
                    break
                prompt += f"\nInvalid decision: {exc}. Return the specified JSON with existing keys only."
        result.update(full_output=output, messages=messages, iteration=iteration, validation_errors=validation_errors)
        self.analyses.append({"question_id": question_data["id"], "iteration": iteration,
                              "decision_type": result["type"], "keep_keys": result["keep_keys"],
                              "request_text": result["request_text"], "full_output": output,
                              "model_name": self.generator.model_name, "geometry_audit": geometry_audit,
                              "validation_errors": validation_errors, "curation_failed": result.get("curation_failed", False)})
        return result

    def _parse_decision(self, output):
        match = re.search(r"<decision>(.*?)</decision>", output, re.DOTALL | re.IGNORECASE)
        if not match:
            raise ValueError("Missing decision JSON")
        data = json.loads(match.group(1))
        action = data.get("action")
        keys = data.get("keep_keys")
        request = data.get("request", "")
        if isinstance(request, (dict, list)) and request:
            request = json.dumps(request, ensure_ascii=False, sort_keys=True)
        if action not in ("request", "decide") or not isinstance(keys, list) or any(not isinstance(k, str) for k in keys):
            raise ValueError("Invalid action or keep_keys")
        if action == "request" and (not isinstance(request, str) or not request.strip()):
            raise ValueError("Request must identify missing information")
        return {"type": action, "answer": None, "keep_keys": keys,
                "request_text": request, "curated_set": ""}

    def answer_curated(self, question_data, information_set):
        prompt = FINAL_REASONING_PROMPT.format(question=question_data["question"],
                                                information_set=self._format_data_dict(information_set))
        for attempt in range(3):
            structured = attempt > 0 and self.generator.model_name.startswith(("gpt-6-luna", "gpt-4o", "gemini-"))
            if structured:
                schema = {"type": "json_schema", "json_schema": {"name": "spatial_answer", "strict": True,
                          "schema": {"type": "object", "properties": {"reasoning": {"type": "string"},
                                     "answer": {"type": "string", "enum": ["A", "B", "C", "D"]}},
                                     "required": ["reasoning", "answer"], "additionalProperties": False}}}
                retry_prompt = prompt.replace("End with exactly <answer>X</answer>, where X is one of A, B, C, or D.",
                    "Return JSON with reasoning and answer. State any limitations in reasoning and select the best supported available option for answer: A, B, C or D.")
                output, messages = self.generator.generate(retry_prompt, response_format=schema)
                try:
                    parsed = json.loads(output)
                    candidate = parsed.get("answer") if isinstance(parsed, dict) else None
                    answer = candidate if candidate in ("A", "B", "C", "D") and isinstance(parsed.get("reasoning"), str) else None
                except (ValueError, TypeError):
                    answer = None
            else:
                output, messages = self.generator.generate(prompt)
                answer = self._extract_final_answer(output)
            self.analyses.append({"question_id": question_data["id"], "decision_type": "final_answer",
                                  "answer": answer, "full_output": output,
                                  "model_name": self.generator.model_name,
                                  "structured_output": structured,
                                  "information_set": information_set})
            if answer:
                return answer, output
        return None, output

    def __call__(self, question_data, program_code, tools_definitions, analysis_data, prompt, retry_count=0):
        """Non-iterative analysis (backward-compatible single-pass mode)."""
        data_dict_str = self._format_data_dict(analysis_data)

        prompt_text = prompt.format(
            question=question_data["question"],
            program_code=program_code,
            tools_definitions=tools_definitions,
            data_dictionary=data_dict_str
        )

        if retry_count > 0:
            prompt_text += f"\n\nIMPORTANT: This is retry attempt {retry_count}. The previous analysis did not contain a clear final answer (A, B, C, or D). Please ensure your response includes a clear final answer in one of these formats:\n- <answer>A</answer>"

        output, messages = self.generator.generate(prompt_text)

        final_answer = self._extract_final_answer(output)

        if final_answer is None and retry_count < self.max_retries:
            print(f"No valid answer extracted on attempt {retry_count + 1}, retrying... (max retries: {self.max_retries})")
            return self.__call__(question_data, program_code, tools_definitions, analysis_data, prompt, retry_count + 1)

        analysis_result = {
            "question_id": question_data.get("id", "unknown"),
            "question": question_data["question"],
            "options": question_data.get("options", []),
            "program_code": program_code,
            "analysis_data": analysis_data,
            "full_analysis": output,
            "final_answer": final_answer,
            "prompt": prompt_text,
            "messages": messages,
            "model_name": self.generator.model_name,
            "retry_count": retry_count,
            "max_retries_reached": retry_count >= self.max_retries and final_answer is None
        }

        self.analyses.append(analysis_result)

        if final_answer is None:
            print(f"Warning: No valid answer extracted after {retry_count + 1} attempts (including initial attempt)")

        return final_answer, output

    def _format_data_dict(self, data_dict):
        return json.dumps(data_dict, indent=2, default=str)

    def _extract_final_answer(self, output):
        """Extract the final answer (A, B, C, or D) from the analysis output."""
        # Look for <answer> tags first
        answer_match = re.search(r"<answer>\s*([ABCD])\s*</answer>", output, re.IGNORECASE)
        if answer_match:
            return answer_match.group(1).upper()

        # Look for "FINAL ANSWER:" followed by a letter
        final_answer_match = re.search(r"FINAL ANSWER:\s*([ABCD])", output, re.IGNORECASE)
        if final_answer_match:
            return final_answer_match.group(1).upper()

        return None

    def save_all_analyses(self, results_folder_path):
        """Save all analyses to a JSON file."""
        analyses_path = os.path.join(results_folder_path, "analyses.json")

        with open(analyses_path, "w+") as file:
            json.dump(self.analyses, file, indent=2, default=str)

        return analyses_path
