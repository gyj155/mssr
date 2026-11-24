import os
import ast
import re
import signal
import sys
import csv
from typing import Literal, List, Dict, Any, Union
import io
import base64
import copy
import tokenize

module_path = os.path.abspath(os.path.join(".."))
if module_path not in sys.path:
    sys.path.append(module_path)

from PIL import Image
from tqdm import tqdm
import json
import linecache
import runpy
import traceback
import time
from engine.engine_utils import (
    DEFAULT_MODEL,
    Generator,
    ModelRequestError,
    get_methods_from_json,
    TimeoutException,
    timeout_handler,
    correct_indentation,
    replace_tabs_with_spaces,
)
from engine.predefined_modules import ModulesList


class Engine:
    def __init__(
        self,
        api_json=None,
        results_folder_path="",
        models_path="",
        dataset="mmsi-bench",
        vqa_model=DEFAULT_MODEL,
        module_list=None,
        sog_model=DEFAULT_MODEL,
        main_model=DEFAULT_MODEL,
    ):
        self.api_json = api_json
        self.results_folder_path = results_folder_path
        print("Initializing modules")
        if module_list is None:
            self.modules_list = ModulesList(
                models_path=models_path, dataset=dataset, vqa_model=vqa_model,
                sog_model=sog_model, main_model=main_model,
            )
        else:
            self.modules_list = module_list
        if api_json:
            self.api_methods, self.namespace = get_methods_from_json(self.api_json)
        else:
            self.api_methods = []
            self.namespace = {}

        self.namespace.update(self.modules_list.module_executes)
        self.trace_file_path = ""
        self.program_executable_path = ""
        self.result_file = ""
        self.execution_json = []
        self.output_csv_path = os.path.join(results_folder_path, "outputs.csv")

    def _preprocess_images_for_consistency(self, image_paths, images_folder_path):
        """
        Preprocess images using the same logic as VGGT's load_and_preprocess_images
        """
        processed_images = []
        target_size = 518
        mode = "crop"  # Using the same default mode as VGGT
        
        for image_path in image_paths:
            # Open image
            img = Image.open(os.path.join(images_folder_path, image_path))
            
            # Handle RGBA images
            if img.mode == "RGBA":
                background = Image.new("RGBA", img.size, (255, 255, 255, 255))
                img = Image.alpha_composite(background, img)
            
            # Convert to RGB
            img = img.convert("RGB")
            
            width, height = img.size
            
            # Calculate new dimensions (same logic as load_and_preprocess_images)
            new_width = target_size
            new_height = round(height * (new_width / width) / 14) * 14  # Make divisible by 14
            
            # Resize
            img = img.resize((new_width, new_height), Image.Resampling.BICUBIC)
            
            # Center crop height if it's larger than target_size
            if new_height > target_size:
                # Crop from center
                top = (new_height - target_size) // 2
                img = img.crop((0, top, new_width, top + target_size))
            
            processed_images.append(img)
        
        return processed_images

    def execute_programs(
        self, programs, questions, images_folder_path
    ):

        folder_name = "program_execution"
        results_folder_path = os.path.join(
            self.results_folder_path,
            f"{folder_name}",
        )
        os.makedirs(results_folder_path, exist_ok=True)

        for question, program_data in tqdm(
            zip(questions, programs), total=len(questions)
        ):
            exec_env_path = results_folder_path

            os.makedirs(exec_env_path, exist_ok=True)

            self.trace_file_path = os.path.join(exec_env_path, "trace.html")
            with open(self.trace_file_path, "w+") as f:
                f.write(f"<h1>Question: {question['question']}</h1>")
                for i, image_path in enumerate(question["image_paths"]):
                    image = Image.open(
                        os.path.join(images_folder_path, image_path)
                    )
                    image.thumbnail((400,400), Image.Resampling.LANCZOS)
                    rgb_image = image.convert("RGB")
                    image_io = io.BytesIO()
                    rgb_image.save(image_io, format="PNG")
                    image_bytes = base64.b64encode(image_io.getvalue()).decode("ascii")
                    
                    f.write(f"<h2>Image {i+1}</h2>\n")
                    f.write(
                        f"<img src='data:image/jpeg;base64,{image_bytes}'>\n"
                    )
            self.program_executable_path = os.path.join(
                exec_env_path, "executable_program.py"
            )
            self.result_file = os.path.join(exec_env_path, "result.json")

            if "image_paths" in question and question["image_paths"]:
                print('preprocessing images')
                images = self._preprocess_images_for_consistency(question["image_paths"], images_folder_path)
                image = images
            else:
                image = Image.open(
                    os.path.join(images_folder_path, question["image_filename"])
                )


            self.execution_json.append(
                self.run_program(
                    program_data, image, question, "execution", error_count=0
                )
            )

        execution_json_path = os.path.join(results_folder_path, "execution.json")

        with open(execution_json_path, "w+") as file:
            json.dump(self.execution_json, file)

        self.save_evaluation_accuracy(
            self.execution_json, results_folder_path, "execution"
        )

    def run_program(
        self,
        program_data,
        image,
        question,
        execution_type,
        scene_json=None,
        error_count=0,
    ):
        program = program_data["program"]

        # Reset call counters for each program run (including retries)
        self.modules_list.vqa_call_count = 0
        self.modules_list.find_obj_call_count = 0

        self.modules_list.set_trace_path(self.trace_file_path)
        execution_data = {}

        if isinstance(image, list):
            self.namespace.update(images=image)
        else:
            image = image.convert("RGB")
            self.namespace.update(image=image)


        try:
            if isinstance(program, list):
                program = program[0]
        except Exception as e:
            if error_count < 5:
                print("No program found")
                corrected_program_data = self.correct_program_error(
                    program_data, Exception("No program found"), question
                )
                return self.run_program(
                    corrected_program_data,
                    image,
                    question,
                    execution_type,
                    scene_json,
                    error_count + 1,
                )
            else:
                program = ""
        self._add_program_to_file(program)



        error = self._execute_file()
        if error and error_count < 5:
            print(error)
            corrected_program_data = self.correct_program_error(
                program_data, error, question
            )
        
            if os.path.exists(self.trace_file_path):
                os.remove(self.trace_file_path)
            
            return self.run_program(
                corrected_program_data,
                image,
                question,
                execution_type,
                scene_json,
                error_count + 1,
            )
        if error and error_count == 5:
            print(error)
            print("Error count is 5, aborting")
            return
            
        try:
            with open(self.result_file, "r") as f:
                result_namespace = json.load(f)
        except Exception as e:
            result_namespace = {"final_result": f"Error: {error}"}

        execution_data[execution_type] = {}
        execution_data[execution_type]["question"] = question
        execution_data[execution_type]["program"] = program
        execution_data[execution_type]["result_namespace"] = result_namespace
        if "final_result" in result_namespace:
            final_result = result_namespace["final_result"]
            if isinstance(final_result, bool):
                execution_data[execution_type]["answer"] = (
                    "yes" if final_result else "no"
                )
            elif isinstance(final_result, str):
                execution_data[execution_type]["answer"] = final_result.lower()
            else:
                execution_data[execution_type]["answer"] = final_result
        else:
            execution_data[execution_type]["answer"] = ""

        return execution_data

    def write_csv(self, filename, entries):
        # Check if entries have question_type field to determine field list
        has_question_type = any("question_type" in entry for entry in entries)
        
        if has_question_type:
            fields = [
                "question",
                "image_index",
                "question_type",
                "answer_type",
                "ground_truth",
                "prediction",
            ]
        else:
            fields = [
                "question",
                "image_index",
                "answer_type",
                "ground_truth",
                "prediction",
            ]
            
        with open(filename, mode="w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for entry in entries:
                writer.writerow(entry)

    def remove_substring(self, output, substring):

        if substring in output:
            return output.replace(substring, "")
        else:
            return output

    def correct_program_error(self, program_data, error, question):
        messages = program_data["messages"]
        messages.append(
            {
                "role": "user",
                "content": f"Execution failed: {error}\nRuntime variable types: {json.dumps(getattr(self, '_last_execution_context', {}))}\nCorrect the root cause throughout the program. Preserve valid measurements and record unavailable dependencies instead of inventing values or swallowing exceptions. Return the complete corrected program inside <program></program>.",
            }
        )
        retained = self._describe_namespace({"analysis_data": self.namespace.get("analysis_data", {})})
        messages[-1]["content"] += "\nRetained evidence before this attempt: " + json.dumps(retained) + "\nDo not clear analysis_data before reading its retained measurements. Use separately retained computational variables when an evidence key was pruned."
        restart = self._describe_namespace(self.namespace)
        failure = getattr(self, "_last_execution_context", {})
        rebound = {key: {"retained_at_restart": restart[key], "at_failure": detail}
                   for key, detail in failure.get("failing_expressions", {}).items()
                   if key in restart and restart[key].get("type") == "ndarray" and detail.get("type") in ("dict", "NoneType")}
        if rebound:
            messages[-1]["content"] += "\nThe failing program replaced a retained numerical array with a summary or missing value: " + json.dumps(rebound) + ". Use the original retained array at restart instead of assigning the evidence summary to it. A point count or shape summary cannot be used as the point cloud."
        messages[-1]["content"] += "\nVariables created only by the failed attempt are diagnostic context, not retained state. Include their definitions again in the complete corrected program; successful repeated tool calls are cached within this round. Retained variables available at restart: " + json.dumps(restart)
        if "No module named 'sklearn'" in error:
            messages[-1]["content"] += "\nDo not replace unavailable clustering with a manual point-by-point loop. Surface-point clusters are not object instances. For object counts enumerate visibly distinct objects and reconcile their identities across images; record unresolved ambiguity. For plane or axis fitting use the existing tools or NumPy linear algebra."
        generator = Generator(program_data["model_name"], temperature=0.7)
        output, messages = generator.generate(None, messages)
        output = self.remove_substring(output, "```python")
        output = self.remove_substring(output, "```")
        program = re.findall(r"<program>(.*?)</program>", output, re.DOTALL)
        program_data = {
            "image_paths": question["image_paths"],
            "question_index": question["id"],
            "program": program,
            "prompt": program_data["prompt"],
            "output": output,
            "messages": messages,
            "model_name": generator.model_name,
        }
        return program_data

    def write_summarized_results(self, csv_path, results_pth):
        mra_thresholds = [0.5, 0.45, 0.40, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05]
        correct_at_threshold = {key: 0.0 for key in mra_thresholds}
        yn_correct = 0
        yn_n = 0
        num_ct_n = 0
        num_ct_correct = 0
        multi_correct = 0
        multi_n = 0
        num_other_n = 0

        reader = csv.reader(open(csv_path), delimiter=",")
        headers = next(reader, None)

        for row in reader:
            ans_type = row[-3]
            gt = row[-2]
            pred = row[-1]

            # Numeric (count)
            if ans_type == "int":
                num_ct_n += 1
                try:
                    pred = int(pred)
                except:
                    continue
                gt = int(gt)
                if gt == pred:
                    num_ct_correct += 1
            elif ans_type == "str":
                # Yes/No
                if gt.lower() in ["yes", "no"]:
                    yn_n += 1
                    try:
                        if gt.lower() == pred.lower():
                            yn_correct += 1
                    except:
                        continue
                # multi
                else:
                    multi_n += 1
                    try:
                        if gt.lower() == pred.lower():
                            multi_correct += 1
                    except:
                        continue
            elif ans_type == "float":
                # Numeric (other)
                num_other_n += 1
                for threshold in mra_thresholds:
                    try:
                        pred = float(pred)
                    except:
                        continue
                    gt = float(gt)
                    if abs(gt - pred) / gt < threshold:
                        correct_at_threshold[threshold] += 1.0

        # Compute AVG Accuracies
        yn_acc = yn_correct / yn_n if yn_n != 0 else None
        multi_acc = multi_correct / multi_n if multi_n != 0 else None
        num_ct_acc = num_ct_correct / num_ct_n if num_ct_n != 0 else None
        num_other_mra = 0

        if num_other_n != 0:
            for threshold in mra_thresholds:
                correct_at_threshold[threshold] = correct_at_threshold[threshold] / num_other_n
                num_other_mra += correct_at_threshold[threshold]

            num_other_mra = num_other_mra / len(mra_thresholds)
        else:
            num_other_mra = None

        with open(results_pth, "w") as f:
            f.write("-------- Summary Results --------\n")
            f.write(f"Yes/No Accuracy: {yn_acc}\n")
            f.write(f"Multiple Choice Accuracy: {multi_acc}\n")
            f.write(f"Numeric (count) Accuracy: {num_ct_acc}\n")
            f.write(f"Numeric (other) MRA: {num_other_mra}")

    def save_evaluation_accuracy(
        self,
        execution_data: list,
        results_path: str,
        execution_type: Literal["execution"],
    ):
        execution_results_path = os.path.join(results_path, execution_type + ".txt")
        execution_sheet_path = os.path.join(results_path, execution_type + ".csv")
        execution_results = ""
        execution_results += "\nResults:\n"
        num_correct = 0
        only_execution_correct = 0
        both_correct = 0

        json_results = []

        for execution in execution_data:
            question_data = execution[execution_type]["question"]
            question_index = question_data.get("question_index", question_data.get("id"))
            image_index = question_data.get("image_index", question_data.get("id"))
            
            answer_type = ""
            if "answer_type" in question_data:
                answer_type = str(question_data["answer_type"])
            elif "answer" in question_data:
                # Infer answer_type from the ground truth answer
                ans = str(question_data["answer"])
                if ans.lower() in ["yes", "no"]:
                    answer_type = "str"
                else:
                    try:
                        int(ans)
                        answer_type = "int"
                    except (ValueError, TypeError):
                        try:
                            float(ans)
                            answer_type = "float"
                        except (ValueError, TypeError):
                            answer_type = "str"
            
            json_results.append(
                {
                    "question": str(question_data["question"]),
                    "image_index": image_index,
                    "answer_type": answer_type,
                    "ground_truth": (
                        str(question_data["answer"])
                        if "answer" in question_data
                        else ""
                    ),
                    "prediction": str(execution[execution_type]["answer"]),
                }
            )

            execution_results += (
                f"Image: {image_index}\n"
            )
            execution_results += f"Question {question_index}: {question_data['question']}\n"
            if "program" in execution[execution_type]:
                execution_results += (
                    f"Program: {execution[execution_type]['program']}\n"
                )
            execution_results += (
                f"Predicted Answer: {execution[execution_type]['answer']}\n"
            )
            execution_results += (
                f"Correct Answer: {execution[execution_type]['question']['answer']}\n"
            )

            if isinstance(execution[execution_type]["answer"], bool):
                answer = "yes" if execution[execution_type]["answer"] else "no"
                if answer == execution[execution_type]["question"]["answer"]:
                    num_correct += 1
            elif (
                str(execution[execution_type]["answer"]).lower()
                == execution[execution_type]["question"]["answer"].lower()
            ):
                num_correct += 1

        execution_results += f"\nOnly Execution Correct: {float(only_execution_correct)/len(execution_data)}\n"
        execution_results += f"Accuracy: {float(num_correct)/len(execution_data)}\n"

        with open(execution_results_path, "w+") as file:
            file.write(execution_results)
            file.close()

        csv_path = os.path.join(results_path, f"{execution_type}.csv")
        self.write_csv(csv_path, json_results)

        # Write summarized results
        self.write_summarized_results(
            csv_path, os.path.join(results_path, "results.txt")
        )

    def _add_program_to_file(self, program):
        with open(self.program_executable_path, "w") as file:
            file.write("import math\n")
            file.write("import numpy as np\n")
            file.writelines(f"{method}\n" for method in self.api_methods)
            file.write("\n# PROGRAM STARTS HERE\n")

        new_program_content = [f"{line}\n" for line in program.split("\n")]

        write_namespace_code = f"""
print("Answer:", final_result)
# WRITE NAMESPACE
import json

def is_serializable(obj):
    try:
        json.dumps(obj)
    except (TypeError, OverflowError):
        return False
    return True

serializable_globals = {{k: v for k, v in globals().items() if is_serializable(v)}}

with open("{self.result_file}", "w+") as result_file:
    json.dump(serializable_globals, result_file)
        """

        with open(self.program_executable_path, "a") as file:
            file.writelines(new_program_content)
            file.write(write_namespace_code)



    def _trace_execution(self, frame, event, arg):
        if frame.f_code.co_filename != self.program_executable_path:
            return None
        if event == "line":
            lineno = frame.f_lineno
            key = f"{frame.f_code.co_name}:{lineno}"
            count = self._trace_line_counts.get(key, 0) + 1
            self._trace_line_counts[key] = count
            if count <= 3:
                line = linecache.getline(self.program_executable_path, lineno).strip()
                with open(self.trace_file_path, "a+") as handle:
                    handle.write(f"<p>{lineno}: [{frame.f_code.co_name}] <code>{line}</code></p>\n")
        return self._trace_execution

    def _describe_namespace(self, values):
        excluded = {"analysis_data_to_save", "serializable_data", "result_to_save", "result_file_handle"}

        def key_label(key):
            return key if isinstance(key, (str, int, float, bool)) or key is None else repr(key)

        def describe(value, depth=0):
            detail = {"type": type(value).__name__}
            if isinstance(getattr(value, "shape", None), (tuple, list)):
                detail["shape"] = list(value.shape)
            elif isinstance(value, dict):
                detail["keys"] = [key_label(key) for key in list(value)[:30]]
                detail["key_types"] = sorted({type(key).__name__ for key in list(value)[:30]})
                if depth < 2:
                    detail["fields"] = [{"key": key_label(key), "key_type": type(key).__name__,
                                         **describe(item, depth + 1)}
                                        for key, item in list(value.items())[:8]]
            elif isinstance(value, (list, tuple)):
                detail["length"] = len(value)
                detail["item_types"] = sorted({type(item).__name__ for item in value[:3]})
                if depth < 2:
                    detail["items"] = [describe(item, depth + 1) for item in value[:3]]
            return detail

        return {key: describe(value) for key, value in list(values.items())
                if not key.startswith("_") and key not in excluded
                and not callable(value) and type(value).__name__ != "module"}

    def _describe_failed_expressions(self, frame, lineno):
        values = {**frame.f_globals, **frame.f_locals}

        def resolve(node):
            if isinstance(node, ast.Name):
                return values[node.id]
            if isinstance(node, ast.Subscript):
                container = resolve(node.value)
                if type(container) not in (dict, list, tuple):
                    raise ValueError("Unsupported container")
                return container[ast.literal_eval(node.slice)]
            raise ValueError("Unsupported expression")

        try:
            tree = ast.parse("".join(linecache.getlines(frame.f_code.co_filename)))
        except SyntaxError:
            return {}
        samples = {}
        for node in ast.walk(tree):
            if isinstance(node, (ast.Name, ast.Subscript)) and node.lineno <= lineno <= node.end_lineno:
                try:
                    samples[ast.unparse(node)] = resolve(node)
                except (KeyError, IndexError, TypeError, ValueError):
                    continue
                if len(samples) >= 12:
                    break
        return self._describe_namespace(samples)

    def _execute_file(self):
        self._last_exec_namespace = None
        self._last_execution_exception = None
        self._last_execution_context = {}
        self._execution_observations = []
        self._execution_localizations = []
        self.tracing_started = False
        self.namespace_line = sys.maxsize

        # Clear linecache to ensure the correct file content is read
        linecache.clearcache()
        
        # Keep a reference to the original trace function
        original_trace = sys.gettrace()
        self._trace_line_counts = {}
        sys.settrace(self._trace_execution)

        signal.signal(signal.SIGALRM, timeout_handler)
        try:
            signal.alarm(200)
            initial = dict(self.namespace)
            initial["analysis_data"] = copy.deepcopy(initial.get("analysis_data", {}))
            import hashlib
            import pickle
            if not hasattr(self, "_tool_call_cache"):
                self._tool_call_cache = {}

            def cached_tool(name, tool):
                def call(*args, **kwargs):
                    cache = self._tool_call_cache
                    try:
                        key = hashlib.sha256(pickle.dumps((name, args, sorted(kwargs.items())), protocol=5)).digest()
                    except (TypeError, ValueError, pickle.PickleError):
                        key = None
                    if key is not None and key in cache:
                        with open(self.trace_file_path, "a") as handle:
                            handle.write(f"<p>Reused successful {name} result from an earlier attempt in this PA round.</p>")
                        result = copy.deepcopy(cache[key])
                    else:
                        result = tool(*args, **kwargs)
                        if key is not None and result is not None and not (isinstance(result, (dict, list, tuple)) and not result):
                            if len(cache) >= 32:
                                cache.pop(next(iter(cache)))
                            cache[key] = copy.deepcopy(result)
                    self._record_localization(name, args, kwargs, result)
                    return result
                return call

            for name in ("find_obj", "inspect_images", "get_object_3d_position", "get_object_point_cloud", "situated_orientation_grounding"):
                if callable(initial.get(name)):
                    initial[name] = cached_tool(name, initial[name])
            inspect_tool = initial.get("inspect_images")

            def inspect_and_record(*args, **kwargs):
                result = inspect_tool(*args, **kwargs)
                request = kwargs.get("request", args[1] if len(args) > 1 else "")
                self._execution_observations.append({"request": request, **copy.deepcopy(result)})
                return result

            def export_evidence(data):
                for observation in self._execution_observations:
                    index = 1
                    while f"visual_inspection_{index}" in data:
                        index += 1
                    data[f"visual_inspection_{index}"] = observation
                if self._execution_localizations:
                    index = 1
                    while f"localization_evidence_{index}" in data:
                        index += 1
                    data[f"localization_evidence_{index}"] = copy.deepcopy(self._execution_localizations)
                return self._compact_evidence(data)

            if callable(inspect_tool):
                initial["inspect_images"] = inspect_and_record
            initial["_mssr_compact_evidence"] = export_evidence
            exec_ns = runpy.run_path(self.program_executable_path, init_globals=initial)
            signal.alarm(0)
            self._last_exec_namespace = exec_ns
        except Exception as exc:
            self._last_execution_exception = exc
            if getattr(exc, "quota_exhausted", False):
                raise
            tb = exc.__traceback__
            while tb is not None:
                if tb.tb_frame.f_code.co_filename == self.program_executable_path:
                    values = tb.tb_frame.f_globals
                    self._last_execution_context = self._describe_namespace({**values, **tb.tb_frame.f_locals})
                    self._last_execution_context["failing_expressions"] = self._describe_failed_expressions(tb.tb_frame, tb.tb_lineno)
                    if values.get("_mssr_geometry_ready"):
                        for key in ("extrinsics", "intrinsics", "depth_maps", "world_points", "ground_info", "ground_normal", "ground_centroid", "_mssr_geometry_ready"):
                            self.namespace[key] = values[key]
                tb = tb.tb_next
            return traceback.format_exc()
        finally:
            signal.alarm(0)
            sys.settrace(original_trace)
        return

    def _record_localization(self, name, args, kwargs, result):
        def argument(index, key):
            return kwargs.get(key, args[index] if len(args) > index else None)

        if name == "find_obj":
            original = self.namespace.get("images", [])
            supplied = argument(0, "images")
            if not isinstance(supplied, (list, tuple)) or not isinstance(result, dict):
                return
            indices = [next((i for i, image in enumerate(original) if image is selected), None) for selected in supplied]
            selections = {description: indices[index] for description, index in result.items()
                          if type(index) is int and 0 <= index < len(indices) and indices[index] is not None}
            if not hasattr(self, "_object_view_selections"):
                self._object_view_selections = {}
            self._object_view_selections.update(selections)
            self._execution_localizations.append({"tool": name, "selected_original_image_indices": selections})
        elif name in ("get_object_3d_position", "get_object_point_cloud"):
            description = argument(5, "object_description")
            image_id = argument(4, "image_id")
            record = {"tool": name, "object_description": description, "image_index": image_id,
                      "figure_number": int(image_id) + 1 if hasattr(image_id, "__index__") else None,
                      "localized": result is not None}
            modules = getattr(getattr(self, "modules_list", None), "modules_dict", {})
            locator = modules.get("loc") if isinstance(modules, dict) else None
            verification = getattr(locator, "_last_verification", None)
            if result is None and isinstance(verification, dict) and verification.get("image") is argument(0, "image") and verification.get("object_description") == description:
                record["visibility"] = verification["visibility"]
                record["visual_evidence"] = verification["reason"]
                if verification["visibility"] == "reflection":
                    record["unavailable_reason"] = "Only a reflected instance was verified. Its reconstructed image points are not a measured physical object location. Obtain a direct view or reason from explicit mirror geometry and visual observations."
            selections = getattr(self, "_object_view_selections", {})
            if description in selections:
                record["find_obj_selected_image_index"] = selections[description]
                if selections[description] != image_id:
                    record["view_check"] = "Localization used a different view from find_obj. Verify the same named instance is visible there; a reference camera is not automatically a target localization view. Distinct views are required for per-frame motion measurements."
            self._execution_localizations.append(record)
        elif name == "situated_orientation_grounding":
            record = {"tool": name, "orientation_description": argument(7, "orientation_description"),
                      "requested_image_index": argument(8, "image_id"), "grounded": result is not None}
            if isinstance(result, dict):
                record["measurement"] = self._compact_evidence(result)
            self._execution_localizations.append(record)

    def _capture_snapshot(self):
        """Merge the last execution namespace into self.namespace for state preservation."""
        if not hasattr(self, '_last_exec_namespace') or self._last_exec_namespace is None:
            return
        EXCLUDE = {'__builtins__', '__name__', '__doc__', '__loader__',
                    '__spec__', '__package__', '__cached__', '__file__',
                    'inspect_images', '_mssr_compact_evidence', 'find_obj',
                    'get_object_3d_position', 'get_object_point_cloud', 'situated_orientation_grounding'}
        for k, v in self._last_exec_namespace.items():
            if k not in EXCLUDE and not k.startswith('__'):
                self.namespace[k] = v

    # ============= ITERATIVE TWO-AGENT PIPELINE =============

    def _save_question_results(self, combined_result, question_results_path):
        """Save combined results for a single question."""
        results_file = os.path.join(question_results_path, "combined_results.json")

        with open(results_file, "w") as f:
            json.dump(combined_result, f, indent=2, default=str)

        # Also save a simplified question result for easier viewing
        question_result_file = os.path.join(question_results_path, "question_result.json")
        simplified_result = {
            'question_id': combined_result['question_id'],
            'question': combined_result['question']['question'],
            'ground_truth': combined_result['ground_truth'],
            'predicted_answer': combined_result['final_answer'],
            'is_correct': combined_result['is_correct'],
            'question_type': combined_result['question_type'],
            'execution_successful': combined_result['data_collection_result']['execution_successful'],
            'answer_generated': combined_result['final_answer'] is not None,
            'execution_errors': combined_result.get('execution_errors', []),
        }

        with open(question_result_file, "w") as f:
            json.dump(simplified_result, f, indent=2)

    def _normalize_evidence_writes(self, code):
        changes = []
        retained = getattr(self, "namespace", {})
        geometry_names = {name for name in ("ground_normal", "ground_centroid", "ground_info", "extrinsics", "intrinsics", "depth_maps", "world_points") if name in retained}
        try:
            parsed = ast.parse(code)
        except SyntaxError:
            return code, changes
        write_nodes = set()
        for node in ast.walk(parsed):
            targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target] if isinstance(node, (ast.AugAssign, ast.AnnAssign)) else []
            for target in targets:
                write_nodes.update(id(child) for child in ast.walk(target))
        class NormalizeWrites(ast.NodeTransformer):
            def visit_ImportFrom(self, node):
                if node.level or node.module != "tools" or not all(callable(retained.get(alias.name)) for alias in node.names):
                    return node
                replacements = [ast.copy_location(ast.Assign(targets=[ast.Name(id=alias.asname, ctx=ast.Store())],
                                                              value=ast.Name(id=alias.name, ctx=ast.Load())), node)
                                for alias in node.names if alias.asname and alias.asname != alias.name]
                changes.append({"line": node.lineno, "target": ast.unparse(node),
                                "operation": "use preloaded tool callables instead of importing a nonexistent tools module"})
                return replacements or ast.copy_location(ast.Pass(), node)

            def visit_Subscript(self, node):
                self.generic_visit(node)
                if id(node) in write_nodes or not isinstance(node.ctx, ast.Load) or not isinstance(node.value, ast.Name) or node.value.id != "analysis_data":
                    return node
                if not isinstance(node.slice, ast.Constant) or node.slice.value not in geometry_names:
                    return node
                name = node.slice.value
                changes.append({"line": node.lineno, "target": ast.unparse(node), "operation": "reuse retained geometry variable when absent from curated evidence"})
                return ast.copy_location(ast.IfExp(test=ast.Compare(left=ast.Constant(name), ops=[ast.In()], comparators=[ast.Name(id="analysis_data", ctx=ast.Load())]),
                                                   body=node, orelse=ast.Name(id=name, ctx=ast.Load())), node)

            def visit_Call(self, node):
                self.generic_visit(node)
                if not isinstance(node.func, ast.Attribute) or node.func.attr not in ("update", "setdefault"):
                    return node
                target = node.func.value
                path = []
                while isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Constant) and isinstance(target.slice.value, str):
                    path.append(target.slice)
                    target = target.value
                if not isinstance(target, ast.Name) or target.id != "analysis_data" or not path:
                    return node
                original = ast.unparse(node.func.value)
                base = ast.Name(id="analysis_data", ctx=ast.Load())
                for key in reversed(path):
                    base = ast.Call(func=ast.Attribute(value=base, attr="setdefault", ctx=ast.Load()),
                                    args=[key, ast.Dict(keys=[], values=[])], keywords=[])
                node.func.value = base
                changes.append({"line": node.lineno, "target": original, "operation": "create missing evidence groups before update"})
                return node

            def visit_Assign(self, node):
                self.generic_visit(node)
                for index, target in enumerate(node.targets):
                    original = target
                    path = []
                    while isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Constant) and isinstance(target.slice.value, str):
                        path.append(target.slice)
                        target = target.value
                    if not isinstance(target, ast.Name) or target.id != "analysis_data" or len(path) < 2:
                        continue
                    path.reverse()
                    base = ast.Name(id="analysis_data", ctx=ast.Load())
                    for key in path[:-1]:
                        base = ast.Call(func=ast.Attribute(value=base, attr="setdefault", ctx=ast.Load()),
                                        args=[key, ast.Dict(keys=[], values=[])], keywords=[])
                    node.targets[index] = ast.Subscript(value=base, slice=path[-1], ctx=ast.Store())
                    changes.append({"line": node.lineno, "target": ast.unparse(original), "operation": "create missing evidence groups before write"})
                return node
        try:
            tree = NormalizeWrites().visit(parsed)
        except SyntaxError:
            return code, changes
        return (ast.unparse(ast.fix_missing_locations(tree)), changes) if changes else (code, changes)

    def _compact_evidence(self, data):
        def omitted(value):
            return {"status": "RAW_DATA_OMITTED", "type": type(value).__name__,
                    "element_count": len(value) if hasattr(value, "__len__") else None,
                    "reason": "Raw data exceeds the reasoning context budget. Ask PA to compute the required relationship from its retained computational variables; this summary is not a measurement or an object count."}
        def compact(value):
            if isinstance(value, dict):
                if len(value) > 128:
                    return omitted(value)
                primitive_keys = all(isinstance(key, (str, int, float, bool)) or key is None for key in value)
                encoded_keys = [key if isinstance(key, str) else json.dumps(key) for key in value] if primitive_keys else []
                if not primitive_keys or len(set(encoded_keys)) != len(value):
                    return {"mapping_entries": [{"key": compact(key), "key_type": type(key).__name__,
                                                 "value": compact(item)} for key, item in value.items()]}
                return {key: compact(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                if len(value) > 128:
                    return omitted(value)
                return [compact(item) for item in value]
            if isinstance(value, str) and len(value) > 8000:
                return omitted(value)
            if hasattr(value, "tolist"):
                return compact(value.tolist())
            return value
        result = compact(data)
        sizes = {key: len(json.dumps(value, default=str)) for key, value in result.items()}
        for key in sorted(sizes, key=sizes.get, reverse=True):
            if len(json.dumps(result, default=str)) <= 60000:
                break
            result[key] = omitted(data[key])
        return result

    def execute_iterative_pipeline(
        self, question, program_agent, analysis_agent, images_folder_path,
        question_results_path, max_iterations=5,
    ):
        """Execute the iterative two-agent pipeline for a single question.

        The Perception Agent (PA) collects data, then the Reasoning Agent (RA)
        curates the information set and either decides on an answer or requests
        more data. This loop repeats until RA decides or max iterations are hit.

        Args:
            question: Question data dict
            program_agent: ProgramAgent instance
            analysis_agent: AnalysisAgent instance
            images_folder_path: Path to images
            question_results_path: Path to save results for this question
            max_iterations: Maximum number of PA-RA iterations

        Returns:
            dict with combined results
        """
        from prompts.modules import PERCEPTION_CAPABILITIES
        from prompts.data_collection_prompt import (
            DATA_COLLECTION_PROMPT_INITIAL,
            DATA_COLLECTION_PROMPT_TARGETED,
        )

        os.makedirs(question_results_path, exist_ok=True)

        # Preprocess images once
        images = self._preprocess_images_for_consistency(
            question["image_paths"], images_folder_path
        )
        self.namespace.update({"images": images})

        analysis_data = {}
        native_analysis_data = {}
        all_program_codes = []
        iteration_log = []
        final_answer = None
        execution_successful = False
        start_time = time.monotonic()
        request_text = ""
        error_info = None
        self.namespace["analysis_data"] = {}
        self._last_exec_namespace = None
        self.execution_errors = []
        self.program_normalizations = []
        self._object_view_selections = {}
        self.namespace.pop("_mssr_geometry_ready", None)

        for iteration in range(max_iterations):
            iter_results_path = os.path.join(question_results_path, f"iteration_{iteration}")
            os.makedirs(iter_results_path, exist_ok=True)
            print(f"PA-RA cycle {iteration + 1}/{max_iterations}")
            if iteration == 0:
                program, output = program_agent(question, DATA_COLLECTION_PROMPT_INITIAL,
                                                images_folder_path=images_folder_path)
            else:
                runtime_request = request_text + "\n\nRetained Python variables (types, shapes and available keys; not measurement values):\n" + json.dumps(self._describe_namespace(self.namespace), default=str)
                program, output = program_agent.generate_targeted(
                    question, DATA_COLLECTION_PROMPT_TARGETED, runtime_request,
                    analysis_agent._format_data_dict(analysis_data), images_folder_path=images_folder_path)
            generation = program_agent.programs[-1] if program_agent.programs else {}
            with open(os.path.join(iter_results_path, "pa_generation.json"), "w") as handle:
                json.dump({"output": output, "programs": program,
                           "generation_attempts": generation.get("generation_attempts", []),
                           "model_name": generation.get("model_name")}, handle, indent=2)
            program_code = program[0] if program else ""
            if not program_code:
                execution_successful = False
                error_info = "No program generated"
                iteration_log.append({"iteration": iteration, "type": "error", "pa_error": error_info})
                break
            exec_result = self._execute_pa_program(program_code, question, images_folder_path,
                                                   iter_results_path, iteration,
                                                   program_data=program_agent.programs[-1])
            execution_successful = exec_result["execution_successful"]
            if not execution_successful:
                error_info = exec_result.get("error_info")
                iteration_log.append({"iteration": iteration, "type": "error", "pa_error": error_info})
                break
            self._capture_snapshot()
            executed_code = exec_result["program_code"]
            all_program_codes.append(executed_code)
            program_agent.programs[-1]["executed_code"] = executed_code
            executed_data = (self._last_exec_namespace or {}).get("analysis_data", exec_result.get("analysis_data", {}))
            native_analysis_data.update(executed_data)
            analysis_data = self._compact_evidence(native_analysis_data)
            before = dict(analysis_data)
            ra_result = analysis_agent.curate_and_decide(
                question, "\n\n".join(all_program_codes), PERCEPTION_CAPABILITIES,
                analysis_agent._format_data_dict(analysis_data), iteration=iteration,
                force_decide=iteration == max_iterations - 1)
            analysis_data = {k: before[k] for k in ra_result["keep_keys"]}
            native_analysis_data = {k: native_analysis_data[k] for k in ra_result["keep_keys"]}
            self.namespace["analysis_data"] = dict(native_analysis_data)
            ra_result["curated_set"] = analysis_agent._format_data_dict(analysis_data)
            iteration_log.append({"iteration": iteration, "type": ra_result["type"],
                                  "answer": None, "request_text": ra_result["request_text"],
                                  "num_items_before": len(before), "num_items_after": len(analysis_data),
                                  "keep_keys": ra_result["keep_keys"],
                                  "validation_errors": ra_result.get("validation_errors", []),
                                  "curation_failed": ra_result.get("curation_failed", False),
                                  "curated_set": ra_result["curated_set"]})
            self._save_iteration_results(iter_results_path, iteration, exec_result, ra_result, analysis_data)
            if ra_result["type"] == "decide":
                break
            request_text = ra_result["request_text"]
        final_answer, final_output = analysis_agent.answer_curated(question, analysis_data)
        with open(os.path.join(question_results_path, "final_reasoning.json"), "w") as handle:
            json.dump({"question_id": question["id"], "information_set": analysis_data,
                       "answer": final_answer, "output": final_output}, handle, indent=2, default=str)

        # Calculate correctness
        is_correct = False
        if final_answer and 'answer' in question:
            is_correct = str(question['answer']).lower() == str(final_answer).lower()

        combined_result = {
            "question_id": question["id"],
            "question": question,
            "final_answer": final_answer,
            "is_correct": is_correct,
            "ground_truth": question.get('answer', ''),
            "question_type": question.get('question_type', 'Unknown'),
            "success": execution_successful and final_answer is not None,
            "answer_generated": final_answer is not None,
            "execution_errors": self.execution_errors,
            "program_normalizations": self.program_normalizations,
            "iteration_log": iteration_log,
            "num_iterations": sum(x["type"] in ("request", "decide") for x in iteration_log),
            "elapsed_s": time.monotonic() - start_time,
            "all_program_codes": all_program_codes,
            "final_analysis_data": analysis_data,
            "data_collection_result": {
                "analysis_data": analysis_data,
                "execution_successful": execution_successful,
                "error_info": error_info,
                "program_code": "\n\n".join(all_program_codes),
            },
        }

        # Save combined results
        self._save_question_results(combined_result, question_results_path)
        return combined_result

    def _execute_pa_program(
        self, program_code, question, images_folder_path,
        results_path, iteration, program_data=None, error_count=0,
    ):
        """Execute a perception agent's program with error recovery.

        For iteration 0, includes preprocessing (VGGT, ground plane detection).
        For subsequent iterations, skips preprocessing (uses snapshot).
        """
        self.modules_list.vqa_call_count = 0
        self.modules_list.find_obj_call_count = 0
        if error_count == 0:
            self._tool_call_cache = {}
        try:
            tokens = tokenize.generate_tokens(io.StringIO(program_code).readline)
            program_code = tokenize.untokenize(token for token in tokens if token.type != tokenize.COMMENT)
        except (tokenize.TokenError, IndentationError):
            pass
        program_code, normalizations = self._normalize_evidence_writes(program_code)
        if normalizations:
            if not hasattr(self, "program_normalizations"):
                self.program_normalizations = []
            self.program_normalizations.extend({"iteration": iteration, "attempt": error_count + 1, **change} for change in normalizations)

        self.trace_file_path = os.path.join(results_path, "trace.html")
        self.program_executable_path = os.path.join(results_path, "executable_program.py")
        self.result_file = os.path.join(results_path, "result.json")
        if os.path.exists(self.result_file):
            os.remove(self.result_file)

        # Initialize trace file
        with open(self.trace_file_path, "w+") as f:
            f.write(f"<h1>Iteration {iteration} - Data Collection</h1>")
            f.write(f"<h2>Question: {question['question']}</h2>")
            for i, image_path in enumerate(question["image_paths"]):
                image = Image.open(os.path.join(images_folder_path, image_path))
                image.thumbnail((400, 400), Image.Resampling.LANCZOS)
                rgb_image = image.convert("RGB")
                image_io = io.BytesIO()
                rgb_image.save(image_io, format="PNG")
                image_bytes = base64.b64encode(image_io.getvalue()).decode("ascii")
                f.write(f"<h3>Image {i+1}</h3>\n")
                f.write(f"<img src='data:image/jpeg;base64,{image_bytes}'>\n")

        self.modules_list.set_trace_path(self.trace_file_path)

        # Build the executable file
        with open(self.program_executable_path, "w+") as file:
            file.write("import math\n")
            file.write("import numpy as np\n")

            if iteration == 0 and not self.namespace.get("_mssr_geometry_ready", False):
                # First iteration: include preprocessing
                file.write("""
# PREPROCESSING CODE STARTS HERE
extrinsics, intrinsics, depth_maps, world_points = get_geo_info(images)
ground_info = ground_plane_detection(images)
if ground_info is None:
    raise RuntimeError("Ground plane detection returned no valid plane")
ground_normal = ground_info["ground_normal"]
ground_centroid = ground_info["ground_centroid"]
_mssr_geometry_ready = True

""")

            file.write(f"\n# PROGRAM (iteration {iteration})\n")
            file.write(program_code + "\n\n")

            # Save analysis_data to JSON
            file.write(f"""
# SAVE ANALYSIS DATA
import json

analysis_data_to_save = globals().get('analysis_data', {{}})
if isinstance(analysis_data_to_save, dict):
    serializable_data = _mssr_compact_evidence(analysis_data_to_save)
else:
    serializable_data = {{"error": "analysis_data is not a dictionary", "raw": str(analysis_data_to_save)}}

result_to_save = {{
    "analysis_data": serializable_data,
    "execution_successful": True
}}

with open("{self.result_file}", "w+") as result_file_handle:
    json.dump(result_to_save, result_file_handle, indent=2, default=lambda value: value.tolist() if hasattr(value, "tolist") else str(value))
""")

        # Execute
        error = self._execute_file()

        attempt_record = {"attempt": error_count + 1, "iteration": iteration,
                          "normalizations": normalizations,
                          "trace_line_counts": getattr(self, "_trace_line_counts", {}),
                          "program_code": program_code, "error": str(error) if error else None,
                          "runtime_context": getattr(self, "_last_execution_context", {})}
        with open(os.path.join(results_path, f"attempt_{error_count + 1}.json"), "w") as handle:
            json.dump(attempt_record, handle, indent=2)
        with open(self.trace_file_path) as source, open(os.path.join(results_path, f"trace_attempt_{error_count + 1}.html"), "w") as target:
            target.write(source.read())
        if error:
            if not hasattr(self, "execution_errors"):
                self.execution_errors = []
            self.execution_errors.append({"iteration": iteration, "attempt": error_count + 1,
                                          "error": str(error)})
            from torch import OutOfMemoryError
            if isinstance(getattr(self, "_last_execution_exception", None), OutOfMemoryError):
                raise self._last_execution_exception
            if isinstance(getattr(self, "_last_execution_exception", None), (ModelRequestError, TimeoutException)):
                return {"analysis_data": {}, "execution_successful": False, "error_info": str(error)}

        if error and error_count < 5:
            print(f"Execution error (attempt {error_count + 1}): {error}")
            if program_data:
                corrected = self.correct_program_error(program_data, error, question)
                new_code = corrected["program"]
                if isinstance(new_code, list):
                    new_code = new_code[0] if new_code else ""
                if not new_code.strip():
                    return {"analysis_data": {}, "execution_successful": False,
                            "error_info": "Code repair returned no program"}
                if os.path.exists(self.trace_file_path):
                    os.remove(self.trace_file_path)
                return self._execute_pa_program(
                    new_code, question, images_folder_path,
                    results_path, iteration, corrected, error_count + 1,
                )

            return {
                "analysis_data": {},
                "execution_successful": False,
                "error_info": str(error),
            }

        if error and error_count >= 5:
            return {
                "analysis_data": {},
                "execution_successful": False,
                "error_info": f"Max retries reached: {error}",
            }

        # Load results
        try:
            assert os.path.exists(self.result_file), "Result file was not created"
            with open(self.result_file, "r") as f:
                saved_result = json.load(f)
            return {
                "analysis_data": saved_result.get("analysis_data", {}),
                "program_code": program_code,
                "execution_successful": saved_result.get("execution_successful", True),
                "error_info": None,
            }
        except Exception as e:
            return {
                "analysis_data": {},
                "execution_successful": False,
                "error_info": str(e),
            }

    def _save_iteration_results(self, iter_path, iteration, exec_result, ra_result, analysis_data):
        """Save per-iteration results."""
        result = {
            "iteration": iteration,
            "execution_successful": exec_result.get("execution_successful", False),
            "analysis_data_snapshot": exec_result.get("analysis_data", {}),
            "ra_decision_type": ra_result["type"],
            "ra_answer": ra_result.get("answer"),
            "ra_request": ra_result.get("request_text"),
            "ra_full_output": ra_result.get("full_output", ""),
            "cumulative_analysis_data": analysis_data,
        }
        with open(os.path.join(iter_path, "iteration_result.json"), "w") as f:
            json.dump(result, f, indent=2, default=str)
