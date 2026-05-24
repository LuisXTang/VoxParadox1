import argparse
import itertools
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
from tqdm import tqdm
from peft import PeftModel
from huggingface_hub import snapshot_download
from huggingface_hub.errors import HFValidationError

import llava
from llava import conversation as conversation_lib
from llava.utils import distributed as dist


# ------------------------ helpers ------------------------

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "1"):
        return True
    if v.lower() in ("no", "false", "f", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected (true/false).")

def resolve_model_base(model_base: str) -> str:
    if os.path.isdir(model_base):
        return os.path.abspath(model_base)
    try:
        return snapshot_download(model_base)
    except HFValidationError:
        if os.path.exists(model_base):
            return os.path.abspath(model_base)
        raise

def ensure_dir(p: str) -> str:
    os.makedirs(p, exist_ok=True)
    return p

def load_json_list(path: str) -> List[Dict[str, Any]]:
    with open(path, "r") as f:
        obj = json.load(f)
    assert isinstance(obj, list), f"Expected a JSON list at {path}"
    return obj

def load_processed_example_ids(jsonl_path: str) -> set:
    """
    Resume based on example_id (dataset 'id').
    """
    if not os.path.exists(jsonl_path):
        return set()
    s = set()
    with open(jsonl_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                j = json.loads(line)
                exid = j.get("example_id", None)
                if exid is not None:
                    s.add(str(exid))
            except Exception:
                pass
    return s

def parse_gt_letter_and_text(gt_value: str) -> Tuple[Optional[str], Optional[str]]:
    """
    gt_value like: "(C): Elderly adult."
    """
    if not gt_value:
        return None, None
    m = re.search(r"\(([A-Z])\)\s*:\s*(.*)$", gt_value.strip())
    if m:
        return m.group(1), m.group(2).strip()
    m2 = re.search(r"\(([A-Z])\)", gt_value.strip())
    return (m2.group(1) if m2 else None), None

def get_core_model(m):
    return m.get_base_model() if hasattr(m, "get_base_model") else m


# ------------------------ main ------------------------

def main():
    probe_root = 'probing_output_vp'
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--model-base", "-m",
        type=str,
        required=True,
        help="Local checkpoint dir or HuggingFace model id (e.g. 'nvidia/audio-flamingo-3').",
    )
    ap.add_argument(
        "--data-json",
        type=str,
        required=True,
        help="Path to a dataset JSON in the public schema "
             "(id, audio_path, question, choice_a..d).",
    )

    # run selection
    ap.add_argument("--task", type=str, default="all",
                    help="Task name to run, or 'all' to run all tasks in the JSON.")
    ap.add_argument("--task-field", type=str, default="task")

    # output (preds/labels/txt)
    ap.add_argument("--output-dir", type=str, default=f"{probe_root}/paralinguistic_probe_eval")

    # generation
    ap.add_argument("--conv-mode", "-c", type=str, default="auto")
    ap.add_argument("--think-mode", type=str2bool, default=False)

    # probing: IMPORTANT - these are fed into llava.load (no attribute hacking for paths)
    ap.add_argument("--probing", type=str2bool, default=True)
    ap.add_argument("--probe_save_dir", type=str, default=f"{probe_root}/probing_tensors",
                    help="Where probe saver dumps tensors (required).")
    ap.add_argument("--probe_run_id", type=str, default=None,
                    help="Run id prefix; script will append _<task> to avoid collisions.")

    # optional: mid args (keep if your loader needs them)
    ap.add_argument("--expose-layers", type=str, default=None)
    ap.add_argument("--pclm_exclude_final", type=str2bool, default=False)
    ap.add_argument("--use_sound_pclm", type=str2bool, default=False)

    # probing behavior knobs (these are safe to set on config)
    # ap.add_argument("--probe_save_all_layers", type=str2bool, default=True)
    # ap.add_argument("--probe_llm_include_embedding", type=str2bool, default=True)
    # ap.add_argument("--probe_keep_first_sound_only", type=str2bool, default=True)

    # whether to reload model per task (clean separation of probe dumps)
    ap.add_argument("--reload_per_task", type=str2bool, default=True)

    args = ap.parse_args()

    # distributed init (works for torchrun and single GPU)
    dist.init()

    ddp_active = ("RANK" in os.environ) and ("WORLD_SIZE" in os.environ)

    if ddp_active:
        local_rank = dist.local_rank()
        torch.cuda.set_device(local_rank)
        devices = [local_rank]   # one GPU per process
    else:
        torch.cuda.set_device(0)
        devices = [0]            # plain python must be single-GPU

    conversation_lib.default_conversation = conversation_lib.conv_templates[args.conv_mode].copy()

    # dataset
    items = load_json_list(args.data_json)
    by_task: Dict[str, List[Dict[str, Any]]] = {}
    for ex in items:
        t = ex.get(args.task_field, None)
        if t is None:
            continue
        by_task.setdefault(str(t), []).append(ex)

    if args.task == "all":
        tasks_to_run = sorted(by_task.keys())
    else:
        if args.task not in by_task:
            raise ValueError(f"Task '{args.task}' not found. Available: {sorted(by_task.keys())}")
        tasks_to_run = [args.task]

    if (not args.reload_per_task) and (len(tasks_to_run) > 1):
        raise ValueError("Set --reload_per_task true when running multiple tasks so probe tensors go into per-task folders.")

    # run id
    base_run_id = args.probe_run_id or f"probe_{int(time.time())}"

    # normalize expose layers
    expose_layers = None
    if args.expose_layers and args.expose_layers.strip():
        expose_layers = [x.strip() for x in args.expose_layers.split(",") if x.strip()]

    # ensure dirs
    ensure_dir(args.output_dir)
    ensure_dir(args.probe_save_dir)

    # helper to load model
    def load_model_for_task(task_name: str):
        task_probe_dir = ensure_dir(os.path.join(args.probe_save_dir, task_name))
        model_path = resolve_model_base(args.model_base)
        model_think = os.path.join(model_path, "stage35")

        model = llava.load(
            model_path,
            devices=devices,
            expose_layers=expose_layers,
            use_sound_pclm=args.use_sound_pclm,
            pclm_exclude_final=args.pclm_exclude_final,
            probing=args.probing,
            probe_save_dir=task_probe_dir,
            probe_run_id=f"{base_run_id}_{task_name}",
        )

        if args.think_mode:
            model = PeftModel.from_pretrained(
                model,
                model_think,
                device_map="auto",
                torch_dtype=torch.float16,
            )
        model = model.to("cuda")

        core = get_core_model(model)

        # safe config knobs (behavior only)
        if hasattr(core, "config"):
            core.config.probing = bool(args.probing)
            # core.config.probe_save_all_layers = bool(args.probe_save_all_layers)
            # core.config.probe_llm_include_embedding = bool(args.probe_llm_include_embedding)
            # core.config.probe_keep_first_sound_only = bool(args.probe_keep_first_sound_only)

        gen_cfg = model.default_generation_config
        generation_config = {"max_new_tokens": 32, "do_sample": False}
        gen_cfg.update(**generation_config)

        return model, core, gen_cfg

    # optionally load once
    model = core = gen_cfg = None
    if not args.reload_per_task:
        # single model instance; run_id will be base_run_id_all
        model_path = resolve_model_base(args.model_base)
        model_think = os.path.join(model_path, "stage35")
        model = llava.load(
            model_path,
            devices=devices,
            expose_layers=expose_layers,
            use_sound_pclm=args.use_sound_pclm,
            pclm_exclude_final=args.pclm_exclude_final,
            probing=args.probing,
            probe_save_dir=args.probe_save_dir,
            probe_run_id=f"{base_run_id}_ALL",
        )
        if args.think_mode:
            model = PeftModel.from_pretrained(model, model_think, device_map="auto", torch_dtype=torch.float16)
        model = model.to("cuda")
        core = get_core_model(model)
        if hasattr(core, "config"):
            core.config.probing = bool(args.probing)
            # core.config.probe_save_all_layers = bool(args.probe_save_all_layers)
            # core.config.probe_llm_include_embedding = bool(args.probe_llm_include_embedding)
            # core.config.probe_keep_first_sound_only = bool(args.probe_keep_first_sound_only)

        gen_cfg = model.default_generation_config
        generation_config = {"max_new_tokens": 32, "do_sample": False}
        gen_cfg.update(**generation_config)

    # run each task
    for task_name in tasks_to_run:
        task_out = ensure_dir(os.path.join(args.output_dir, task_name))
        outputs_jsonl = os.path.join(task_out, "outputs.jsonl")

        # resume
        processed = load_processed_example_ids(outputs_jsonl)

        # load model per task if requested
        if args.reload_per_task:
            model, core, gen_cfg = load_model_for_task(task_name)

        # shard data
        instances = by_task[task_name]
        instances = instances[dist.rank() :: dist.size()]

        # buffered outputs for periodic gather+write
        buffer_out = []

        for ex in tqdm(instances, disable=not dist.is_main()):
            exid = str(ex["id"])
            if exid in processed:
                continue

            sound_path = ex["sound"]
            question = ex["conversations"][0]["value"]
            gt_value = ex["conversations"][1]["value"]
            gt_letter, gt_text = parse_gt_letter_and_text(gt_value)

            # THE important per-sample tag used by probe saver
            setattr(core, "_pending_example_ids", [exid])
            # setattr(model, "_pending_example_ids", [exid])

            sound = llava.Sound(sound_path)
            resp = model.generate_content([sound, question], generation_config=gen_cfg)

            buffer_out.append({
                "example_id": exid,
                "task": task_name,
                "sound": sound_path,
                "question": question,
                "gt_answer": gt_value,
                "gt_letter": gt_letter,
                "gt_text": gt_text,
                "pred": resp,
            })

            # periodic flush
            if len(buffer_out) >= 50:
                if dist.size() > 1:
                    gathered = dist.gather(buffer_out, dst=0)
                    if dist.is_main():
                        out_all = list(itertools.chain(*gathered))  # gathered: List[List[dict]]
                        with open(outputs_jsonl, "a") as f:
                            for o in out_all:
                                f.write(json.dumps(o) + "\n")
                        # optional (prevents dupes if something weird happens within a run)
                        for o in out_all:
                            processed.add(str(o["example_id"]))
                else:
                    with open(outputs_jsonl, "a") as f:
                        for o in buffer_out:
                            f.write(json.dumps(o) + "\n")
                    for o in buffer_out:
                        processed.add(str(o["example_id"]))

                buffer_out = []

        # final flush
        if dist.size() > 1:
            gathered = dist.gather(buffer_out, dst=0)
            if dist.is_main():
                out_all = list(itertools.chain(*gathered))
                with open(outputs_jsonl, "a") as f:
                    for o in out_all:
                        f.write(json.dumps(o) + "\n")
                for o in out_all:
                    processed.add(str(o["example_id"]))
        else:
            with open(outputs_jsonl, "a") as f:
                for o in buffer_out:
                    f.write(json.dumps(o) + "\n")
            for o in buffer_out:
                processed.add(str(o["example_id"]))

        # finalize probe saver for this task-run (each rank finalizes its own shards)
        if getattr(core, "_probe_saver", None) is not None:
            core._probe_saver.finalize()

        if args.reload_per_task:
            del model
            torch.cuda.empty_cache()

        if dist.is_main():
            print(f"[DONE] task={task_name}")
            print(f"  outputs: {outputs_jsonl}")
            print(f"  probe  : save_dir={args.probe_save_dir}, run_id={base_run_id}_{task_name}")

    # if single model instance used, clean up once
    if not args.reload_per_task and model is not None:
        if getattr(core, "_probe_saver", None) is not None:
            core._probe_saver.finalize()

if __name__ == "__main__":
    main()
