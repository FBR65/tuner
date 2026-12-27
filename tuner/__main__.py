"""CLI: tuner inspect | validate | plan | train | distill | chat | export | serve."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _print(data: Any) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False) if not isinstance(data, str) else data)


def cmd_inspect(args: argparse.Namespace) -> int:
    from tuner.profile import detect

    profile = detect(args.model, moe_strategy=args.moe_strategy)
    _print(profile.as_dict())
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    from tuner.data import detect_format, load_jsonl, validate

    examples = load_jsonl(args.data)
    fmt = args.fmt or detect_format(examples)
    template = None
    if args.model:
        from tuner.profile import detect

        template = detect(args.model).chat_template
    if args.chat_template:
        template = Path(args.chat_template).read_text(encoding="utf-8")

    if args.model:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model)
        encode = lambda t: tok.encode(t, add_special_tokens=False)  # noqa: E731
    else:
        encode = lambda t: list(range(len(t)))  # noqa: E731

    evals = load_jsonl(args.eval) if args.eval else None
    report = validate(examples, fmt=fmt, chat_template=template, encode=encode, eval_examples=evals)
    _print(report.as_dict())
    return 1 if report.blocked else 0


def cmd_plan(args: argparse.Namespace) -> int:
    from tuner.hardware import hardware_from_spec, inventory, plan
    from tuner.profile import detect

    profile = detect(args.model, moe_strategy=args.moe_strategy)
    hw = hardware_from_spec(json.loads(Path(args.hardware).read_text())) if args.hardware else inventory()
    est = profile.estimate(seq_len=args.seq_len)
    try:
        chosen = plan(
            est,
            hw,
            target_effective_batch=args.target_effective_batch,
            full_finetune=args.full_finetune,
            allow_int4=not args.no_int4,
        )
    except ValueError as exc:
        print(f"cannot plan: {exc}", file=sys.stderr)
        return 2
    _print(chosen.as_dict())
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from tuner.train import TrainConfig, Trainer

    cfg = TrainConfig(
        model_dir=args.model,
        data_path=args.data,
        out_dir=args.out,
        steps=args.steps,
        lr=args.lr,
        seq_len=args.seq_len,
        batch=args.batch,
        grad_accum=args.grad_accum,
        rank=args.rank,
        alpha=args.alpha,
        eval_path=args.eval,
        seed=args.seed,
        moe_targets_experts=args.moe_strategy == "all_experts",
        allow_cpu_offload=args.allow_cpu_offload,
        teacher_dir=args.teacher,
        distill_alpha=args.alpha,
        distill_temperature=args.temperature,
        target_effective_batch=args.target_effective_batch,
        save_every=args.save_every,
    )

    def emit(event: dict[str, Any]) -> None:
        print(json.dumps(event), flush=True)

    trainer = Trainer(cfg, emit=emit)
    pre = trainer.preflight()
    _print({"preflight": pre["plan"]})
    result = trainer.run()
    _print(
        {
            "steps": result.steps,
            "first_loss": result.losses[0] if result.losses else None,
            "last_loss": result.losses[-1] if result.losses else None,
            "vram_peak_gb": round(result.vram_peak_gb, 2),
            "adapter": result.adapter_dir,
        }
    )
    return 0


def cmd_distill(args: argparse.Namespace) -> int:
    from tuner.data import load_jsonl
    from tuner.distill import Teacher, TeacherConfig, build_dataset, check_budget

    cfg = TeacherConfig(
        base_url=args.base_url,
        model=args.model,
        max_cost_usd=args.max_cost,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        price_in_per_mtok=args.price_in,
        price_out_per_mtok=args.price_out,
        requires_key=not getattr(args, "no_auth", False),
    )
    rows = load_jsonl(args.prompts)
    prompts = [r.get("prompt") or r["messages"][0]["content"] for r in rows]
    teacher = Teacher(cfg, cache_path=Path(args.out).with_suffix(".cache.jsonl"))
    cost = check_budget(prompts, teacher)
    _print({"estimated_cost_usd": round(cost, 4), "examples": len(prompts)})
    report = build_dataset(prompts, teacher, args.out)
    _print(report)
    return 0 if report["failed"] == 0 else 1


def cmd_eval(args: argparse.Namespace) -> int:
    from tuner.evaluate import holdout_loss, run_eval

    keys = [k.strip() for k in args.keys.split(",")] if args.keys else None

    if args.gguf:
        from tuner.data import load_jsonl
        from tuner.gguf_eval import (
            HFCompleter,
            LlamaCppCompleter,
            compare_paths,
            references,
            render_prompts,
            write_report,
        )

        rows = load_jsonl(args.data)
        if args.limit:
            rows = rows[: args.limit]
        prompts = render_prompts(rows, args.model)
        refs = references(rows)
        n_predict = args.max_new_tokens

        path_answers: dict[str, list[str]] = {}
        hf_base = HFCompleter(args.model, max_new_tokens=n_predict)
        path_answers["base"] = [hf_base.complete(p) for p in prompts]
        hf_base.release()
        if args.adapter:
            hf_tuned = HFCompleter(args.model, adapter=args.adapter, max_new_tokens=n_predict)
            path_answers["adapter"] = [hf_tuned.complete(p) for p in prompts]
            hf_tuned.release()
        else:
            path_answers["adapter"] = path_answers["base"]
        server = LlamaCppCompleter(args.gguf, n_predict=n_predict, model=args.gguf_model)
        path_answers["gguf"] = [server.complete(p) for p in prompts]

        report = compare_paths(
            prompts,
            refs,
            base=path_answers["base"],
            adapter=path_answers["adapter"],
            gguf=path_answers["gguf"],
            keys=keys,
            tolerance=args.tolerance,
        )
        print(report.summary())
        out = write_report(report, args.out)
        print(f"report: {out}")
        return 0

    if args.loss:
        base_loss = holdout_loss(args.model, args.data, adapter=None, seq_len=args.seq_len, limit=args.limit)
        print(
            f"base holdout loss: {base_loss['loss']:.4f} "
            f"(ppl {base_loss['perplexity']:.2f}, {base_loss['tokens']} tokens)"
        )
        if args.adapter:
            tuned_loss = holdout_loss(
                args.model, args.data, adapter=args.adapter, seq_len=args.seq_len, limit=args.limit
            )
            print(
                f"tuned holdout loss: {tuned_loss['loss']:.4f} "
                f"(ppl {tuned_loss['perplexity']:.2f}, {tuned_loss['tokens']} tokens)"
            )
            print(f"delta: {tuned_loss['loss'] - base_loss['loss']:+.4f}")
        return 0

    eval_report = run_eval(
        model_dir=args.model,
        data_path=args.data,
        adapter=args.adapter,
        keys=keys,
        limit=args.limit,
    )
    print(eval_report.summary())
    out = eval_report.write(args.out)
    print(f"report: {out}")
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    from tuner.chat import ChatSession

    session = ChatSession(args.model, adapter=args.adapter, precision=args.precision)
    if args.prompt:
        print(session.ask(args.prompt, max_new_tokens=args.max_new_tokens))
        return 0
    print("tuner chat — leer = Ende", file=sys.stderr)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            break
        print(session.ask(line, max_new_tokens=args.max_new_tokens))
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from tuner.export import AdapterMeta, gguf_export
    from tuner.profile import detect

    profile = detect(args.model)
    if args.adapter:
        AdapterMeta.ensure_compatible(args.adapter, profile.base_hash)
    if args.merge:
        from tuner.export import merge_adapter_to_dir

        if not args.adapter:
            print("--merge needs --adapter", file=sys.stderr)
            return 2
        out_dir = merge_adapter_to_dir(args.model, args.adapter, args.merge)
        _print({"merged": str(out_dir)})
        return 0
    if args.gguf:
        out = gguf_export(args.model, args.gguf, args.llama_cpp)
        _print({"gguf": str(out)})
        return 0
    _print({"adapter_compatible": True, "base_hash": profile.base_hash})
    return 0


def _teacher_from_args(args: argparse.Namespace):
    from tuner.distill import Teacher, TeacherConfig

    cfg = TeacherConfig(
        base_url=args.base_url,
        model=args.teacher_model,
        max_cost_usd=args.max_cost,
        temperature=0.0,
        max_tokens=600,
        price_in_per_mtok=args.price_in,
        price_out_per_mtok=args.price_out,
        requires_key=not getattr(args, "no_auth", False),
    )
    return Teacher(cfg, cache_path=Path(args.out).with_suffix(".cache.jsonl"))


def cmd_dataset(args: argparse.Namespace) -> int:
    from tuner import dataset

    if args.source == "from-docs":
        report = dataset.from_docs(
            args.input,
            _teacher_from_args(args),
            args.out,
            questions_per_chunk=args.questions,
            judge_threshold=args.judge_threshold,
            max_cost_usd=args.max_cost,
            max_chunks=args.max_chunks,
            chunk_size=args.chunk_size,
        )
    elif args.source == "from-csv":
        report = dataset.from_csv(args.input[0], args.prompt, args.keys.split(","), args.out)
    elif args.source == "from-logs":
        report = dataset.from_logs(args.input[0], args.out)
    elif args.source == "augment":
        report = dataset.augment(
            args.input[0],
            _teacher_from_args(args),
            args.out,
            variants=args.variants,
            judge_threshold=args.judge_threshold,
            max_cost_usd=args.max_cost,
        )
    elif args.source == "split":
        result = dataset.split_dataset(args.input[0], args.out, args.eval_out, args.eval_ratio)
        _print(result)
        return 0
    else:
        raise SystemExit(f"unknown dataset source {args.source!r}")
    _print(report.as_dict())
    return 0


def cmd_hardware(args: argparse.Namespace) -> int:
    from tuner.hardware import inventory

    hw = inventory()
    _print({"devices": [d.as_dict() for d in hw.devices], "world_size": hw.world_size})
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("tuner.web:app", host=args.host, port=args.port, reload=False)
    return 0


def dataset_csv_prompt() -> str:
    return "Extrahiere die Felder als JSON.\nDaten: {fields}\nFelder: {keys}\nAntworte nur mit JSON."


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tuner", description="local auto fine-tuning for decoder LLMs")
    sub = p.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("inspect", help="detect capabilities and LoRA targets")
    i.add_argument("--model", required=True)
    i.add_argument("--moe-strategy", default="shared_attention")
    i.set_defaults(func=cmd_inspect)

    v = sub.add_parser("validate", help="check a dataset before spending a GPU hour")
    v.add_argument("--data", required=True)
    v.add_argument("--model")
    v.add_argument("--fmt", choices=["chat", "qa", "completion"])
    v.add_argument("--chat-template")
    v.add_argument("--eval")
    v.set_defaults(func=cmd_validate)

    pl = sub.add_parser("plan", help="pick strategy/precision/batch for this (or another) machine")
    pl.add_argument("--model", required=True)
    pl.add_argument("--seq-len", type=int, default=1024)
    pl.add_argument("--hardware", help="JSON spec: {gpus:[{vram_gb:80}], node_count:4}")
    pl.add_argument("--target-effective-batch", type=int, default=8)
    pl.add_argument("--full-finetune", action="store_true")
    pl.add_argument("--no-int4", action="store_true")
    pl.add_argument("--moe-strategy", default="shared_attention")
    pl.set_defaults(func=cmd_plan)

    t = sub.add_parser("train", help="run QLoRA/LoRA training")
    t.add_argument("--model", required=True)
    t.add_argument("--data", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--steps", type=int, default=60)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--seq-len", type=int, default=1024)
    t.add_argument("--batch", type=int, default=1)
    t.add_argument("--grad-accum", type=int, default=1)
    t.add_argument("--rank", type=int, default=8)
    t.add_argument("--alpha", type=int, default=16)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--eval")
    t.add_argument("--save-every", type=int, default=0)
    t.add_argument(
        "--moe-strategy", default="shared_attention", choices=["shared_attention", "all_experts", "router"]
    )
    t.add_argument(
        "--allow-cpu-offload",
        action="store_true",
        help="keep the model in host RAM if it does not fit in VRAM (slow)",
    )
    t.add_argument("--target-effective-batch", type=int, default=8)
    t.add_argument("--teacher", help="local teacher dir for logit distillation (API teachers cannot)")
    t.add_argument(
        "--alpha-distill", dest="alpha", type=float, default=0.5, help="weight of CE vs KL (1.0 = pure CE)"
    )
    t.add_argument("--temperature", type=float, default=2.0)
    t.set_defaults(func=cmd_train)

    d = sub.add_parser("distill", help="let an OpenAI-compatible teacher write the dataset")
    d.add_argument("--prompts", required=True, help="jsonl with prompt or messages")
    d.add_argument("--out", required=True)
    d.add_argument("--base-url", required=True)
    d.add_argument("--model", required=True)
    d.add_argument("--max-cost", type=float, required=True)
    d.add_argument("--max-tokens", type=int, default=512)
    d.add_argument("--temperature", type=float, default=0.0)
    d.add_argument("--price-in", type=float, default=0.0)
    d.add_argument("--price-out", type=float, default=0.0)
    d.add_argument("--no-auth", action="store_true", help="local endpoint without API key")
    d.set_defaults(func=cmd_distill)

    ev = sub.add_parser("eval", help="base vs. tuned on held-out data (match, fields, CI)")
    ev.add_argument("--model", required=True)
    ev.add_argument("--adapter")
    ev.add_argument("--data", required=True)
    ev.add_argument("--keys", help="comma separated JSON keys for field accuracy, e.g. betrag,kategorie")
    ev.add_argument("--loss", action="store_true", help="holdout loss/perplexity instead of generation")
    ev.add_argument("--gguf", help="llama.cpp base URL; compares base vs adapter vs GGUF")
    ev.add_argument("--gguf-model", help="model name for llama-swap routing")
    ev.add_argument("--tolerance", type=float, default=0.02, help="report threshold, never blocks")
    ev.add_argument("--max-new-tokens", type=int, default=128)
    ev.add_argument("--seq-len", type=int, default=512)
    ev.add_argument("--limit", type=int)
    ev.add_argument("--out", default="runs/eval/report.json")
    ev.set_defaults(func=cmd_eval)

    c = sub.add_parser("chat", help="ask the base model or a trained adapter")
    c.add_argument("--model", required=True)
    c.add_argument("--adapter")
    c.add_argument("--precision", default="auto", choices=["auto", "int4", "bf16", "fp16"])
    c.add_argument("--prompt")
    c.add_argument("--max-new-tokens", type=int, default=128)
    c.set_defaults(func=cmd_chat)

    e = sub.add_parser("export", help="check adapter compatibility / convert to GGUF")
    e.add_argument("--model", required=True)
    e.add_argument("--adapter")
    e.add_argument("--merge", help="output dir for the merged full model")
    e.add_argument("--gguf")
    e.add_argument("--llama-cpp")
    e.set_defaults(func=cmd_export)

    ds = sub.add_parser("dataset", help="build training data from documents, CSV, logs or augmentation")
    ds.add_argument("source", choices=["from-docs", "from-csv", "from-logs", "augment", "split"])
    ds.add_argument("--input", nargs="+", required=True)
    ds.add_argument("--out", required=True)
    ds.add_argument("--eval-out", help="eval file for source=split")
    ds.add_argument("--eval-ratio", type=float, default=0.15)
    ds.add_argument("--prompt", default=dataset_csv_prompt(), help="prompt template for from-csv")
    ds.add_argument("--keys", default="", help="comma separated target keys for from-csv")
    ds.add_argument("--questions", type=int, default=2, help="questions per chunk for from-docs")
    ds.add_argument("--variants", type=int, default=2, help="variants per example for augment")
    ds.add_argument("--judge-threshold", type=int, default=3)
    ds.add_argument("--max-chunks", type=int, help="only the first N chunks (cost control)")
    ds.add_argument("--chunk-size", type=int, default=1200)
    ds.add_argument("--no-auth", action="store_true", help="local endpoint without API key")
    ds.add_argument("--base-url")
    ds.add_argument("--teacher-model")
    ds.add_argument("--max-cost", type=float)
    ds.add_argument("--price-in", type=float, default=0.0)
    ds.add_argument("--price-out", type=float, default=0.0)
    ds.set_defaults(func=cmd_dataset)

    h = sub.add_parser("hardware", help="show this machine")
    h.set_defaults(func=cmd_hardware)

    s = sub.add_parser("serve", help="start the local web UI")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
